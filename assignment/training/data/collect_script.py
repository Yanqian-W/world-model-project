"""Record demonstrations of the scripted controller with clean labels, encoded for policy training.

The scripted controller (ScriptedStackPolicy, nominal plan with recovery: the controller that produced
the subgoal images) runs each scene closed-loop. Gaussian noise of a per-episode level is added to the
actions that are executed; the label is the controller's clean action in the state it actually reached
(DART-style, as in the teacher's training data). Frames are encoded with the frozen world-model encoder
as they are recorded, so no images are stored.

One file per episode, <out>/episodes/<scene seed>.npz, with one row per frame (a frame every STRIDE
control steps, followed by the STRIDE actions of its block):
  latents      (F, dim) float16   latent of the tiled front|side frame
  clean        (F, STRIDE, 25)    the controller's actions (labels)
  executed     (F, STRIDE, 25)    the actions the simulator received (clean + noise, clipped)
  proprio      (F, 75)            joint positions, joint velocities and actuator targets at the frame
  phase        (F, STRIDE) int8   controller phase of every step, an index into meta['phases']
  object_pose (F, n, 7), hand_contacts (F, n), lifted (F, n), placed (F,)
                                  simulator state at the frame, for probes and analysis; never a policy input
  meta         JSON string: scene seed, split, noise sigma, control steps, peak placed count, placement steps

--order-rule and --full-grip set the controller's box order and finger closure (ScriptedStackPolicy order_rule,
full_grip); by default it keeps its own. They are stored in meta.

Episodes that already exist are skipped, so an interrupted run can be restarted with the same command.
Self-collected data goes under dataset/ (ignored by git) in a directory with the suffix -self-collected.

  python -m assignment.training.data.collect_script --out dataset/script-demos-self-collected/train --split train --scenes 3000
  python -m assignment.training.data.collect_script --out dataset/script-demos-self-collected/val --split val --scenes 300
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

_encoder = {}


def init_worker():
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


def encode(model_path, frames):
    import torch
    from assignment.training.training.jepa import amp_dtype, autocast, load_model
    if model_path not in _encoder:
        _encoder.clear()
        _encoder[model_path] = load_model(model_path, 'cuda')[0]
    x = torch.from_numpy(np.ascontiguousarray(frames)).cuda()
    with torch.no_grad(), autocast(amp_dtype()):
        return _encoder[model_path].encode(x[:, None])[:, 0].float().cpu().numpy().astype(np.float16)


def record(job):
    seed, out, model_path, noise_text, horizon, script = job
    path = Path(out)/'episodes'/f'{seed}.npz'
    if path.exists():
        with np.load(path) as f:
            return json.loads(str(f['meta']))
    import torch
    torch.set_num_threads(1)
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.recording import derived_seed
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import ActionNoise, NoiseSpec, row_lifted, scene_split
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    start = time.time()
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = 128
    policy = ScriptedStackPolicy(sim, 'nominal', seed, recovery=True, **script)
    noise = ActionNoise(NoiseSpec.parse(noise_text), derived_seed('script-demo', seed, 'noise'))
    frames, rows = [], dict(proprio=[], object_pose=[], hand_contacts=[], lifted=[], placed=[])
    clean, executed, phase, placed, names = [], [], [], [], {}
    info = dict(placed=0)
    for step in range(horizon):
        if step % STRIDE == 0:
            row = sim.history[-1]
            frames.append(np.concatenate(list(sim.render()), axis=1))
            rows['proprio'].append(sim.proprio())
            rows['object_pose'].append(row['object_pose'].astype(np.float32))
            rows['hand_contacts'].append(row['object_hand_contacts'].astype(np.int8))
            rows['lifted'].append(row_lifted(row))
            rows['placed'].append(np.int8(info['placed']))
        action, label = policy.action(sim, sim.elapsed_steps)
        if action is None:
            break
        applied, _ = noise(action)
        _, _, terminated, truncated, info = env.step(applied)
        clean.append(action)
        executed.append(applied)
        phase.append(names.setdefault(label.rsplit('/', 1)[-1], len(names)))
        placed.append(info['placed'])
        if terminated or truncated:
            break
    env.close()
    n = len(clean)//STRIDE          # frames that are followed by a complete block
    if n == 0:
        raise RuntimeError(f'scene {seed}: the controller stopped before the first block')
    placed = np.asarray(placed[:n*STRIDE])
    peak = int(placed.max())
    meta = dict(scene_seed=int(seed), split=scene_split(seed), sigma=noise.sigma, noise=noise_text, script=script,
                control_steps=n*STRIDE, frames=n, max_placed=peak,
                stage_steps=[int(np.argmax(placed >= k))+1 for k in range(1, peak+1)],
                phases=sorted(names, key=names.get), recoveries=sum(e['phase'] == 'recovery' for e in policy.events),
                seconds=round(time.time()-start, 1))
    block = lambda x, dtype: np.asarray(x[:n*STRIDE], dtype).reshape(n, STRIDE, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, latents=encode(model_path, np.stack(frames[:n])), clean=block(clean, np.float32),
                        executed=block(executed, np.float32), phase=block(phase, np.int8)[..., 0],
                        **{k: np.stack(v[:n]) for k, v in rows.items()}, meta=np.array(json.dumps(meta)))
    tmp.replace(path)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default='checkpoints/jepa/smwm-c3/model.pt', help='World model whose encoder gives the latents')
    p.add_argument('--split', default='train', choices=('train', 'val', 'test'))
    p.add_argument('--start-seed', type=int, default=600000)
    p.add_argument('--scenes', type=int, default=3000, help='Number of scenes of the split, counted from --start-seed')
    p.add_argument('--noise', default='iid:0.01-0.05,log,z=0.2',
                   help='Per-episode action noise (signals.NoiseSpec): default sigma log-uniform in [0.01, 0.05], 0 in 20%% of episodes')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--order-rule', choices=('slot', 'height_slot'), help="ScriptedStackPolicy order_rule; default: the controller's own order")
    p.add_argument('--full-grip', action='store_true', help='ScriptedStackPolicy full_grip: close on every box as on a 60 mm box')
    args = p.parse_args()
    script = dict(order_rule=args.order_rule, full_grip=args.full_grip)
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(args.out), args.model, args.noise, args.horizon, script) for s in seeds]
    t0, metas = time.time(), []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_worker) as pool:
        for m in pool.map(record, jobs):
            metas.append(m)
            if len(metas) % 50 == 0 or len(metas) == len(jobs):
                print(json.dumps(dict(done=len(metas), of=len(jobs), elapsed=round(time.time()-t0))), flush=True)
    peak = np.array([m['max_placed'] for m in metas])
    sigma = np.array([m['sigma'] for m in metas])
    summary = dict(episodes=len(metas), split=args.split, seeds=[seeds[0], seeds[-1]], noise=args.noise, script=script, model=args.model,
                   frames=int(sum(m['frames'] for m in metas)), mean_max_placed=float(peak.mean()),
                   reached={f'>={k}': float((peak >= k).mean()) for k in range(1, 5)},
                   reached_4_by_sigma={'0': float((peak[sigma == 0] >= 4).mean()) if (sigma == 0).any() else None,
                                       '(0, 0.02]': float((peak[(sigma > 0) & (sigma <= .02)] >= 4).mean())
                                       if ((sigma > 0) & (sigma <= .02)).any() else None,
                                       '(0.02, 0.05]': float((peak[sigma > .02] >= 4).mean()) if (sigma > .02).any() else None},
                   wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
