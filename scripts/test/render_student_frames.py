"""Render the student's own frames at 128 px and a higher resolution, with the candidate variables (Experiment 3.6,
step 2): the states on which the estimators are checked, and on which the noise model of their errors is fitted.

Every episode of --rollouts (collect_rollouts.py) whose scene seed passes --seed-mod (seed % a == b) is replayed
from its scene seed and executed actions (the object rows must come out as recorded); at every --every-th frame
both cameras are rendered at 128 px (as the policy saw them) and at --hi px. With --dense d also every d-th
frame at which a box is held, or the hand is below its reset height within NEAR_M of the nearest box's grasp pose
(the grasp and placement phases the estimators are for); dense (N,) marks these frames. The variables use
state_variables.nearest_box as the target of the alignment offset, as generate_variable_frames.py; the latent the
policy computed at the frame is copied from the rollout.

Output --out/episodes/<seed>.npz: frame (N,), dense (N,), image (N, 128, 256, 3), image_hi (N, hi, 2 hi, 3), variables (N, 7),
wrist (N, 3), hand_px (N, 2, 2) (state_variables.hand_pixels), stable (N,), latent (N, D).

  PYTHONPATH=. python scripts/test/render_student_frames.py --rollouts dataset/self-rollouts-self-collected/t1-stuck \\
      --out dataset/student-frames-self-collected/t1-stuck-val --seed-mod 5 0 --every 18
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

NEAR_M = .08          # --dense: wrist within this horizontal distance of the nearest box's grasp pose


def render_episode(job):
    src, dst, every, dense, hi = job
    import mujoco
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.scripted import box_grasps, reset_height
    from assignment.training.data.state_variables import from_env, hand_pixels, nearest_box
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(Path(src).with_suffix('.json').read_text())
    seed, steps = meta['scene_seed'], meta['steps']
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.max_steps = 10**9
    grasps = box_grasps(sim, seed, full_grip=True)
    low = reset_height(sim)
    renderers = {r: mujoco.Renderer(sim.model, height=r, width=r) for r in (128, hi)}
    out = dict(frame=[], dense=[], image=[], image_hi=[], variables=[], wrist=[], hand_px=[], stable=[], latent=[])
    for step in range(steps):
        v = None
        if step % STRIDE == 0 and dense and step % (STRIDE*dense) == 0 and step % (STRIDE*every):
            v = from_env(sim, nearest_box(sim, grasps), grasps)
            near = v[2] and np.hypot(v[0], v[1]) < NEAR_M and sim.data.qpos[sim.qids[2]] < low
            if not (v[6] or near):
                v = None
        if step % (STRIDE*every) == 0 or v is not None:
            images = {}
            for r, renderer in renderers.items():
                sim.renderer, sim.resolution = renderer, r
                images[r] = np.concatenate(list(sim.render()), axis=1)
            sim.renderer = None
            f = step//STRIDE
            out['frame'].append(f)
            out['dense'].append(v is not None)
            out['image'].append(images[128])
            out['image_hi'].append(images[hi])
            out['variables'].append(from_env(sim, nearest_box(sim, grasps), grasps) if v is None else v)
            out['wrist'].append(sim.data.qpos[sim.qids[:3]].copy())
            out['hand_px'].append(hand_pixels(sim))
            out['stable'].append(len(sim.score()['object_indices']))
            out['latent'].append(d['latents'][f])
        env.step(d['actions'][step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded object rows at control step {step+1}')
    for r in renderers.values():
        r.close()
    env.close()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **{k: np.stack(v) for k, v in out.items()})
    tmp.replace(dst)
    return len(out['frame'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed-mod', type=int, nargs=2, required=True, metavar=('A', 'B'), help='Episodes with seed % A == B')
    p.add_argument('--episodes', type=int, help='Only the first this many of them')
    p.add_argument('--every', type=int, default=18)
    p.add_argument('--dense', type=int, help='Also every this many frames while a box is held or the hand comes down near a box')
    p.add_argument('--hi', type=int, default=384)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    files = [f for f in sorted(args.rollouts.glob('episodes/*.npz')) if int(f.stem) % args.seed_mod[0] == args.seed_mod[1]]
    if args.episodes:
        files = files[:args.episodes]
    if not files:
        raise FileNotFoundError(f'no episodes in {args.rollouts} with seed % {args.seed_mod[0]} == {args.seed_mod[1]}')
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.every, args.dense, args.hi) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    total = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, n in enumerate(pool.map(render_episode, jobs)):
            total += n
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), frames=total)), flush=True)


if __name__ == '__main__':
    main()
