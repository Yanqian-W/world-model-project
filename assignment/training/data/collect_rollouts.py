"""Record closed-loop rollouts of an agent on training scenes, as material for training on its own successes
(the student's states of finetune_student.py and the estimator's frames).

The loop, the agent and its seeding are those of assignment.training.planning.evaluate (make_agent, episode seed =
scene seed + 1e6 * sample seed): every STRIDE control steps the agent gets the tiled 128 px camera frame and returns
the next STRIDE actions. Scenes are the first --scenes scenes of --split from --start-seed on
(signals.scene_split), so pick a range of seeds no other data uses.

Per episode, in --out/episodes:
  <seed>.json   scene_seed, sample_seed, steps (control steps run), max_placed, final_count, success, goal_xy,
                goal_half_width, the agent (kind, policy, config) and the labelled events (signals.events)
  <seed>.npz    latents (F, D) the agent's frame latents; actions (steps, 25) the actions executed at every control
                step; placed (steps,) the official count; stuck_steps (agent.end(), when the agent has the stuck
                rule) and the other per-decision records of agent.end() (align: align_estimate, the alignment input
                the policy saw; servo: servo_mode, servo_variables, servo_opened, servo_held); proprio (steps+1, 75) and truth_object_* (steps+1, ...) the proprioception and the simulator's
                object rows (row 0 is the reset, row t follows control step t). proprio and truth_* are for selecting
                segments only; the policy never reads them.
Episodes already written are skipped (resume with the same command).

  python -m assignment.training.data.collect_rollouts --policy outputs/train/ft-slot-10k/policy.pt \\
      --config '{"generate":16,"execute":1,"noise":0,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}' \\
      --start-seed 650000 --scenes 100 --workers 8 --out dataset/self-rollouts-self-collected/t1-stuck
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

HORIZON, TARGET = 1795, 4


def run_episode(job):
    kind, policy, world_model, config, seed, sample_seed, out = job
    path = Path(out)/'episodes'/f'{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import events
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent
    agent = make_agent(kind, policy, world_model, config)
    agent.reset(seed+1_000_000*sample_seed)
    env = StackTaskEnv(TaskConfig(target_count=TARGET, horizon=HORIZON, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    sim = env.env
    keys = [k for k in sim.history[-1] if k.startswith('object_')]
    rows, proprio = [{k: sim.history[-1][k] for k in keys}], [sim.proprio()]
    latents, actions, placed = [], [], []
    info, success, start = {}, False, time.time()
    for step in range(HORIZON):
        if step % STRIDE == 0:
            block = agent.step(np.concatenate(list(sim.render()), axis=1))
            latents.append((agent.history[-1]*agent.z_std+agent.z_mean).float().cpu().numpy())
        action = block[step % STRIDE]
        _, _, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(action, np.float32))
        rows.append({k: sim.history[-1][k] for k in keys})
        proprio.append(sim.proprio())
        placed.append(info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    truth = {k: np.stack([r[k] for r in rows]) for k in keys}
    found = events(truth, env.goal, env.half)
    extra = agent.end() if hasattr(agent, 'end') else {}
    env.close()
    steps = len(placed)
    result = dict(scene_seed=seed, sample_seed=sample_seed, steps=steps, max_placed=int(max(placed)),
                  final_count=int(info['count']), success=success, goal_xy=[float(v) for v in env.goal],
                  goal_half_width=float(env.half), agent=dict(kind=kind, policy=policy, config=config),
                  events=[{k: (int(v) if k != 'event' and not isinstance(v, bool) else v) for k, v in e.items()}
                          for e in found],
                  seconds=round(time.time()-start, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix('.npz'), latents=np.stack(latents).astype(np.float32),
                        actions=np.stack(actions), placed=np.asarray(placed, np.int8),
                        proprio=np.stack(proprio).astype(np.float32), **extra,
                        **{f'truth_{k}': v for k, v in truth.items()})
    path.write_text(json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True)
    p.add_argument('--kind', choices=('df', 'command', 'align', 'servo', 'wmselect'), default='df', help='As evaluate.py --kind')
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--config', required=True, help='Agent keyword arguments as JSON, as evaluate.py --configs')
    p.add_argument('--split', default='train')
    p.add_argument('--start-seed', type=int, required=True)
    p.add_argument('--scenes', type=int, required=True)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.data.signals import scene_split
    from assignment.training.planning.evaluate import init_worker
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'run.json').write_text(json.dumps(dict(vars(args), out=str(args.out), seeds=[seeds[0], seeds[-1]]), indent=1))
    jobs = [(args.kind, args.policy, args.world_model, json.loads(args.config), s, args.sample_seed, str(args.out))
            for s in seeds]
    ctx = mp.get_context('spawn')
    t0, done = time.time(), []
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), [int(g) for g in args.gpus.split(',')])) as pool:
        for r in pool.map(run_episode, jobs):
            done.append(r)
            print(json.dumps(dict(done=len(done), scene=r['scene_seed'], max_placed=r['max_placed'],
                                  final=r['final_count'], seconds=r['seconds'], elapsed=round(time.time()-t0))),
                  flush=True)
    peak = np.array([r['max_placed'] for r in done])
    summary = dict(episodes=len(done), mean_max_placed=float(peak.mean()),
                   mean_final_count=float(np.mean([r['final_count'] for r in done])),
                   reached={f'>={k}': float((peak >= k).mean()) for k in range(1, TARGET+1)},
                   wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
