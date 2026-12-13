"""The candidate variables of state_variables at every frame of the scripted demonstrations (Experiment 3.6, step 3).

The demonstrations (collect_script.py) store no simulator rows, so every episode whose peak placed count reached
--min-placed is replayed open loop from its scene seed and executed actions, without rendering; the replayed box
poses must equal the recorded ones (float32) at every frame, otherwise the run stops. At every frame (before its
block is executed) the variables are those the estimators learn (estimator.py, render_student_frames.py):
state_variables.from_env with state_variables.nearest_box as the target of the alignment offset, and the scene's
grasps with the demonstration's full_grip.

Output --out/<seed>.npz: variables (frames, 7), in the order of the episode's frames.

  python -m assignment.training.data.demo_variables --data dataset/script-demos-slot-self-collected/train \\
      --out dataset/demo-variables-self-collected/slot-train --min-placed 4 --workers 12
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


def episode_variables(job):
    src, dst = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.state_variables import from_env, nearest_box
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(src) as f:
        d = {k: f[k] for k in ('meta', 'executed', 'object_pose')}
    meta = json.loads(str(d['meta']))
    seed, n = meta['scene_seed'], meta['frames']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    grasps = box_grasps(sim, seed, full_grip=meta['script']['full_grip'])
    out = []
    for i in range(n):
        if not np.array_equal(sim.history[-1]['object_pose'].astype(np.float32), d['object_pose'][i]):
            raise RuntimeError(f'{src}: the replay leaves the recorded box poses at frame {i}')
        out.append(from_env(sim, nearest_box(sim, grasps), grasps))
        for k in range(STRIDE):
            env.step(d['executed'][i, k])
    env.close()
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(tmp, variables=np.stack(out))
    tmp.replace(dst)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_script.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--min-placed', type=int, default=0, help='Only episodes whose peak placed count reached this')
    p.add_argument('--episodes', type=int, help='Only the first this many of them')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = []
    for f in sorted(args.data.glob('episodes/*.npz')):
        with np.load(f) as d:
            if json.loads(str(d['meta']))['max_placed'] >= args.min_placed:
                files.append(f)
    files = files[:args.episodes]
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data} with at least {args.min_placed} placed')
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/f.name)) for f in files if not (args.out/f.name).exists()]
    total = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, n in enumerate(pool.map(episode_variables, jobs)):
            total += n
            if (i+1) % 100 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), frames=total)), flush=True)


if __name__ == '__main__':
    main()
