"""How far from a box's grasp pose can the scripted controller continue a descent and still place the box?

resume_script(commit_radius=R) lets the controller continue a descent: with the wrist below its reset height and
horizontally within R of the grasp pose of a remaining box, it starts in the descend phase on that box. This
script measures what that does on the student states saved by collect_dagger.py (snap_*, outside the grasp
attempts and the SETTLE steps after one): every state that commits with R = --max-radius is restored twice and
the controller really runs from it,
  committed   started in the descend phase on the nearest box
  fresh       started the usual way (rises to the clear height and approaches the next box of its plan)
until it has verified one more placement (the hand-back rule of a takeover) or --steps control steps have passed.
The table gives, by horizontal distance at the start, the share of states from which a box was placed and the
control steps that took. Prints Markdown and writes --out.

The numbers in Experiment (DAgger round 1) were measured with an earlier form of the rule, which committed below
the clear height instead of the reset height (about 11 mm higher).

  python scripts/test/commit_radius_check.py --data dataset/dagger-self-collected/round1/train --episodes 100 \
      --out outputs/diagnosis/pod/commit-radius/round1.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

SETTLE = 31
BINS_MM = (0, 3, 5, 10, 15, 20, 30, 50)


def run(sim, seed, radius, steps, grasps):
    """((distance, box) of the committed start or None, placed, control steps used)."""
    from assignment.training.data.scripted import resume_script
    script = resume_script(sim, seed, commit_radius=radius, grasps=grasps)
    start = (script.events[-1]['distance_m'], int(script.index)) if script.phase == 'descend' else None
    cursor = script.cursor
    for t in range(steps):
        action = script.action(sim, sim.elapsed_steps)[0]
        if action is None or script.cursor > cursor:
            return start, script.cursor > cursor, t
        sim.step(action)
    return start, False, steps


def episode(job):
    path, max_radius, steps = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import restore
    from assignment.training.data.scripted import box_grasps, resume_script
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as d:
        meta = json.loads(str(d['meta']))
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        snaps = list(zip(d['snap_frame'].tolist(), d['snap_state'], d['snap_targets']))
    seed = meta['scene_seed']
    rows = [{k: v[t] for k, v in truth.items()} for t in range(len(truth['object_pose']))]
    spans = [(a['start'], a['end']+SETTLE) for a in meta['attempts']]
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.max_steps = 10**9
    grasps = box_grasps(sim, seed)
    out = []
    for frame, state, targets in snaps:
        s = frame*STRIDE
        if any(a <= s < b for a, b in spans):
            continue
        restore(sim, state, targets, s, rows)
        start, placed, used = run(sim, seed, max_radius, steps, grasps)
        if start is None:
            continue
        restore(sim, state, targets, s, rows)
        fresh = resume_script(sim, seed)
        fresh.action(sim, sim.elapsed_steps)                 # select(): the box a fresh start goes to
        same = not fresh.done and int(fresh.index) == start[1]
        restore(sim, state, targets, s, rows)
        _, fresh_placed, fresh_used = run(sim, seed, None, steps, grasps)
        out.append(dict(seed=seed, step=s, distance=start[0], same_box=bool(same),
                        committed=[bool(placed), used], fresh=[bool(fresh_placed), fresh_used]))
    env.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--max-radius', type=float, default=BINS_MM[-1]/1e3)
    p.add_argument('--steps', type=int, default=500, help='Control steps given to place one box')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))[:args.episodes]
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        rows = [r for part in pool.map(episode, [(str(f), args.max_radius, args.steps) for f in files]) for r in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(data=str(args.data), episodes=len(files), max_radius=args.max_radius,
                                        steps=args.steps, settle=SETTLE, states=rows)))
    d = np.array([r['distance'] for r in rows])*1e3
    print(f'{len(rows)} states from {len(files)} episodes\n')
    print('| 距离（mm） | 状态数 | 重新开始时去的是同一个箱子 | 接着下降：放好 | 接着下降：用时中位数 | 重新开始：放好 | 重新开始：用时中位数 |')
    print('|---|---|---|---|---|---|---|')
    for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
        part = [r for r, x in zip(rows, d) if lo <= x < hi]
        if not part:
            continue
        cell = lambda key: (f"{100*np.mean([r[key][0] for r in part]):.0f}%",
                            f"{np.median([r[key][1] for r in part if r[key][0]] or [np.nan]):.0f}")
        print(f'| {lo}–{hi} | {len(part)} | {100*np.mean([r["same_box"] for r in part]):.0f}% | '
              f'{" | ".join(cell("committed"))} | {" | ".join(cell("fresh"))} |')


if __name__ == '__main__':
    main()
