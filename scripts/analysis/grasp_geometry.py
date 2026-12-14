"""Where the hand is and how far the fingers close in every grasp attempt of evaluate.py --record runs.

Needs runs that stored the proprioception of every control step (proprio in episodes/<seed>.npz, rows aligned
with the truth_ rows: row 0 is the reset, row t follows control step t). For every attempt
(attempt_outcomes.attempts) the hand is related to the scripted controller's grasp of the same box
(scripted.box_grasps; --full-grip for the uniform finger closure of the slot-order demonstrations), with the
definitions of attempt_geometry.py:

  distance   horizontal distance between the wrist and the controller's grasp pose of the box at the row before the
             attempt begins (the controller starts to close within 6 mm of that pose)
  height     wrist height above that grasp pose at the same row
  closure    finger targets projected on the controller's open -> closed direction for the box (0 open, 1 closed);
             the largest value within CLOSE control steps of the start, before the lift or the end of the attempt

Attempts that did not lift the box are split as in Experiment 2.2: misaligned (distance > 10 mm), closure short of
0.8, both, neither. Attempts are also grouped by whether they are on the next box in slot order (the lowest box
index not stable in the tower) and, for runs of the stuck rule (stuck_steps), whether they begin while the agent
executes 8 blocks after a stuck decision. Prints Markdown.

  PYTHONPATH=.:scripts/analysis python scripts/analysis/grasp_geometry.py --full-grip \\
      --runs T1+C=outputs/diagnosis/gcp/ft-slot-10k-stuck200-proprio
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import STRIDE
from attempt_geometry import CLOSE
from attempt_outcomes import attempts
from tower_departures import stable_members

ALIGNED_M = .01
CLOSED = .8


def scene_grasps(job):
    seed, full_grip = job
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    out = box_grasps(env.env, seed, full_grip)
    env.close()
    return seed, out


def episode_attempts(path, grasps, execute):
    """One dict per grasp attempt of the episode at path (episodes/<seed>.json)."""
    r = json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as d:
        proprio = d['proprio']
        stuck = d['stuck_steps'].tolist() if 'stuck_steps' in d.files else []
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    stable = stable_members(r, truth)
    events = [e for e in r['events'] if e['step'] <= r['steps']]
    out = []
    for start, box, outcome in attempts(r):
        after = [e for e in events if e['object'] == box and e['step'] > start
                 and e['event'] in ('lift', 'regrasp', 'grasp_failure', 'grasp_attempt')]
        until = min(after[0]['step'] if after else r['steps'], len(proprio)-1)
        offset, open_, closed = grasps[box]
        grasp = truth['object_pose'][start, box, :3]-offset
        wrist = proprio[start-1, :3]
        direction = closed-open_
        closure = (proprio[start:min(start+CLOSE, until)+1, 53:]-open_)@direction/(direction@direction)
        members = stable[start]
        k = int(members.sum())
        out.append(dict(seed=r['scene_seed'], step=start, box=box, outcome=outcome, tower=k,
                        next_box=k < 4 and box == int(np.flatnonzero(~members)[0]),
                        in_execute=any(t <= start < t+execute*STRIDE for t in stuck),
                        distance=float(np.linalg.norm(wrist[:2]-grasp[:2])), height=float(wrist[2]-grasp[2]),
                        closure_max=float(closure.max())))
    return out


def table(groups):
    med = lambda rows, key: np.median([r[key] for r in rows])
    print('| 运行 | 抓取 | 次数 | 水平距离中位数（mm） | 距离 > 10 mm | 高度中位数（mm） | 最大合拢程度中位数 | 最大合拢 < 0.8 |')
    print('|---|---|---|---|---|---|---|---|')
    for name, rows in groups.items():
        parts = (('全部', rows), ('抬起来了', [r for r in rows if r['outcome'] != 'not_lifted']),
                 ('没抬起来', [r for r in rows if r['outcome'] == 'not_lifted']))
        for label, part in parts:
            if part:
                print(f"| {name} | {label} | {len(part)} | {med(part, 'distance')*1e3:.1f} | "
                      f"{100*np.mean([r['distance'] > ALIGNED_M for r in part]):.0f}% | {med(part, 'height')*1e3:.1f} | "
                      f"{med(part, 'closure_max'):.2f} | {100*np.mean([r['closure_max'] < CLOSED for r in part]):.0f}% |")


def causes(name, rows):
    """Split the attempts that did not lift the box by misalignment and closure, overall and by group."""
    def split(part):
        c = dict(misaligned=0, closure=0, both=0, neither=0)
        for r in part:
            far, short = r['distance'] > ALIGNED_M, r['closure_max'] < CLOSED
            c['both' if far and short else 'misaligned' if far else 'closure' if short else 'neither'] += 1
        return c
    groups = {'全部': rows,
              '格子顺序的下一个箱子': [r for r in rows if r['next_box']],
              '其他箱子': [r for r in rows if not r['next_box']],
              '开始时正在执行 8 块': [r for r in rows if r['in_execute']],
              '开始时没有执行 8 块': [r for r in rows if not r['in_execute']]}
    print(f'\n{name}：没抬起来的抓取\n')
    print('| 抓取 | 抓取次数 | 没抬起来 | 只是没对准 | 只是合拢不到位 | 两者都有 | 两者都没有 |')
    print('|---|---|---|---|---|---|---|')
    for label, part in groups.items():
        failed = [r for r in part if r['outcome'] == 'not_lifted']
        if not failed:
            continue
        c, n = split(failed), len(failed)
        print(f"| {label} | {len(part)} | {n}（{100*n/len(part):.0f}%） | " +
              ' | '.join(f"{c[k]}（{100*c[k]/n:.0f}%）" for k in ('misaligned', 'closure', 'both', 'neither')) + ' |')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='name=<out-dir>/record/<report name> of an evaluate.py --record run')
    p.add_argument('--full-grip', action='store_true', help='Reference closure of ScriptedStackPolicy(full_grip=True)')
    p.add_argument('--execute', type=int, default=8, help='Blocks the stuck rule executes (stuck_execute)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, help='Write every attempt as JSON')
    args = p.parse_args()
    runs = {}
    for run in args.runs:
        name, root = run.split('=')
        files = sorted(Path(root).glob('episodes/*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        runs[name] = files
    seeds = sorted({int(f.stem) for files in runs.values() for f in files})
    with ProcessPoolExecutor(args.workers) as pool:
        grasps = dict(pool.map(scene_grasps, [(s, args.full_grip) for s in seeds]))
    groups = {name: [a for f in files for a in episode_attempts(f, grasps[int(f.stem)], args.execute)]
              for name, files in runs.items()}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(groups))
    table(groups)
    for name, rows in groups.items():
        causes(name, rows)


if __name__ == '__main__':
    main()
