"""How the hand comes to every grasp attempt in diagnose_failures.py runs: aligned on arrival, or moved while closing.

Needs runs with proprio (rows aligned with the truth_ rows: row 0 is the reset, row t follows control step t; the
wrist's position is proprio[:, 0:3], its commanded target proprio[:, 50:53]). For every attempt
(attempt_outcomes.attempts), with the grasp pose and closure of grasp_geometry.py (scripted.box_grasps, --full-grip):

  distance_before   horizontal distance between the wrist and the grasp pose of the box, BEFORE control steps (each
                    of 50, 25, 0) before the attempt begins; the box pose is the one of the same row
  target_travel     horizontal path length of the commanded wrist target from the attempt's start to CLOSE control
                    steps later (or the lift or the attempt's end, whichever comes first): the hand moving sideways
                    while the fingers close
  closure_max       as grasp_geometry.py

Prints, per run and for all attempts and those that did not lift the box, the medians and the shares above
ALIGNED_M (grasp_geometry.py) of the distances and the median target travel.

  PYTHONPATH=.:scripts/test python scripts/test/grasp_approach.py --full-grip \\
      --runs before=outputs/diagnosis/gcp/align-vit128-10k-align after=outputs/diagnosis/gcp/student-align-10k-align
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from attempt_geometry import CLOSE
from attempt_outcomes import attempts
from grasp_geometry import ALIGNED_M, CLOSED, scene_grasps

BEFORE = (50, 25, 0)


def episode(path, grasps):
    r = json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as d:
        proprio, pose = d['proprio'], d['truth_object_pose']
    events = [e for e in r['events'] if e['step'] <= r['steps']]
    out = []
    for start, box, outcome in attempts(r):
        after = [e for e in events if e['object'] == box and e['step'] > start
                 and e['event'] in ('lift', 'regrasp', 'grasp_failure', 'grasp_attempt')]
        until = min(after[0]['step'] if after else r['steps'], len(proprio)-1, start+CLOSE)
        offset, open_, closed = grasps[box]
        row = {}
        for b in BEFORE:
            t = max(start-b, 1)
            grasp = pose[t, box, :2]-offset[:2]
            row[f'distance_{b}'] = float(np.linalg.norm(proprio[t-1, :2]-grasp))
        target = proprio[start:until+1, 50:52]
        direction = closed-open_
        closure = (proprio[start:until+1, 53:]-open_)@direction/(direction@direction)
        out.append(dict(row, seed=r['scene_seed'], step=start, box=box, outcome=outcome,
                        target_travel=float(np.linalg.norm(np.diff(target, axis=0), axis=1).sum()),
                        closure_max=float(closure.max())))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='name=directory of a diagnose_failures.py run with proprio')
    p.add_argument('--full-grip', action='store_true')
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
    rows = {name: [a for f in files for a in episode(f, grasps[int(f.stem)])] for name, files in runs.items()}
    head = ' | '.join(f'{b} 步前：中位数 / > 10 mm' for b in BEFORE)
    print(f'| 运行 | 抓取 | 次数 | {head} | 合拢期间指令目标横移中位数（mm） | 最大合拢 < {CLOSED} |')
    print('|---|---|---|' + '---|'*len(BEFORE) + '---|---|')
    for name, all_rows in rows.items():
        for label, part in (('全部', all_rows), ('没抬起来', [r for r in all_rows if r['outcome'] == 'not_lifted'])):
            cells = ' | '.join(f"{1e3*np.median([r[f'distance_{b}'] for r in part]):.1f} / "
                               f"{100*np.mean([r[f'distance_{b}'] > ALIGNED_M for r in part]):.0f}%" for b in BEFORE)
            print(f"| {name} | {label} | {len(part)} | {cells} | {1e3*np.median([r['target_travel'] for r in part]):.1f} | "
                  f"{100*np.mean([r['closure_max'] < CLOSED for r in part]):.0f}% |")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
