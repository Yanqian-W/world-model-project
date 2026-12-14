"""Failure modes of a policy: where the chain of placements breaks, how unfinished episodes end, and why single
grasp attempts fail. Complements attempt_outcomes.py (outcome of every attempt) and attempt_geometry.py.

From evaluation runs recorded by evaluate.py --record (--runs name=dir):
  stage success    of the episodes that reached k placed boxes, the share that reached k+1 (peak count)
  unfinished       every episode whose peak is below 4 gets the first label that applies:
                     box on the ground   a ground_fall event: that box cannot be stacked any more
                     stopped trying      no grasp attempt started in the last IDLE control steps (IDLE is the 90th
                                         percentile of the scripted controller's time for one box)
                     out of time         still attempting at the end

From rollouts recorded by collect_dagger.py without takeovers (--rollouts name=dir), which hold the simulator rows:
  not lifted       attempts that did not lift the box, by the wrist's horizontal distance to the scripted grasp pose
                   when the attempt starts (misaligned: more than FAR) and the largest finger closure (not closed:
                   below CLOSED); the quantities and thresholds of attempt_geometry.py
  dropped          boxes that were lifted and then dropped (attempt_outcomes.py), by where the box is at the drop
                   event: 'while placing' if its centre is inside the goal zone, else 'in transit'

  PYTHONPATH=.:scripts/analysis python scripts/analysis/failure_modes.py --runs baseline=outputs/diagnosis/pod/n100/nogoal \
      --rollouts baseline=outputs/diagnosis/pod/bl-rollouts/baseline
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from attempt_geometry import attempts as geometry
from attempt_outcomes import attempts as outcomes

IDLE = 447
FAR = .010
CLOSED = .8


def unfinished(episode):
    if any(e['event'] == 'ground_fall' for e in episode['events']):
        return 'box on the ground'
    started = [e['step'] for e in episode['events'] if e['event'] == 'grasp_attempt']
    return 'stopped trying' if not started or episode['steps']-started[-1] > IDLE else 'out of time'


def drops(path):
    """'while placing' or 'in transit' for every box of one rollout that was lifted and then dropped."""
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as d:
        meta = json.loads(str(d['meta']))
        pose = d['truth_object_pose']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), meta['scene_seed'])
    env.reset(('init', meta['scene_seed']))
    goal, half = np.asarray(env.goal), env.half
    env.close()
    out = []
    for step, box, outcome in outcomes(dict(events=meta['events'], steps=meta['control_steps'])):
        if outcome != 'dropped':
            continue
        lift = next(e['step'] for e in meta['events'] if e['object'] == box and e['step'] > step and e['event'] in ('lift', 'regrasp'))
        drop = next(e['step'] for e in meta['events'] if e['object'] == box and e['step'] > lift and e['event'] == 'drop')
        inside = (np.abs(pose[drop, box, :2]-goal) <= half).all()
        out.append('while placing' if inside else 'in transit')
    return out


def named(items):
    return {name: Path(root) for name, root in (i.split('=') for i in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', default=[], help='name=directory of evaluate.py --record runs')
    p.add_argument('--rollouts', nargs='+', default=[], help='name=directory of collect_dagger.py rollouts without takeovers')
    args = p.parse_args()
    runs = {}
    for name, root in named(args.runs).items():
        files = sorted((root/'episodes').glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        runs[name] = [json.loads(f.read_text()) for f in files]
    if runs:
        print('| 逐级：已有 k 个时放成第 k+1 个的比例 | 场景数 | 第 1 个 | 第 2 个 | 第 3 个 | 第 4 个 |')
        print('|---|---|---|---|---|---|')
        for name, eps in runs.items():
            reach = [sum(e['max_placed'] >= k for e in eps) for k in range(5)]
            print(f'| {name} | {len(eps)} | ' + ' | '.join(f'{reach[k+1]/reach[k]:.0%}（{reach[k+1]}/{reach[k]}）' if reach[k] else '—'
                                                          for k in range(4)) + ' |')
        print('\n| 没放满的 episode 怎么结束 | 没放满的条数 | 有箱子落地 | 停手 | 时间用完 |')
        print('|---|---|---|---|---|')
        for name, eps in runs.items():
            kinds = Counter(unfinished(e) for e in eps if e['max_placed'] < 4)
            n = sum(kinds.values())
            print(f'| {name} | {n} | ' + ' | '.join(f'{kinds[k]/n:.0%}（{kinds[k]}）' for k in ('box on the ground', 'stopped trying', 'out of time')) + ' |')
    rollouts = {}
    for name, root in named(args.rollouts).items():
        files = sorted((root/'episodes').glob('*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        rollouts[name] = files
    if rollouts:
        print('\n| 没抬起来的抓取 | 场景数 | 次数 | 只是没对准 | 只是合拢不到位 | 两者都有 | 两者都没有 |')
        print('|---|---|---|---|---|---|---|')
        found = {}
        for name, files in rollouts.items():
            rows = [a for f in files for a in geometry(f, False) if not a['lifted']]
            kinds = Counter((a['distance'] > FAR, a['closure_max'] < CLOSED) for a in rows)
            n = len(rows)
            print(f'| {name} | {len(files)} | {n} | ' + ' | '.join(f'{kinds[k]/n:.0%}（{kinds[k]}）' for k in ((True, False), (False, True), (True, True), (False, False))) + ' |')
            found[name] = [d for f in files for d in drops(f)]
        print('\n| 抬起后掉落的箱子 | 场景数 | 次数 | 搬运途中 | 放置时（箱子在目标区上方） |')
        print('|---|---|---|---|---|')
        for name, files in rollouts.items():
            kinds, n = Counter(found[name]), len(found[name])
            print(f"| {name} | {len(files)} | {n} | " + ' | '.join(f'{kinds[k]/n:.0%}（{kinds[k]}）' for k in ('in transit', 'while placing')) + ' |')


if __name__ == '__main__':
    main()
