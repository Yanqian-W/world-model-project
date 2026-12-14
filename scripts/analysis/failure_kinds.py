"""Every failure of evaluate.py --record runs by kind, and how far placed and dropped boxes were from the tower top
when the hand let go (Experiment 6.3).

A failure is one attempt (attempt_outcomes.attempts) that did not place its box, or one box that left the stable
tower (tower_departures.departures) and did not come back before the episode ended:
  not lifted / no outcome          attempt outcomes
  tower drop                       lifted then dropped, released over the goal zone with a stable tower of >= 1
  goal drop (empty tower)          the same with an empty tower
  transit drop                     released anywhere else
  knocked by carried box           a tower box knocked off by the box in the hand
  other departure                  a tower box knocked off by the hand, grabbed, or gone without contact
The release is the last control step the hand touches the box between the lift and the drop or placement; the
offset is the horizontal distance from the box to the highest stable tower box at that step. For the episodes
below 4, also counted: those with a tower drop or a knock by the carried box at the stable tower size they ended at.

  PYTHONPATH=.:scripts/analysis python scripts/analysis/failure_kinds.py outputs/diagnosis/gcp/ft-slot-10k-stuck200
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from attempt_outcomes import attempts
from failure_modes import unfinished
import tower_departures as td


def run(root):
    fail, unf, unf_drop, level_count = Counter(), Counter(), Counter(), Counter()
    offset = {'placed': [], 'tower drop': []}
    files = sorted((root/'episodes').glob('*.json'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    for f in files:
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        stable = td.stable_members(r, truth)
        bounds = truth['object_bounds']
        goal, half, steps = np.array(r['goal_xy']), r['goal_half_width'], r['steps']
        episode = Counter()
        for step, box, outcome in attempts(r):
            k = int(stable[step].sum())
            if outcome in ('placed', 'dropped'):
                lift = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= step
                            and e['event'] in ('lift', 'regrasp'))
                end = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= lift
                           and e['event'] in ('drop', 'placement'))
                touch = truth['object_hand_contacts'][lift+1:end+2, box] > 0
                release = lift+1+np.flatnonzero(touch)[-1] if touch.any() else end
                xy = truth['object_pose'][release, box, :2]
                over = bool((np.abs(xy-goal) <= half).all())
                kind = ('placed' if outcome == 'placed' else 'tower drop' if over and k >= 1
                        else 'goal drop (empty tower)' if over else 'transit drop')
                if k >= 1 and kind in offset:
                    members = stable[step]
                    top = truth['object_pose'][release, members, :2][np.argmax(bounds[release, members, 1, 2])]
                    offset[kind].append(np.linalg.norm(xy-top)*1000)
            else:
                kind = {'not_lifted': 'not lifted', 'none': 'no outcome'}[outcome]
            if kind != 'placed':
                fail[kind] += 1
                episode[(k, kind)] += 1
        for x in td.departures(r, truth, stable):
            if not x['withdrawal'] and not x['came_back']:
                label = 'knocked by carried box' if x['label'] == 'carried knocked' else 'other departure'
                fail[label] += 1
                episode[(x['tower_size'], label)] += 1
        if r['max_placed'] < 4:
            unf[unfinished(r)] += 1
            level = int(stable[1:steps+1].sum(1).max())
            level_count[level] += 1
            kinds = {kind for (k, kind) in episode if k == level}
            unf_drop['tower drop' in kinds or 'knocked by carried box' in kinds] += 1
    total = sum(fail.values())
    print('########', root, 'episodes', len(files))
    print('failures', total, {k: f'{v} ({v/total:.0%})' for k, v in fail.most_common()})
    for k, v in offset.items():
        if v:
            print(f' release offset to the tower top, {k}: {len(v)}, median {np.median(v):.1f} mm, q90 {np.quantile(v, .9):.1f} mm')
    if offset['tower drop'] and offset['placed']:
        v = np.array(offset['tower drop'])
        print(' tower drops beyond the q90 of placed:', int((v > np.quantile(offset['placed'], .9)).sum()))
    print('unfinished', sum(unf.values()), dict(unf), 'by stable peak', dict(sorted(level_count.items())))
    print(' with a tower drop or a knock by the carried box at the size they ended at:', unf_drop[True])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    for root in p.parse_args().runs:
        run(root)


if __name__ == '__main__':
    main()
