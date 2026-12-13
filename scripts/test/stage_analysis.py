"""Per-stage failure analysis of a diagnose_failures.py run that stored the truth_ rows (Experiment 5.5, 6.2, 6.3).

Prints, for one run:
  attempts by tower   every grasp attempt (attempt_outcomes.attempts) grouped by the stable tower at its start
                      (tower_departures.stable_members) and by whether it is on the next box in slot order (the lowest
                      box index not stable in the tower); with --original-order, the attempts on another box are
                      also split by whether that box is the next one in the order of the original scripted controller
                      (ScriptedStackPolicy without order_rule)
  third box           attempts at a tower of 2, by (tower height, box height) in mm
  stages              per stable tower size: episodes that reach it, median control step reached, share with no
                      attempt at that size, share that reach the next size
  drops               lifted-then-dropped attempts by tower size and by whether the box was over the goal zone
  departures          boxes that left the stable tower and did not come back (tower_departures.departures), with the
                      largest displacement before they came back or the episode ended; and the same displacement for
                      the ones that came back
  transient peaks     episodes whose official peak exceeds the stable peak: how many control steps the extra count
                      lasted and the events within 30 steps of it; and the per-episode decomposition of
                      official peak - final count
  unfinished          episodes below 4 by failure_modes.unfinished; for the ones that stopped trying, the stable tower at
                      the end and the last outcome (placement, drop or grasp_failure) before the stall
  stuck rule          for runs with stuck_steps: decisions to execute 8 blocks, whether a grasp attempt starts within
                      --window control steps of each, and how many happen after the last attempt of a stalled episode

  PYTHONPATH=.:scripts/test python scripts/test/stage_analysis.py outputs/diagnosis/gcp/ft-slot-10k-stuck200
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from attempt_outcomes import attempts
from failure_modes import unfinished
from tower_departures import departures, stable_members


def original_order(seed):
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    order = [int(i) for i in ScriptedStackPolicy(env.env, 'nominal', seed, recovery=True).order]
    env.close()
    return order


def pct(c):
    n = sum(c.values())
    return f'n={n} ' + ' '.join(f'{k}:{v/n:.0%}' for k, v in sorted(c.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path)
    p.add_argument('--original-order', action='store_true')
    p.add_argument('--window', type=int, default=200, help='Control steps after a stuck decision (stuck_window)')
    args = p.parse_args()
    files = sorted((args.run/'episodes').glob('*.json'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.run}')
    by_tower, by_tower_next = defaultdict(Counter), defaultdict(Counter)
    other_box = Counter()
    third = defaultdict(Counter)
    reach = defaultdict(list)
    drops = Counter()
    moves, moves_back = [], []
    transient, transient_steps = Counter(), []
    decomposition = Counter()
    unfinished_how, stalled_by = Counter(), Counter()
    triggers, after_last = Counter(), []
    has_stuck = False
    for f in files:
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
            placed = d['placed']
            stuck = d['stuck_steps'].tolist() if 'stuck_steps' in d.files else None
        steps = r['steps']
        stable = stable_members(r, truth)
        bounds = truth['object_bounds']
        height = bounds[0, :, 1, 2]-bounds[0, :, 0, 2]
        size = stable[1:steps+1].sum(1)
        goal, half = np.array(r['goal_xy']), r['goal_half_width']
        found = attempts(r)
        order = original_order(r['scene_seed']) if args.original_order else None
        for step, box, outcome in found:
            members = stable[step]
            k = int(members.sum())
            is_next = k < 4 and box == int(np.flatnonzero(~members)[0])
            by_tower[k][outcome] += 1
            by_tower_next[(k, is_next)][outcome] += 1
            if order is not None and not is_next:
                other_box['original next' if box == next(i for i in order if not members[i]) else 'neither'] += 1
            if k == 2:
                top = bounds[step, members, 1, 2].max()-bounds[step, members, 0, 2].min()
                third[(round(float(top)*1000/5)*5, round(float(height[box])*1000))][outcome] += 1
            if outcome == 'dropped':
                lift = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] > step
                            and e['event'] in ('lift', 'regrasp'))
                drop = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] > lift
                            and e['event'] == 'drop')
                inside = (np.abs(truth['object_pose'][drop+1, box, :2]-goal) <= half).all()
                drops[(k, 'over goal' if inside else 'in transit')] += 1
        for k in range(4):
            hit = np.flatnonzero(size >= k)
            if len(hit):
                t0 = hit[0]+1
                n = sum(1 for a in found if a[0] >= t0 and stable[a[0]].sum() == k)
                reach[k].append((int(t0), n, bool((size >= k+1).any())))
        for dep in departures(r, truth, stable):
            if dep['withdrawal']:
                continue
            i, left = dep['object'], dep['step']
            back = np.flatnonzero(stable[left+1:, i])
            end = left+1+back[0] if len(back) else len(stable)
            pose = truth['object_pose'][left-1:end, i, :3]
            move = float(np.linalg.norm(pose-pose[0], axis=1).max())
            (moves_back if dep['came_back'] else moves).append((dep['label'], dep['tower_size'], move, r['scene_seed'], left))
        peak = int(size.max())
        last = int(stable[steps].sum())
        decomposition['official peak - stable peak'] += r['max_placed']-peak
        decomposition['stable peak - stable at end'] += peak-last
        decomposition['stable at end - final count'] += last-r['final_count']
        if r['max_placed'] > peak:
            t = int(np.flatnonzero(placed == r['max_placed'])[0])
            rest = placed[t:] != r['max_placed']
            transient_steps.append(int(rest.argmax()) if rest.any() else steps-t)
            transient[tuple(sorted({e['event'] for e in r['events'] if abs(e['step']-t) <= 30}))] += 1
        starts = [s for s, _, _ in found]
        stalled = False
        if r['max_placed'] < 4:
            how = unfinished(r)
            unfinished_how[how] += 1
            if how == 'stopped trying':
                stalled = True
                outcomes = [e['event'] for e in r['events'] if e['step'] <= steps
                            and e['event'] in ('placement', 'drop', 'grasp_failure')]
                stalled_by[(last, outcomes[-1] if outcomes else 'none')] += 1
        if stuck is not None:
            has_stuck = True
            for t in stuck:
                triggers['attempt within window' if any(t <= s < t+args.window for s in starts)
                         else 'no attempt within window'] += 1
            if stalled:
                after_last.append(sum(t > max(starts, default=0) for t in stuck))
    print('== attempts by stable tower size at start (next = next box in slot order)')
    for k in sorted(by_tower):
        print(k, pct(by_tower[k]))
        for is_next in (True, False):
            if by_tower_next[(k, is_next)]:
                print('   ', 'next' if is_next else 'other', pct(by_tower_next[(k, is_next)]))
    if other_box:
        print('== attempts on another box: is it the original controller\'s next box?', dict(other_box))
    print('== attempts at tower 2 by (tower height mm, box height mm)')
    for key in sorted(third):
        print(key, pct(third[key]))
    print('== stable tower size | episodes reaching it | median step | no attempt at this size | reach next size')
    for k in sorted(reach):
        a = reach[k]
        print(k, len(a), int(np.median([x[0] for x in a])), f"{np.mean([x[1] == 0 for x in a]):.0%}",
              f"{np.mean([x[2] for x in a]):.0%}")
    print('== drops (tower size, where):', dict(sorted(drops.items())))
    print('== departures that did not come back (label, tower, max move m, seed, step)')
    for m in moves:
        print('  ', m[0], m[1], f'{m[2]:.3f}', m[3], m[4])
    mb = np.array([m[2] for m in moves_back])
    if len(mb):
        print('== departures that came back:', len(mb), 'max move quantiles 50/90/max (m)', np.quantile(mb, [.5, .9, 1]).round(4))
    print('== official peak above stable peak:', len(transient_steps), 'episodes; control steps of the extra count',
          sorted(transient_steps))
    for k, v in transient.most_common():
        print('  ', v, k)
    print('== per episode:', {k: round(v/len(files), 2) for k, v in decomposition.items()})
    print('== unfinished', dict(unfinished_how))
    print('   stopped trying by (stable tower at end, last outcome):', dict(sorted(stalled_by.items())))
    if has_stuck:
        print('== stuck decisions', dict(triggers))
        print('   stopped-trying episodes by decisions after their last attempt:', sorted(Counter(after_last).items()))


if __name__ == '__main__':
    main()
