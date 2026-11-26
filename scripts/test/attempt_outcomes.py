"""Outcome of every grasp attempt in runs recorded by diagnose_failures.py.

Each grasp_attempt event (assignment.training.data.signals.events) is paired with the events of the
same box that follow it:
  placed               the box is lifted and then released into the structure in the goal zone
  lifted then dropped  the box is lifted and then released anywhere else
  not lifted           the attempt ends without the box leaving the table (or a new attempt starts)
  no outcome           the episode ends before any of the above

With --after-takeover only the attempts that start at or after the takeover step of a takeover run
(takeover_step in episodes/<seed>.npz) are counted; a box the student already holds at the takeover
is not counted. Every run given with --after-takeover must be a takeover run in which every episode
reached its takeover; run the other runs without the flag.

With --by-script-order the attempts of each run are split by the box they are made on:
  script's next box    the first box, in the scripted controller's planned order (ScriptedStackPolicy, the
                       controller that produced the subgoal images), without a placement event before the attempt
  other box            any other box
  all placed once      every box already had a placement event (only after a collapse); listed only if it occurs
A box that was placed and later fell off the structure still counts as placed.

With --by-alignment the attempts of an alignment upper-bound run (diagnose_failures.py --variant align_oracle) are
split by what that variant was doing at the control step before the attempt begins (align_box in episodes/<seed>.npz):
  aligned              it was moving the wrist onto the box of the attempt
  aligned, k placed    the same, by the tower count at that step
  not aligned          it was not: the attempt began outside the variant's conditions (the hand not below its reset
                       height, the box further away than the radius, or the box in the structure)
A line under the table gives, for the aligned attempts, the horizontal distance from the wrist to the true grasp pose
at that step (align_distance).

  python scripts/test/attempt_outcomes.py --runs outputs/diagnosis/pod/n100/nogoal outputs/diagnosis/pod/n100/teacher
  python scripts/test/attempt_outcomes.py --by-script-order --runs outputs/diagnosis/pod/n100/nogoal
  python scripts/test/attempt_outcomes.py --by-alignment --runs outputs/diagnosis/pod/n100/align-oracle
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def attempts(episode, start=0):
    """(step, box, outcome) of every grasp attempt at step >= start; outcome is 'placed', 'dropped',
    'not_lifted' or 'none'."""
    events = [e for e in episode['events'] if e['step'] <= episode['steps']]
    out = []
    for i, e in enumerate(events):
        if e['event'] != 'grasp_attempt' or e['step'] < start:
            continue
        nxt = next((x for x in events[i+1:] if x['object'] == e['object']
                    and x['event'] in ('lift', 'regrasp', 'grasp_failure', 'grasp_attempt')), None)
        if nxt is None:
            outcome = 'none'
        elif nxt['event'] in ('lift', 'regrasp'):
            end = next((x for x in events[events.index(nxt)+1:] if x['object'] == e['object']
                        and x['event'] in ('placement', 'drop')), None)
            outcome = 'none' if end is None else 'placed' if end['event'] == 'placement' else 'dropped'
        else:
            outcome = 'not_lifted'
        out.append((e['step'], e['object'], outcome))
    return out


def script_order(seed):
    """The scripted controller's planned box order in a scene (as in planning/goals.py)."""
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    order = [int(i) for i in ScriptedStackPolicy(env.env, 'nominal', seed, recovery=True).order]
    env.close()
    return order


def by_script_order(episode, found):
    """Group label of every attempt in `found` (see --by-script-order)."""
    order = script_order(episode['scene_seed'])
    placements = [(e['step'], e['object']) for e in episode['events'] if e['event'] == 'placement']
    labels = []
    for step, box, _ in found:
        placed = {b for s, b in placements if s < step}
        nxt = next((b for b in order if b not in placed), None)
        labels.append('all placed once' if nxt is None else "script's next box" if box == nxt else 'other box')
    return labels


def by_alignment(path, found):
    """Group label of every attempt in `found` (see --by-alignment), and the distance (m) from the wrist to the
    grasp pose before each aligned attempt; `path` is the episode's .npz."""
    with np.load(path) as d:
        aligned, distance, count = d['align_box'], d['align_distance'], d['placed']
    labels = [f'aligned, {int(count[step-1])} placed' if aligned[step-1] == box else 'not aligned' for step, box, _ in found]
    return labels, [float(distance[step-1]) for step, box, _ in found if aligned[step-1] == box]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Output directories of diagnose_failures.py')
    p.add_argument('--after-takeover', action='store_true', help='Count only attempts made after the takeover step')
    split = p.add_mutually_exclusive_group()
    split.add_argument('--by-script-order', action='store_true',
                       help="Split the attempts by whether they are made on the scripted controller's next box")
    split.add_argument('--by-alignment', action='store_true',
                       help='Split the attempts of an align_oracle run by whether the wrist was being aligned to their box')
    args = p.parse_args()
    print('| run | episodes | attempts per episode | placed | lifted then dropped | not lifted | no outcome by the end |')
    print('|---|---|---|---|---|---|---|')
    for run in args.runs:
        files = sorted((run/'episodes').glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {run}')
        groups, distances = defaultdict(list), []
        for f in files:
            start = 0
            if args.after_takeover:
                with np.load(f.with_suffix('.npz')) as d:
                    start = int(d['takeover_step'])
                if start < 0:
                    raise ValueError(f'{f}: the takeover never happened in this episode')
            episode = json.loads(f.read_text())
            found = attempts(episode, start)
            labels = by_script_order(episode, found) if args.by_script_order else [run.name]*len(found)
            if args.by_alignment:
                labels, near = by_alignment(f.with_suffix('.npz'), found)
                distances += near
            for label, (_, _, outcome) in zip(labels, found):
                groups[label].append(outcome)
        names = [run.name]
        if args.by_script_order:
            names = [g for g in ("script's next box", 'other box', 'all placed once') if g in groups]
        if args.by_alignment:
            stages = sorted(g for g in groups if g.startswith('aligned, '))
            groups['aligned'] = [o for g in stages for o in groups[g]]
            names = ['aligned']+stages+['not aligned']
        for name in names:
            outcomes = groups[name]
            count, n = Counter(outcomes), max(1, len(outcomes))
            label = name if names == [run.name] else f'{run.name}: {name}'
            print(f"| {label} | {len(files)} | {len(outcomes)/len(files):.2f} | {count['placed']/n:.0%} | "
                  f"{count['dropped']/n:.0%} | {count['not_lifted']/n:.0%} | {count['none']/n:.0%} |")
        if args.by_alignment:
            median, high = np.percentile(distances, [50, 90])*1e3
            print(f'{run.name}: wrist to the true grasp pose before the aligned attempts, median {median:.1f} mm, '
                  f'90th percentile {high:.1f} mm')


if __name__ == '__main__':
    main()
