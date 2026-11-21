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

  python scripts/test/attempt_outcomes.py --runs outputs/diagnosis/pod/n100/nogoal outputs/diagnosis/pod/n100/teacher
  python scripts/test/attempt_outcomes.py --by-script-order --runs outputs/diagnosis/pod/n100/nogoal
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Output directories of diagnose_failures.py')
    p.add_argument('--after-takeover', action='store_true', help='Count only attempts made after the takeover step')
    p.add_argument('--by-script-order', action='store_true',
                   help="Split the attempts by whether they are made on the scripted controller's next box")
    args = p.parse_args()
    print('| run | episodes | attempts per episode | placed | lifted then dropped | not lifted | no outcome by the end |')
    print('|---|---|---|---|---|---|---|')
    for run in args.runs:
        files = sorted((run/'episodes').glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {run}')
        groups = defaultdict(list)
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
            for label, (_, _, outcome) in zip(labels, found):
                groups[label].append(outcome)
        names = ([run.name] if not args.by_script_order else
                 [g for g in ("script's next box", 'other box', 'all placed once') if g in groups])
        for name in names:
            outcomes = groups[name]
            count, n = Counter(outcomes), max(1, len(outcomes))
            label = name if not args.by_script_order else f'{run.name}: {name}'
            print(f"| {label} | {len(files)} | {len(outcomes)/len(files):.2f} | {count['placed']/n:.0%} | "
                  f"{count['dropped']/n:.0%} | {count['not_lifted']/n:.0%} | {count['none']/n:.0%} |")


if __name__ == '__main__':
    main()
