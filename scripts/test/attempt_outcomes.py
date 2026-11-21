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

  python scripts/test/attempt_outcomes.py --runs outputs/diagnosis/pod/n100/nogoal outputs/diagnosis/pod/n100/teacher
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def attempts(episode, start=0):
    """Outcome ('placed', 'dropped', 'not_lifted', 'none') of every grasp attempt at step >= start."""
    events = [e for e in episode['events'] if e['step'] <= episode['steps']]
    out = []
    for i, e in enumerate(events):
        if e['event'] != 'grasp_attempt' or e['step'] < start:
            continue
        nxt = next((x for x in events[i+1:] if x['object'] == e['object']
                    and x['event'] in ('lift', 'regrasp', 'grasp_failure', 'grasp_attempt')), None)
        if nxt is None:
            out.append('none')
        elif nxt['event'] in ('lift', 'regrasp'):
            end = next((x for x in events[events.index(nxt)+1:] if x['object'] == e['object']
                        and x['event'] in ('placement', 'drop')), None)
            out.append('none' if end is None else 'placed' if end['event'] == 'placement' else 'dropped')
        else:
            out.append('not_lifted')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Output directories of diagnose_failures.py')
    p.add_argument('--after-takeover', action='store_true', help='Count only attempts made after the takeover step')
    args = p.parse_args()
    print('| run | episodes | attempts per episode | placed | lifted then dropped | not lifted | no outcome by the end |')
    print('|---|---|---|---|---|---|---|')
    for run in args.runs:
        files = sorted((run/'episodes').glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {run}')
        found = []
        for f in files:
            start = 0
            if args.after_takeover:
                with np.load(f.with_suffix('.npz')) as d:
                    start = int(d['takeover_step'])
                if start < 0:
                    raise ValueError(f'{f}: the takeover never happened in this episode')
            found += attempts(json.loads(f.read_text()), start)
        count, n = Counter(found), max(1, len(found))
        print(f"| {run.name} | {len(files)} | {len(found)/max(1, len(files)):.2f} | {count['placed']/n:.0%} | "
              f"{count['dropped']/n:.0%} | {count['not_lifted']/n:.0%} | {count['none']/n:.0%} |")


if __name__ == '__main__':
    main()
