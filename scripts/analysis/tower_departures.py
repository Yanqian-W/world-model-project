"""How boxes that were in the tower left it, from runs recorded by evaluate.py --record (which store the simulator rows).

A departure is a box that was a stable member of the goal-zone structure (assignment.training.data.signals:
instant_structure, debounced over DEBOUNCE_STEPS as in signals.events) and stops being one, unless it becomes a
stable member again and its centre never moved more than MOVE_M from where it was when it left: membership also
ends while the hand touches the box, and such a touch is not a departure. Each departure gets the first label that
applies:
  grabbed          the hand lifts the box in a grasp (>= 2 hand parts, signals.lifted) before it has fallen more
                   than FALL_M below where it left
  hand knocked     the hand touches the box or another box of the tower from SETTLE_STEPS before the departure
                   to DEBOUNCE_STEPS after it
  carried knocked  a box held by the hand (not a tower member) touches the tower in that window
  no contact       none of these: the box slid or the tower settled on its own
Departures after the agent's last control step (during the simulator's hand withdrawal) are counted apart.
A departure 'came back' when the box is a stable member again later in the episode.

The official peak (max_placed) counts a box from the first control step it is part of the structure, so a box that
bounces off the tower or is dropped across it can raise the peak for a single step. stable_peak is the largest
number of stable (debounced) members during the agent's control steps; the summary gives the share of episodes whose
official peak is above it and the mean of both.

  PYTHONPATH=.:scripts/analysis python scripts/analysis/tower_departures.py --runs T1=outputs/diagnosis/gcp/<run> [name=dir ...] --out <json>
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from assignment.training.data.outcomes import LABELS, departures, stable_members


def run(directory):
    rows, per_episode = [], []
    for f in sorted(Path(directory, 'episodes').glob('*.json')):
        result = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[len('truth_'):]: d[k] for k in d.files if k.startswith('truth_')}
        stable = stable_members(result, truth)
        found = departures(result, truth, stable)
        rows += found
        # truth row t+1 follows control step t; the agent's control steps are rows 1..steps
        per_episode.append(dict(scene_seed=result['scene_seed'], max_placed=result['max_placed'],
                                stable_peak=int(stable[1:result['steps']+1].sum(1).max()),
                                final_count=result['final_count'], departures=found))
    return rows, per_episode


def table(rows, per_episode):
    episodes = len(per_episode)
    during = [r for r in rows if not r['withdrawal']]
    count = Counter(r['label'] for r in during)
    kept = Counter(r['label'] for r in during if not r['came_back'])
    peak = np.array([e['max_placed'] for e in per_episode])
    stable = np.array([e['stable_peak'] for e in per_episode])
    return dict(episodes=episodes, mean_max_placed=float(peak.mean()), mean_stable_peak=float(stable.mean()),
                peak_above_stable=float((peak > stable).mean()), departures=len(during), withdrawal_departures=len(rows)-len(during),
                per_episode={l: round(count[l]/episodes, 3) for l in LABELS},
                share={l: round(count[l]/max(1, len(during)), 3) for l in LABELS},
                not_back_per_episode={l: round(kept[l]/episodes, 3) for l in LABELS},
                by_tower_size={int(s): dict(Counter(r['label'] for r in during if r['tower_size'] == s))
                               for s in sorted({r['tower_size'] for r in during})})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='name=<out-dir>/record/<report name> of an evaluate.py --record run')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = {}
    for spec in args.runs:
        name, directory = spec.split('=', 1)
        rows, per_episode = run(directory)
        report[name] = dict(summary=table(rows, per_episode), episodes=per_episode)
        print(name, json.dumps(report[name]['summary'], indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
