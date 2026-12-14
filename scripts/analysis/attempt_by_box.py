"""Outcome of every grasp attempt, grouped by the properties of the box that was grasped.

From rollouts recorded by collect_dagger.py (the events in each episode's meta), every grasp attempt gets its outcome
as in attempt_outcomes.py: placed, dropped (lifted, then let go outside the tower), not lifted, or none (the episode
ended first). Each attempt is grouped by:

  width        the box's edge, 50 / 55 / 60 mm (cube_pick/varied_boxes.py)
  height       55 or 85 mm
  colour       blue / orange / purple: the material, which sets density and friction (cube_pick/mixed_stacking.py)
  mass rank    rank of the box's mass among the four boxes of the scene, 1 = heaviest
  script order whether the box is the scripted controller's next box given the boxes placed so far
  tower        boxes placed when the attempt starts

It also reports, per scene, which of the scripted controller's ordering keys separate the boxes: two boxes of the
same height are ordered by mass, so the order between them depends on colour and width.

  PYTHONPATH=.:scripts/analysis python scripts/analysis/attempt_by_box.py --rollouts outputs/diagnosis/pod/bl-rollouts/baseline \
      --out outputs/diagnosis/gcp/attempt-by-box/baseline.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from attempt_outcomes import attempts, script_order
from cube_pick.varied_boxes import varied_box_scene

OUTCOMES = ('placed', 'dropped', 'not_lifted', 'none')


def groups(meta):
    """(group name, value) pairs of every attempt of one episode, with its outcome."""
    seed = meta['scene_seed']
    objects = varied_box_scene(seed).objects
    mass = np.array([o.mass for o in objects])
    rank = {int(i): r+1 for r, i in enumerate(np.argsort(-mass))}
    order = script_order(seed)
    placements = [(e['step'], e['object']) for e in meta['events'] if e['event'] == 'placement']
    out = []
    for step, box, outcome in attempts(dict(events=meta['events'], steps=meta['control_steps'])):
        o = objects[box]
        placed = {b for s, b in placements if s < step}
        nxt = next((b for b in order if b not in placed), None)
        keys = dict(width=f'{round(o.size[0]*1000)} mm', height=f'{round(o.size[2]*1000)} mm', colour=o.material,
                    mass_rank=str(rank[box]),
                    script_order="script's next box" if box == nxt else 'other box',
                    tower=str(len(placed)))
        out.append((keys, outcome))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, required=True, help='Directory of collect_dagger.py rollouts (episodes/*.npz)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.rollouts.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.rollouts}')
    counts = defaultdict(lambda: defaultdict(Counter))
    for path in files:
        with np.load(path) as d:
            meta = json.loads(str(d['meta']))
        for keys, outcome in groups(meta):
            for name, value in keys.items():
                counts[name][value][outcome] += 1
    res = {name: {value: dict(c) for value, c in sorted(values.items())} for name, values in counts.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(rollouts=str(args.rollouts), episodes=len(files), groups=res), indent=1))
    print(f'{args.rollouts}: {len(files)} episodes')
    for name, values in res.items():
        print(f'\n| {name} | attempts | placed | dropped | not lifted | none |')
        print('|---|---|---|---|---|---|')
        for value, c in values.items():
            n = sum(c.values())
            print(f'| {value} | {n} | ' + ' | '.join(f'{100*c.get(o, 0)/n:.0f}%' for o in OUTCOMES) + ' |')


if __name__ == '__main__':
    main()
