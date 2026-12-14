"""Offline audit of the servo agent's re-approach and skip rules on evaluate.py --record episodes (plan 3.10).

Every recorded decision carries the estimator's variables (servo_variables), the upright estimator's reading
(servo_upright) and the commanded wrist change and finger closure (servo_command). For each re-approach the agent
started (servo_approaches), the truth at that step says what the hand was over and what followed: whether the box
nearest the wrist was fallen, how long since the last event (signals.events), whether a box was lifted within
AFTER steps and whether that box was upright. For each decision the skip rule held the hand (servo_skips), the truth
says whether an upright box was in fact left (a false 'no upright' of the upright estimator).

  PYTHONPATH=.:scripts/test python scripts/test/rule_audit.py <record dir>
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import STRIDE
from assignment.training.data.outcomes import stable_members

AFTER = 300
TILT_DEG = 20.


def tilt(q):
    return np.degrees(np.arccos(np.clip(1-2*(q[..., 1]**2+q[..., 2]**2), -1, 1)))


def decision_steps(d, steps):
    fresh = np.ones((steps+STRIDE-1)//STRIDE, bool)
    for s in d['stuck_steps']:
        fresh[s//STRIDE+1:s//STRIDE+8] = False
    return STRIDE*np.flatnonzero(fresh)[:len(d['servo_mode'])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('record', type=Path)
    args = p.parse_args()
    starts, skips = Counter(), Counter()
    for f in sorted((args.record/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        d = np.load(f.with_suffix('.npz'))
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        stable = stable_members(r, truth)
        dec = decision_steps(d, r['steps'])
        pose, ground = truth['object_pose'], truth['object_ground_contacts']
        wrist = d['proprio'][:, :2]
        ev = r['events']
        ap = d['servo_approaches']
        for i, k in enumerate(ap):
            if i and ap[i-1] == k-1:
                continue
            t = dec[k]
            left = [b for b in range(4) if not stable[t, b] and ground[t, b] == 0]
            near = min(left, key=lambda b: np.linalg.norm(pose[t, b, :2]-wrist[t])) if left else None
            over = 'no box left' if near is None else 'nearest fallen' if tilt(pose[t, near, 3:]) > TILT_DEG else 'nearest upright'
            last = [e for e in ev if e['step'] <= t]
            lifts = [e for e in ev if t < e['step'] <= t+AFTER and e['event'] in ('lift', 'regrasp')]
            after = ('no lift' if not lifts else
                     'lifted fallen' if tilt(pose[lifts[0]['step'], lifts[0]['object'], 3:]) > TILT_DEG else 'lifted upright')
            starts[(over, last[-1]['event'] if last else 'none', after)] += 1
        for k in d['servo_skips']:
            t = dec[k]
            up = [b for b in range(4) if not stable[t, b] and ground[t, b] == 0 and tilt(pose[t, b, 3:]) <= TILT_DEG]
            skips['upright box in fact left (wrong)' if up else 'none left (right)'] += 1
    print(f're-approach starts: {sum(starts.values())}  (what the hand was over, last event before, within {AFTER} steps after)')
    for k, v in starts.most_common():
        print(f'  {v:3d}  {k}')
    print('skip decisions:', dict(skips))


if __name__ == '__main__':
    main()
