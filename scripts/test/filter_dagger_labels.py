"""Copy a collect_dagger.py data set without the labels that contradict the scripted demonstrations.

A freshly started expert begins with its clear phase: it raises the wrist to the clearance height before it
approaches a box, and it does not wait for a box that was just released to settle. In the demonstrations a hand
below the clearance height is on its way down to a grasp, and after a release the controller waits. This script
drops the labelled frames in which the two disagree (Experiment, DAgger round 1):

  branch frames whose label starts by rising: the vertical wrist action of the label's first control step is
      above RISE, i.e. the wrist target is more than the clear phase's own 3 mm tolerance below its height
  branch frames within SETTLE control steps after the end of a grasp attempt (the controller's settle time)
  takeover frames from the start of a takeover for as long as the expert's executed action is still rising

With --keep branch, takeover or teacher only the remaining frames of that kind are kept (to see which kind of
label an effect comes from; teacher labels are those of label_teacher.py and are never dropped by the rules above). Everything else in the episode files is copied unchanged, so the output is read
like the input (finetune_dagger.py --dagger / --dagger-val).

  python scripts/test/filter_dagger_labels.py --data dataset/dagger-self-collected/round1/train \
      --out dataset/dagger-self-collected/round1-no-rise/train
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.collect_dagger import BRANCH, TAKEOVER
from assignment.training.data.label_teacher import TEACHER

RISE = .003/.015        # clear-phase tolerance (m) over the wrist action scale (m per unit action)
SETTLE = 31             # control steps the controller waits after a release


def keep(d, meta):
    """Mask over the labelled frames of one episode, and the number dropped for each reason."""
    kind, frame = d['sample_kind'], d['sample_frame']
    step = frame*STRIDE
    first_z = d['sample_labels'][:, 0].reshape(-1, STRIDE, RAW_ACTION_DIM)[:, 0, 2]
    rise = (kind == BRANCH) & (first_z > RISE)
    ends = np.array([a['end'] for a in meta['attempts']])
    settle = (kind == BRANCH) & ((step[:, None] >= ends) & (step[:, None] < ends+SETTLE)).any(1)
    start = np.zeros(len(kind), bool)
    for t in meta['takeovers']:
        s = t['start']
        while s < t['end'] and d['executed'][s, 2] > RISE:
            s += 1
        start |= (kind == TAKEOVER) & (step >= t['start']) & (step < s)
    return ~(rise | settle | start), dict(branch_rise=int(rise.sum()), branch_settle=int((settle & ~rise).sum()),
                                           takeover_rise=int(start.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--keep', choices=('all', 'branch', 'takeover', 'teacher'), default='all')
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True)
    total = dict(episodes=len(files), branch=0, takeover=0, kept_branch=0, kept_takeover=0, kept_teacher=0,
                 branch_rise=0, branch_settle=0, takeover_rise=0)
    for f in files:
        with np.load(f) as d:
            arrays = {k: d[k] for k in d.files}
        meta = json.loads(str(arrays['meta']))
        mask, dropped = keep(arrays, meta)
        kind = arrays['sample_kind']
        if args.keep != 'all':
            mask &= kind == dict(branch=BRANCH, takeover=TAKEOVER, teacher=TEACHER)[args.keep]
        for k in ('sample_frame', 'sample_kind', 'sample_labels', 'sample_mask'):
            arrays[k] = arrays[k][mask]
        counts = dict(branch=int((kind == BRANCH).sum()), takeover=int((kind == TAKEOVER).sum()),
                      kept_branch=int((kind[mask] == BRANCH).sum()), kept_takeover=int((kind[mask] == TAKEOVER).sum()),
                      kept_teacher=int((kind[mask] == TEACHER).sum()), **dropped)
        for k, v in counts.items():
            total[k] += v
        meta.update(samples=dict(branch=counts['kept_branch'], takeover=counts['kept_takeover'], teacher=counts['kept_teacher']),
                    filtered_from=str(f),
                    dropped=dropped)
        arrays['meta'] = np.array(json.dumps(meta))
        np.savez_compressed(args.out/'episodes'/f.name, **arrays)
    total.update(source=str(args.data), rise=RISE, settle=SETTLE, keep=args.keep)
    (args.out/'summary.json').write_text(json.dumps(total, indent=1))
    print(json.dumps(total, indent=1))


if __name__ == '__main__':
    main()
