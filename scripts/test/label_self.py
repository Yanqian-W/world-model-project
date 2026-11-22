"""Control for the DAgger training recipe: label the student's frames with the actions the student executed there.

Reads episodes of collect_dagger.py and writes a copy in which every frame under student control that is followed
by a complete block of student actions is labelled with that block (first block only, the others masked, as
label_teacher.py does with the teacher's block). Fine-tuning on these labels with finetune_dagger.py asks the
policy to do what it already did in the states it reached, so its closed-loop result should stay where it was;
if it does not, the recipe itself changes the policy, whatever the expert.

  sample_kind   3 for a self label; other labels are not copied

  python scripts/test/label_self.py --data dataset/dagger-self-collected/round1/train \
      --out dataset/dagger-self-collected/round1-self/train
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.collect_dagger import STUDENT

SELF = 3


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True)
    total = 0
    for f in files:
        with np.load(f) as d:
            arrays = {k: d[k] for k in d.files}
        meta = json.loads(str(arrays['meta']))
        blocks = arrays['sample_labels'].shape[1]
        n = meta['control_steps']//STRIDE
        student = (arrays['source'][:n*STRIDE] == STUDENT).reshape(n, STRIDE).all(1)
        frame = np.flatnonzero(student).astype(np.int32)
        labels = np.zeros((len(frame), blocks, STRIDE*RAW_ACTION_DIM), np.float32)
        labels[:, 0] = arrays['executed'][:n*STRIDE].reshape(n, -1)[frame]
        mask = np.zeros((len(frame), blocks), bool)
        mask[:, 0] = True
        arrays.update(sample_frame=frame, sample_kind=np.full(len(frame), SELF, np.int8), sample_labels=labels, sample_mask=mask)
        meta.update(samples=dict(self=len(frame)), labelled_from=str(f))
        arrays['meta'] = np.array(json.dumps(meta))
        np.savez_compressed(args.out/'episodes'/f.name, **arrays)
        total += len(frame)
    summary = dict(source=str(args.data), episodes=len(files), frames=total)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
