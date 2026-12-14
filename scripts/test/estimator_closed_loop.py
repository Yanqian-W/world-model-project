"""Several estimators on the same rendered frames (render_student_frames.py), against the truth: is an estimator worse
on the frames of its own closed loop than on others (Experiment 12.1)?

Per frame directory and estimator, the alignment offset on the frames with a target box (align_valid), split into the
frames near the box (render_student_frames.py's dense frames: the hand below its reset height within NEAR_M of the
box's grasp pose, or a box held) and the rest, by the true offset's size: median and 90th percentile of the error,
the share of frames where the estimate is under 5 mm while the truth is over 10 mm, and the slope of the estimate on
the truth (least squares through 0, both components). Then the placement offset on the frames with a held box.

  PYTHONPATH=. python scripts/test/estimator_closed_loop.py \\
      --frames new=dataset/student-frames-self-collected/r1e-check old=dataset/student-frames-self-collected/r1-servo-stuck-val \\
      --estimators old=outputs/train/estimator-vit128/estimator.pt new=outputs/train/estimator-r1/estimator.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.estimator import Estimator, load

BINS_MM = (0, 5, 10, 20, 40, 80)


def predict(path, images):
    model = load(path)
    out = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(images), 256):
            x = torch.from_numpy(images[i:i+256]).cuda()
            out.append(Estimator.variables(model(x, None)).float().cpu().numpy())
    return np.concatenate(out)


def table(name, est, truth, cols, pick):
    t, e = truth[pick][:, cols]*1000, est[pick][:, cols]*1000
    size, err, mag = np.linalg.norm(t, axis=1), np.linalg.norm(e-t, axis=1), np.linalg.norm(e, axis=1)
    print(f'  {name}: {pick.sum()} frames, error median {np.median(err):.1f} mm, p90 {np.quantile(err, .9):.1f}, '
          f'slope {float((e*t).sum()/(t*t).sum()):.2f}')
    for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
        s = (size >= lo) & (size < hi)
        if s.sum() < 10:
            continue
        print(f'    truth {lo}-{hi} mm: n={s.sum()}, error median {np.median(err[s]):.1f}, p90 {np.quantile(err[s], .9):.1f}, '
              f'|estimate| median {np.median(mag[s]):.1f}, estimate < 5 with truth > 10: {np.mean((mag[s] < 5) & (size[s] > 10)):.0%}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', nargs='+', required=True, help='name=render_student_frames.py output')
    p.add_argument('--estimators', nargs='+', required=True, help='name=estimator.pt')
    args = p.parse_args()
    for spec in args.frames:
        fname, root = spec.split('=', 1)
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        images, truth, dense = [], [], []
        for f in files:
            with np.load(f) as d:
                images.append(d['image']); truth.append(d['variables']); dense.append(d['dense'])
        images, truth, dense = np.concatenate(images), np.concatenate(truth), np.concatenate(dense)
        print(f'######## frames {fname}: {len(files)} episodes, {len(truth)} frames')
        for spec_e in args.estimators:
            ename, path = spec_e.split('=', 1)
            est = predict(path, images)
            valid = truth[:, 2] > 0
            print(f'## estimator {ename}: align_valid agreement {np.mean((est[:, 2] > 0) == valid):.1%}, '
                  f'place_valid agreement {np.mean((est[:, 6] > 0) == (truth[:, 6] > 0)):.1%}')
            table('align, near the box', est, truth, [0, 1], valid & dense)
            table('align, elsewhere', est, truth, [0, 1], valid & ~dense)
            table('place, box held', est, truth, [3, 4], truth[:, 6] > 0)


if __name__ == '__main__':
    main()
