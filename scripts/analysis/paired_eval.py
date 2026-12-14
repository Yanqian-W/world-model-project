"""Same-scene comparison of two evaluate.py output directories (same scenes and sampling seed).

Prints each run's shares of peak >= 1, 2, 3 and 4, mean peak and mean final count, then for the peak and the final
count the mean paired difference (B - A), its standard error and the number of scenes where B is above and below A
(Experiment 1.3: a difference is significant when it exceeds twice its standard error).

  PYTHONPATH=.:scripts/analysis python scripts/analysis/paired_eval.py outputs/eval/gcp/n100/ft-slot-10k-noise0 outputs/eval/gcp/n100/ft-slot-10k-stuck200-noise0
"""
import argparse
import glob
import json

import numpy as np


def load(directory):
    paths = glob.glob(f'{directory}/*.json')
    if len(paths) != 1:
        raise ValueError(f'expected one result JSON in {directory}, found {len(paths)}')
    return {e['scene_seed']: e for e in json.load(open(paths[0]))['episodes']}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('a')
    p.add_argument('b')
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    keys = sorted(a)
    if keys != sorted(b):
        raise ValueError('the two runs cover different scenes')
    for name, r in (('A', a), ('B', b)):
        peak = np.array([r[k]['max_placed'] for k in keys])
        final = np.array([r[k]['final_count'] for k in keys])
        print(name, ' '.join(f'>={i}:{(peak >= i).mean():.0%}' for i in (1, 2, 3)), f'4:{(peak == 4).mean():.0%}',
              f'peak {peak.mean():.2f} final {final.mean():.2f}')
    for key in ('max_placed', 'final_count'):
        d = np.array([b[k][key]-a[k][key] for k in keys])
        print(key, f'diff {d.mean():+.2f} se {d.std(ddof=1)/np.sqrt(len(d)):.3f}', f'B>A {(d > 0).sum()} B<A {(d < 0).sum()}')


if __name__ == '__main__':
    main()
