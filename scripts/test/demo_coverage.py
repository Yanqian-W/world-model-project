"""How far the frames of evaluation runs are from the scripted demonstrations (coverage check).

Every frame gets the distance to the nearest frame of the demonstrations in --demos: latents z-scored with
the policy's latent statistics (the policy's input), Euclidean. The reference is the same distance for the
frames of held-out demonstrations (--held-out), i.e. states that the controller itself reaches; a frame is
far when its distance exceeds the --quantile of the reference distances.

Per run (diagnose_failures.py output): distance quantiles and the share of far frames, overall and by
episode time; and for every grasp attempt (attempt_outcomes.attempts), whether the last frame before the
attempt is far, with the outcomes of the attempts that start near and far.

  python scripts/test/demo_coverage.py --demos dataset/script-demos-self-collected/train \
    --held-out dataset/script-demos-self-collected/val \
    --runs outputs/diagnosis/pod/n100/nogoal outputs/diagnosis/pod/n100/ft-script
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.training.policy import load_policy
from attempt_outcomes import attempts

BINS = (0, 360, 720, 1080, 1440, 1800)       # control steps


def demo_latents(root):
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    return np.concatenate([np.load(f)['latents'] for f in files])


def nearest(query, ref, norm, chunk=1024):
    """Distance from every query latent to its nearest reference latent (z-scored)."""
    q = norm(torch.from_numpy(query).cuda())
    out = [torch.cdist(q[s:s+chunk], ref).min(1).values for s in range(0, len(q), chunk)]
    return torch.cat(out).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--demos', type=Path, required=True, help='Demonstrations the distances are measured to')
    p.add_argument('--held-out', type=Path, required=True, help='Held-out demonstrations: the reference distances')
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Output directories of diagnose_failures.py')
    p.add_argument('--policy', default='checkpoints/policy/df-smwm-c1-sigma04/policy.pt', help='Latent statistics')
    p.add_argument('--quantile', type=float, default=.95)
    p.add_argument('--out', type=Path, default=None, help='Write the numbers as JSON')
    args = p.parse_args()
    _, info = load_policy(args.policy, 'cpu')
    zm, zs = (torch.tensor(info[k], device='cuda') for k in ('z_mean', 'z_std'))
    norm = lambda z: (z.float()-zm)/zs  # noqa: E731
    ref = norm(torch.from_numpy(demo_latents(args.demos)).cuda())
    held = nearest(demo_latents(args.held_out), ref, norm)
    limit = float(np.quantile(held, args.quantile))
    quant = lambda d: [round(float(x), 2) for x in np.quantile(d, (.5, .9, .95, .99))]  # noqa: E731
    report = dict(limit=limit, quantile=args.quantile, held_out=dict(frames=len(held), quantiles=quant(held)), runs={})
    for run in args.runs:
        files = sorted((run/'episodes').glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no episodes in {run}')
        dist, steps, near, far = [], [], Counter(), Counter()
        for f in files:
            d = nearest(np.load(f.with_suffix('.npz'))['latents'], ref, norm)
            dist.append(d)
            steps.append(np.arange(len(d))*STRIDE)
            for step, _, outcome in attempts(json.loads(f.read_text())):
                if step < 1:
                    raise ValueError(f'{f}: grasp attempt at step {step} has no frame before it')
                (far if d[(step-1)//STRIDE] > limit else near)[outcome] += 1
        dist, steps = np.concatenate(dist), np.concatenate(steps)
        by_time = {f'{a}-{b}': float((dist[(steps >= a) & (steps < b)] > limit).mean()) for a, b in zip(BINS, BINS[1:])}
        outcome = lambda c: dict(attempts=sum(c.values()), **{k: c[k]/max(1, sum(c.values()))  # noqa: E731
                                                            for k in ('placed', 'dropped', 'not_lifted', 'none')})
        report['runs'][run.name] = dict(frames=len(dist), quantiles=quant(dist), far=float((dist > limit).mean()),
                                        far_by_time=by_time, attempts_near=outcome(near), attempts_far=outcome(far))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    print(f"far = nearest-demo distance above {limit:.2f}, the {args.quantile:.0%} quantile of held-out demonstration frames\n")
    print('| frames of | frames | distance median / 90% / 95% / 99% | far | far by control step '
          + ' / '.join(f'{a}-{b}' for a, b in zip(BINS, BINS[1:])) + ' |')
    print('|---|---|---|---|---|')
    print(f"| held-out demonstrations | {len(held)} | {' / '.join(map(str, report['held_out']['quantiles']))} | "
          f"{1-args.quantile:.0%} | — |")
    for name, r in report['runs'].items():
        print(f"| {name} | {r['frames']} | {' / '.join(map(str, r['quantiles']))} | {r['far']:.0%} | "
              + ' / '.join(f'{v:.0%}' for v in r['far_by_time'].values()) + ' |')
    print('\n| run | attempts from a near frame: count, placed / dropped / not lifted / none | from a far frame: same |')
    print('|---|---|---|')
    for name, r in report['runs'].items():
        cell = lambda a: f"{a['attempts']}: {a['placed']:.0%} / {a['dropped']:.0%} / {a['not_lifted']:.0%} / {a['none']:.0%}"  # noqa: E731
        print(f"| {name} | {cell(r['attempts_near'])} | {cell(r['attempts_far'])} |")


if __name__ == '__main__':
    main()
