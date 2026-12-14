"""How much policies with the alignment input respond to that input, on the decision frames of one closed-loop run.

For every decision frame of a diagnose_failures.py run that recorded align_estimate and align_truth (--variant align
or servo), each policy predicts its first action block (zero noise) with the alignment input set to:
  estimate   the recorded estimate (what the policy saw in that run, for the run's own policy);
  0 mm       offset (0, 0), valid;
  60 mm      offset of 60 mm along the direction of the true offset (+x when the true offset is 0), valid;
and, for the horizontal response, the estimate shifted by +10 mm in x and in y.

Per group of frames (hand contact from the recorded truth; wrist height from the recorded proprio relative to the
reset height; true offset size) it prints, per policy:
  dz est / 0 / 60   wrist height change of the first block, summed over its 5 control steps, in action units
                    (the units of Experiment 10.7; 1 unit = 15 mm of commanded target)
  gain              mean change of the predicted horizontal displacement over the block per metre of input
                    shift (x and y averaged); a controller that cancels the offset within the block has -1
  |dxy|             median predicted horizontal displacement over the block (mm)

  PYTHONPATH=. python scripts/test/align_input_sensitivity.py --run outputs/diagnosis/gcp/student-align-10k-align \
      --policies best=outputs/train/best.pt r3=outputs/train/student-height-5k/policy.pt
"""
import argparse
import glob

import numpy as np
import torch

from assignment.training.training.finetune_align import align_features
from assignment.training.training.policy import load_policy

SCALE = .015          # wrist action_scale (m per action unit per control step)


def load_run(run):
    z, est, tru, height, touch = [], [], [], [], []
    for f in sorted(glob.glob(f'{run}/episodes/*.npz')):
        with np.load(f) as d:
            n = len(d['latents'])
            steps = np.arange(n)*5
            p = d['proprio']
            z.append(d['latents'])
            est.append(d['align_estimate'])
            tru.append(d['align_truth'])
            height.append(p[steps, 2]-p[0, 52])        # the episode starts at the reset height target
            touch.append(d['truth_object_hand_contacts'][steps].sum(1) > 0)
    return [np.concatenate(a) for a in (z, est, tru, height, touch)]


def groups(tru, height, touch):
    valid = tru[:, 2] > 0
    mag = np.linalg.norm(tru[:, :2], axis=1)*1000
    low, near, high = height < -.003, (height >= -.003) & (height < .02), height >= .02
    free = valid & ~touch
    return {
        'not touching, below reset −3 mm, offset < 10 mm': free & low & (mag < 10),
        'not touching, below reset −3 mm, offset 10–30 mm': free & low & (mag >= 10) & (mag < 30),
        'not touching, below reset −3 mm, offset 30–100 mm': free & low & (mag >= 30) & (mag < 100),
        'not touching, reset height, offset < 30 mm': free & near & (mag < 30),
        'not touching, reset height, offset 30–100 mm': free & near & (mag >= 30) & (mag < 100),
        'not touching, carry height, offset < 30 mm': free & high & (mag < 30),
        'not touching, carry height, offset 30–100 mm': free & high & (mag >= 30) & (mag < 100),
        'touching, offset < 30 mm': valid & touch & (mag < 30),
        'touching, offset ≥ 30 mm': valid & touch & (mag >= 30),
    }


@torch.no_grad()
def first_block(policy, info, z, v, device):
    zm, zs = torch.tensor(info['z_mean'], device=device), torch.tensor(info['z_std'], device=device)
    am, ast = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
    out = []
    for i in range(0, len(z), 2048):
        zn = (torch.tensor(z[i:i+2048], device=device).float()-zm)/zs
        x = align_features(torch.tensor(v[i:i+2048], device=device))
        b = policy.sample(zn[:, None], 16, 10, 0, None, proprio=x, noise=0.)[:, 0].cpu().numpy()
        out.append(np.clip(b*ast+am, -1, 1).reshape(len(b), 5, -1)[:, :, :3].sum(1))
    return np.concatenate(out)        # (frames, 3): wrist x, y, z summed over the block, action units


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--policies', nargs='+', required=True, help='name=path')
    args = p.parse_args()
    z, est, tru, height, touch = load_run(args.run)
    direction = tru[:, :2]/np.maximum(np.linalg.norm(tru[:, :2], axis=1, keepdims=True), 1e-9)
    direction[np.linalg.norm(tru[:, :2], axis=1) == 0] = (1, 0)
    inputs = dict(estimate=est)
    for name, size in (('0 mm', 0.), ('60 mm', .06)):
        v = np.zeros_like(est)
        v[:, :2], v[:, 2] = size*direction, 1
        inputs[name] = v
    for name, axis in (('+x', 0), ('+y', 1)):
        v = est.copy()
        v[:, axis] += .01
        inputs[name] = v
    found = groups(tru, height, touch)
    print(f'{len(z)} decision frames of {args.run}')
    for spec in args.policies:
        name, path = spec.split('=', 1)
        policy, info = load_policy(path, 'cuda')
        pred = {k: first_block(policy, info, z, v, 'cuda') for k, v in inputs.items()}
        print(f'\n## {name} ({path})\n')
        print('| frames | n | dz est | dz 0 mm | dz 60 mm | gain | |dxy| est (mm) |')
        print('|---|---|---|---|---|---|---|')
        for g, m in found.items():
            if m.sum() < 20:
                continue
            gain = ((pred['+x'][m, 0]-pred['estimate'][m, 0]).mean()
                    + (pred['+y'][m, 1]-pred['estimate'][m, 1]).mean())/2*SCALE/.01
            dxy = np.median(np.linalg.norm(pred['estimate'][m, :2], axis=1))*SCALE*1000
            print(f"| {g} | {m.sum()} | {pred['estimate'][m, 2].mean():+.2f} | {pred['0 mm'][m, 2].mean():+.2f} | "
                  f"{pred['60 mm'][m, 2].mean():+.2f} | {gain:+.3f} | {dxy:.1f} |")


if __name__ == '__main__':
    main()
