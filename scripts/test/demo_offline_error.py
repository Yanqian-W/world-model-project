"""Offline error of policies on recorded scripted demonstrations, by controller phase.

Every frame of the episodes in --data (written by collect_script.py) is given to each policy the way the
agents give it (the frame's latent, z-scored; also the frame's proprioception for a policy trained with it)
and the first action block is sampled --samples times (fixed seed, the agents' sampler: 10 Euler steps,
lag 0). Each sample is turned into the actions the simulator would receive (de-normalized, clipped to
[-1, 1]) and compared with the controller's clean actions. An error is the mean squared difference in the
policies' normalized action units, over the block's 5 steps and the dims of a group (all 25, the 3 wrist
dims, the 22 finger dims), averaged over the frames of each controller phase (phase of the block's first
step):
  sample      one sample: what an agent executes
  mean of K   the mean of the K samples: the policy's average prediction, comparable with the references
References, from the clean actions of --ref-data:
  global mean the mean action over all frames (its error is the spread of the labels)
  phase mean  the mean action of the frame's phase (it is told the phase; the policies are not)

  python scripts/test/demo_offline_error.py --data dataset/script-demos-self-collected/val \
    --ref-data dataset/script-demos-self-collected/train \
    --policies released=checkpoints/policy/df-smwm-c1-sigma04/policy.pt ft-script=outputs/train/ft-script/policy.pt \
    --out outputs/diagnosis/pod/demo-offline-error/val.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy

PHASES = ('clear', 'approach', 'descend', 'close', 'lift', 'transport', 'lower', 'release', 'retreat', 'settle',
          'failed_grasp')
GROUPS = dict(all=slice(0, RAW_ACTION_DIM), wrist=slice(0, 3), fingers=slice(3, RAW_ACTION_DIM))


def load(root, episodes):
    files = sorted(Path(root).glob('episodes/*.npz'))[:episodes]
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    z, clean, proprio, phase = [], [], [], []
    for f in files:
        with np.load(f) as d:
            names = json.loads(str(d['meta']))['phases']
            z.append(d['latents'])
            clean.append(d['clean'])
            proprio.append(d['proprio'])
            phase += [names[p] for p in d['phase'][:, 0]]
    unknown = set(phase)-set(PHASES)
    if unknown:
        raise ValueError(f'phases not in PHASES: {unknown}')
    return np.concatenate(z), np.concatenate(clean), np.concatenate(proprio), np.array(phase), len(files)


@torch.no_grad()
def sample(path, z, proprio, k, batch):
    """(k, frames, STRIDE, 25) sampled first blocks, as executed actions in normalized units."""
    model, info = load_policy(path, 'cuda')
    zm, zs = (torch.tensor(info[key], device='cuda') for key in ('z_mean', 'z_std'))
    am, asd = (np.asarray(info[key], np.float32) for key in ('action_mean', 'action_std'))
    if model.cfg.proprio_dim:
        pm, ps = (torch.tensor(info[key], device='cuda') for key in ('proprio_mean', 'proprio_std'))
    gen = torch.Generator('cuda').manual_seed(0)
    out = np.empty((k, len(z), STRIDE, RAW_ACTION_DIM), np.float32)
    for s in range(0, len(z), batch):
        zb = ((torch.from_numpy(z[s:s+batch]).cuda().float()-zm)/zs)[:, None]
        pb = (torch.from_numpy(proprio[s:s+batch]).cuda()-pm)/ps if model.cfg.proprio_dim else None
        for j in range(k):
            with torch.autocast('cuda', amp_dtype()):
                x = model.sample(zb, 1, generator=gen, proprio=pb)[:, 0].float().cpu().numpy()
            raw = np.clip(x*asd+am, -1, 1)
            out[j, s:s+batch] = ((raw-am)/asd).reshape(-1, STRIDE, RAW_ACTION_DIM)
    return out, am, asd


def errors(pred, label, phase):
    """{group: {phase: mean error}} with 'all phases' included."""
    out = {}
    for g, dims in GROUPS.items():
        e = np.square(pred[..., dims]-label[..., dims]).mean((-1, -2))
        out[g] = {p: float(e[phase == p].mean()) for p in PHASES if (phase == p).any()}
        out[g]['all phases'] = float(e.mean())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Demonstrations to evaluate on')
    p.add_argument('--ref-data', type=Path, required=True, help='Demonstrations the references are computed from')
    p.add_argument('--policies', nargs='+', required=True, help='name=path')
    p.add_argument('--episodes', type=int, default=None, help='Use only the first N episodes of --data')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    z, clean, proprio, phase, episodes = load(args.data, args.episodes)
    _, ref_clean, _, ref_phase, _ = load(args.ref_data, None)
    columns, am, asd = {}, None, None
    for item in args.policies:
        name, path = item.split('=', 1)
        samples, a_mean, a_std = sample(path, z, proprio, args.samples, args.batch)
        if am is not None and not (np.array_equal(am, a_mean) and np.array_equal(asd, a_std)):
            raise ValueError(f'{name}: action normalization differs from the first policy')
        am, asd = a_mean, a_std
        label = ((clean.reshape(len(clean), -1)-am)/asd).reshape(clean.shape)
        columns[f'{name}: sample'] = errors(samples[0], label, phase)
        columns[f'{name}: mean of {args.samples}'] = errors(samples.mean(0), label, phase)
    ref = ((ref_clean.reshape(len(ref_clean), -1)-am)/asd).reshape(ref_clean.shape)
    phase_mean = {p: ref[ref_phase == p].mean(0) for p in set(phase)}
    columns = {'global mean': errors(np.broadcast_to(ref.mean(0), label.shape), label, phase),
               'phase mean': errors(np.stack([phase_mean[p] for p in phase]), label, phase),
               **columns}
    share = {p: float((phase == p).mean()) for p in PHASES if (phase == p).any()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(data=str(args.data), episodes=episodes, frames=len(z), share=share,
                                        errors=columns), indent=1))
    for g in GROUPS:
        print(f'\n{g} ({episodes} episodes, {len(z)} frames)\n')
        print('| phase | share | ' + ' | '.join(columns) + ' |')
        print('|---|---|' + '---|'*len(columns))
        for ph in [*share, 'all phases']:
            print(f"| {ph} | {share.get(ph, 1.):.1%} | " + ' | '.join(f'{c[g][ph]:.3f}' for c in columns.values()) + ' |')


if __name__ == '__main__':
    main()
