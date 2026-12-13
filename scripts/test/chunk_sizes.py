"""How large the policy's predicted action blocks are on stalled frames, on frames around grasp attempts and on the
demonstrations' phases, and which demonstration phase the stalled frames are nearest to (Experiment 5.5, 6.2).

Stalled frames: in episodes of diagnose_failures.py runs that stopped trying (failure_modes.unfinished), the frames from
150 control steps after the last grasp attempt to the end. Around grasp attempts: from 50 steps before to 100 after
each attempt begins. Demonstration frames come from the slot-order demonstrations (--demos), grouped by the
controller's phase. The policy samples its chunk of 16 blocks from each frame's latent alone (image-only policies;
noise 0, as in the evaluation). Per block, printed: the wrist action (norm of the three wrist components, averaged
over the 5 control steps of the block), and separately its horizontal part, its vertical part and the mean absolute
finger action. Nearest neighbour: L2 in latent space over all frames of the demonstrations' episodes.

  python scripts/test/chunk_sizes.py --policy outputs/train/ft-slot-10k/policy.pt \\
      --runs T1=outputs/diagnosis/gcp/ft-slot-10k B=outputs/diagnosis/gcp/ft-slot-nosettle-10k
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.planning.agent import LatentPolicyAgent
from failure_modes import unfinished

BLOCKS = [0, 1, 2, 3, 5, 7, 10, 11, 15]


def sizes(agent, z):
    """(frames, 16, 4): wrist norm, wrist horizontal, wrist vertical, fingers, per block."""
    z = torch.tensor(np.asarray(z, np.float32), device='cuda')
    out = []
    for i in range(0, len(z), 512):
        with agent._autocast():
            out.append(agent.policy.sample(((z[i:i+512]-agent.z_mean)/agent.z_std)[:, None], 16, agent.n_steps,
                                           agent.lag, agent.generator, noise=0).float().cpu().numpy())
    raw = np.clip(np.concatenate(out)*agent.a_std+agent.a_mean, -1, 1).reshape(len(z), 16, STRIDE, 25)
    wrist = raw[..., :3]
    mean = wrist.mean(2)
    return np.stack([np.linalg.norm(wrist, axis=-1).mean(-1), np.linalg.norm(mean[..., :2], axis=-1),
                     np.abs(mean[..., 2]), np.abs(raw[..., 3:]).mean((-1, -2))], -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True)
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--runs', nargs='+', required=True, help='name=directory of a diagnose_failures.py run')
    p.add_argument('--demos', type=Path, default=Path('dataset/script-demos-slot-self-collected/val'))
    p.add_argument('--demo-episodes', type=int, default=150, help='Demonstration episodes for the per-phase sizes')
    args = p.parse_args()
    agent = LatentPolicyAgent(args.policy, world_model=args.world_model, generate=16, execute=1, noise=0)
    files = sorted(args.demos.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.demos}')
    demo_z, demo_phase, groups = [], [], defaultdict(list)
    for i, f in enumerate(files):
        with np.load(f) as d:
            names = json.loads(str(d['meta']))['phases']
            z, phase = d['latents'].astype(np.float32), d['phase'][:, 0]
        demo_z.append(z)
        demo_phase += [names[k] for k in phase]
        if i < args.demo_episodes:
            for k, name in enumerate(names):
                groups['demo '+name].append(z[phase == k])
    demo_z = torch.tensor(np.concatenate(demo_z), device='cuda')
    demo_phase = np.array(demo_phase)
    for run in args.runs:
        name, root = run.split('=')
        stalled, around = [], []
        for f in sorted(Path(root).glob('episodes/*.json')):
            r = json.loads(f.read_text())
            with np.load(f.with_suffix('.npz')) as d:
                z = d['latents'].astype(np.float32)
            starts = [e['step'] for e in r['events'] if e['event'] == 'grasp_attempt' and e['step'] <= r['steps']]
            if r['max_placed'] < 4 and unfinished(r) == 'stopped trying':
                stalled.append(z[(max(starts, default=0)+150)//STRIDE:])
            for s in starts:
                around.append(z[max(0, (s-50)//STRIDE):(s+100)//STRIDE])
        stalled = np.concatenate(stalled)
        groups[f'{name} stalled'] = [stalled]
        groups[f'{name} around attempts'] = around
        near, dist = [], []
        for i in range(0, len(stalled), 1024):
            d, j = torch.cdist(torch.tensor(stalled[i:i+1024], device='cuda'), demo_z).min(1)
            near += list(demo_phase[j.cpu().numpy()])
            dist += list(d.cpu().numpy())
        count = Counter(near)
        print(f'{name}: {len(stalled)} stalled frames; nearest demonstration phase',
              {k: f'{v/len(near):.0%}' for k, v in count.most_common(5)}, f'median distance {np.median(dist):.2f}')
    result = {k: sizes(agent, np.concatenate(v)) for k, v in groups.items() if sum(len(x) for x in v)}
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    for j, label in enumerate(('wrist', 'wrist horizontal', 'wrist vertical', 'fingers')):
        print(f'== {label}, mean per block', [b+1 for b in BLOCKS])
        for k, m in result.items():
            print(f'{k:32s}', m[:, BLOCKS, j].mean(0))


if __name__ == '__main__':
    main()
