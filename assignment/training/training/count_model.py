"""A placed-count classifier: from the latent of the current frame, how many boxes are in the tower (0..4).

An agent conditioned on one subgoal (goal_model.subgoal_features mode 'k') uses it at test time to pick the subgoal:
the generator's subgoal for k = the predicted count (Experiment 3.5, 3.6). The target is the official placed count
before the frame's block (it leaves out a box the hand touches): the demonstrations' per-frame placed count, and for
a closed-loop rollout (collect_rollouts.py) the count after the control step before the frame (0 at the first frame).

Trained on the training demonstrations (--data) and the rollouts whose scene seed % 5 != 0; reported on the
validation demonstrations (--val-data) and the rollouts with seed % 5 == 0: accuracy over all frames and by true
count, and the confusion matrix. Latents are normalized with the policy's z_mean and z_std (--init).

  python -m assignment.training.training.count_model --init outputs/train/ft-slot-10k/policy.pt \\
      --data dataset/script-demos-slot-self-collected/train --val-data dataset/script-demos-slot-self-collected/val \\
      --self dataset/self-rollouts-self-collected/t1-stuck dataset/self-rollouts-self-collected/b-stuck \\
      --out outputs/train/count-model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

CLASSES = 5


class CountModel(nn.Module):
    def __init__(self, zdim=192, hidden=512, depth=2):
        super().__init__()
        layers, width = [], zdim
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.GELU()]
            width = hidden
        self.net = nn.Sequential(*layers, nn.Linear(width, CLASSES))

    def forward(self, z):
        return self.net(z)


def load(path, device='cuda'):
    """(model, z_mean, z_std) saved by main()."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = CountModel(**ckpt['config'])
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval(), np.asarray(ckpt['z_mean'], np.float32), np.asarray(ckpt['z_std'], np.float32)


def demonstration_frames(root):
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    z, count = [], []
    for f in files:
        with np.load(f) as d:
            z.append(d['latents'].astype(np.float32))
            count.append(d['placed'].astype(np.int64))
    return np.concatenate(z), np.concatenate(count)


def rollout_frames(roots, val):
    """Frames of the rollouts with seed % 5 == 0 (val) or != 0."""
    z, count = [], []
    for root in roots:
        files = [f for f in sorted(Path(root).glob('episodes/*.npz')) if (int(f.stem) % 5 == 0) == val]
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        for f in files:
            with np.load(f) as d:
                lat, placed = d['latents'].astype(np.float32), d['placed'].astype(np.int64)
            frames = np.arange(len(lat))
            z.append(lat)
            count.append(np.where(frames > 0, placed[np.maximum(frames*5-1, 0)], 0))
    return np.concatenate(z), np.concatenate(count)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy whose latent normalization is used')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--val-data', type=Path, required=True)
    p.add_argument('--self', dest='self_dirs', type=Path, nargs='+', required=True, help='collect_rollouts.py outputs')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda'
    info = torch.load(args.init, map_location='cpu', weights_only=False)['info']
    z_mean, z_std = np.asarray(info['z_mean'], np.float32), np.asarray(info['z_std'], np.float32)
    norm = lambda z: torch.from_numpy((z-z_mean)/z_std).to(dev)
    dz, dc = demonstration_frames(args.data)
    rz, rc = rollout_frames(args.self_dirs, val=False)
    Z, C = norm(np.concatenate([dz, rz])), torch.from_numpy(np.concatenate([dc, rc])).to(dev)
    model = CountModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator(dev).manual_seed(args.seed)
    for step in range(args.steps):
        idx = torch.randint(len(Z), (args.batch,), device=dev, generator=gen)
        loss = nn.functional.cross_entropy(model(Z[idx]), C[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step+1) % 1000 == 0:
            print(json.dumps(dict(step=step+1, loss=float(loss))), flush=True)
    model.eval()
    report = dict(train_frames=len(Z), val={})
    for name, (z, c) in dict(demonstrations=demonstration_frames(args.val_data),
                             rollouts=rollout_frames(args.self_dirs, val=True)).items():
        with torch.no_grad():
            pred = torch.cat([model(norm(z[i:i+65536])).argmax(-1) for i in range(0, len(z), 65536)]).cpu().numpy()
        confusion = np.zeros((CLASSES, CLASSES), int)
        np.add.at(confusion, (c, pred), 1)
        report['val'][name] = dict(frames=len(c), accuracy=float((pred == c).mean()),
                                   by_count=[float((pred[c == j] == j).mean()) if (c == j).any() else None
                                             for j in range(CLASSES)],
                                   confusion=confusion.tolist())
    print(json.dumps(report['val'], indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), config=dict(zdim=192, hidden=512, depth=2), z_mean=z_mean, z_std=z_std,
                    init=str(args.init), args={k: str(v) for k, v in vars(args).items()}), args.out/'count_model.pt')
    (args.out/'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
