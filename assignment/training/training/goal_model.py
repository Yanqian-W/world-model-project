"""A subgoal generator: from the first frame of an episode and the number of boxes placed so far, predict the frame
latent at the moment the next box is placed, in slot order (Experiment 3.3).

It is trained on the slot-order scripted demonstrations only (finetune_policy.py --data layout): for every episode
that stacks all four boxes, the inputs are the latent of its first frame and k = 0..3, the target is the latent of
the first frame whose placed count reaches k + 1. At test time it needs nothing but the first camera frame, so an
agent can carry it instead of reading subgoal images rendered from the simulator.

Latents are normalized with the policy's z_mean and z_std (--init), as the policy and the probes see them. Reported
on the validation demonstrations, as the mean squared error in that normalized space, against the target of the same
demonstration and, with --clean-val, against the same frame of a noise-free scripted run of the scene (the subgoal
the probes of Experiment 7.1 use at test time); with two references for scale: the training mean of the target for
each k (the same subgoal for every scene) and the first frame itself.

With --folds N --holdout i the training scenes whose seed % N == i are left out, so that the model's predictions on
them are made without having seen the scene (cross-fitting: goal_probe.py --train-goal-models trains its probes on
such predictions).

--self adds closed-loop rollouts (collect_rollouts.py; Experiment 3.6): a rollout gives the pair (first latent, k)
for every k at which its tower became the slot-order tower of k + 1 boxes, i.e. the first control step at which
the boxes stable in the tower (outcomes.stable_members, debounced) are exactly boxes 0..k; the target is the
latent of the first frame at or after that step. Rollouts with seed % 5 == 0 are never trained on: they are the
'rollout validation' reference (the scenes the probes of Experiment 3.6 validate on). With --self-train the other
rollouts are trained on, after --holdout as the demonstrations; without it they are not used.

  python -m assignment.training.training.goal_model --init outputs/train/ft-slot-10k/policy.pt \\
      --data dataset/script-demos-slot-self-collected/train --val-data dataset/script-demos-slot-self-collected/val \\
      --clean-val dataset/script-clean-slot-self-collected/demo-val --out outputs/train/goal-model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

STAGES = 4


def milestone_frames(placed):
    """(STAGES,) index of the first frame whose placed count reaches k + 1, for k = 0..STAGES-1; -1 if never."""
    out = np.full(STAGES, -1)
    for k in range(STAGES):
        hit = np.flatnonzero(placed >= k+1)
        if len(hit):
            out[k] = hit[0]
    return out


def demonstration_pairs(root, min_placed=STAGES):
    """{scene seed: (first latent (D,), milestone latents (STAGES, D))} of the episodes that place min_placed boxes."""
    out = {}
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    for f in files:
        with np.load(f) as d:
            meta = json.loads(str(d['meta']))
            if meta['max_placed'] < min_placed:
                continue
            z = d['latents'].astype(np.float32)
            out[meta['scene_seed']] = (z[0], z[milestone_frames(d['placed'])])
    return out


class GoalModel(nn.Module):
    """MLP from [normalized first latent, one-hot k] to the normalized latent at the (k+1)-th placement."""

    def __init__(self, zdim=192, hidden=1024, depth=3):
        super().__init__()
        layers, width = [], zdim+STAGES
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.GELU()]
            width = hidden
        self.net = nn.Sequential(*layers, nn.Linear(width, zdim))

    def forward(self, z0, k):
        return self.net(torch.cat([z0, nn.functional.one_hot(k, STAGES).to(z0.dtype)], -1))


def load(path, device='cuda', fold=False):
    """(model, z_mean, z_std) saved by main(); with fold=True also (folds, holdout)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = GoalModel(**ckpt['config'])
    model.load_state_dict(ckpt['model'])
    out = model.to(device).eval(), np.asarray(ckpt['z_mean'], np.float32), np.asarray(ckpt['z_std'], np.float32)
    return out+((ckpt['folds'], ckpt['holdout']),) if fold else out


def scene_goals(model, z0):
    """(B, STAGES, D): the model's subgoals for k = 0..STAGES-1 from normalized first latents z0 (B, D)."""
    k = torch.arange(STAGES, device=z0.device).repeat(len(z0))
    return model(z0.repeat_interleave(STAGES, 0), k).view(len(z0), STAGES, z0.size(1))


def subgoal_features(goals, z, mode, k=None):
    """The policy's subgoal input from the scene's subgoals goals (B, STAGES, D) and the normalized frame latent
    z (B, D), all in the normalized latent space:
      'k'    [g_k, g_k - z] with k (B,) the placed count, clipped to STAGES-1 (2 D values)
      'all'  [g_0, ..., g_{STAGES-1}, g_0 - z, ..., g_{STAGES-1} - z] (2 STAGES D values)"""
    if mode == 'k':
        g = goals[torch.arange(len(z), device=z.device), k.clamp(max=STAGES-1)]
        return torch.cat([g, g-z], -1)
    if mode == 'all':
        return torch.cat([goals.flatten(1), (goals-z[:, None]).flatten(1)], -1)
    raise ValueError(mode)


def stack(pairs):
    seeds = sorted(pairs)
    z0 = np.repeat(np.stack([pairs[s][0] for s in seeds]), STAGES, 0)
    k = np.tile(np.arange(STAGES), len(seeds))
    target = np.concatenate([pairs[s][1] for s in seeds])
    return seeds, z0, k, target


def rollout_pairs(roots):
    """(seeds, first latents, k, target latents) of the slot-order milestones of collect_rollouts.py episodes."""
    from assignment.training.data.outcomes import stable_members
    seeds, z0, ks, target = [], [], [], []
    for root in roots:
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        for f in files:
            result = json.loads(f.with_suffix('.json').read_text())
            with np.load(f) as d:
                z = d['latents'].astype(np.float32)
                truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
            stable = stable_members(result, truth)
            for k in range(STAGES):
                want = np.arange(stable.shape[1]) <= k
                hit = np.flatnonzero((stable == want).all(1))
                if len(hit):
                    seeds.append(result['scene_seed'])
                    z0.append(z[0])
                    ks.append(k)
                    target.append(z[min(-(-hit[0]//5), len(z)-1)])
    return np.asarray(seeds), np.stack(z0), np.asarray(ks), np.stack(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy whose latent normalization is used')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--val-data', type=Path, required=True)
    p.add_argument('--clean-val', type=Path, help='Noise-free scripted runs of the validation scenes')
    p.add_argument('--self', dest='self_dirs', type=Path, nargs='+', help='collect_rollouts.py outputs')
    p.add_argument('--self-train', action='store_true', help='Train on the --self rollouts with seed %% 5 != 0')
    p.add_argument('--folds', type=int, default=1)
    p.add_argument('--holdout', type=int, default=None, help='Leave out the training scenes with seed %% folds == this')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda'
    info = torch.load(args.init, map_location='cpu', weights_only=False)['info']
    z_mean, z_std = np.asarray(info['z_mean'], np.float32), np.asarray(info['z_std'], np.float32)
    norm = lambda z: torch.from_numpy((z-z_mean)/z_std).to(dev)
    pairs = demonstration_pairs(args.data)
    if args.holdout is not None:
        pairs = {s: v for s, v in pairs.items() if s % args.folds != args.holdout}
    _, z0, k, target = stack(pairs)
    if args.self_dirs:
        rs, rz0, rk, rtarget = rollout_pairs(args.self_dirs)
        train = rs % 5 != 0
        if args.holdout is not None:
            train &= rs % args.folds != args.holdout
        rollout_val = (rz0[rs % 5 == 0], rk[rs % 5 == 0], rtarget[rs % 5 == 0])
        if args.self_train:
            z0, k, target = np.concatenate([z0, rz0[train]]), np.concatenate([k, rk[train]]), np.concatenate([target, rtarget[train]])
    val_seeds, vz0, vk, vtarget = stack(demonstration_pairs(args.val_data))
    Z0, K, T = norm(z0), torch.from_numpy(k).to(dev), norm(target)
    model = GoalModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator(dev).manual_seed(args.seed)
    log = []
    for step in range(args.steps):
        idx = torch.randint(len(Z0), (args.batch,), device=dev, generator=gen)
        loss = ((model(Z0[idx], K[idx])-T[idx])**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step+1) % 500 == 0:
            log.append(dict(step=step+1, loss=float(loss)))
            print(json.dumps(log[-1]), flush=True)
    model.eval()
    refs = {'same demonstration': vtarget}
    if args.clean_val is not None:
        clean = demonstration_pairs(args.clean_val, min_placed=0)
        missing = [s for s in val_seeds if s not in clean]
        if missing:
            raise ValueError(f'{len(missing)} validation scenes have no clean run, e.g. {missing[:3]}')
        # a clean run that never reaches k + 1 gives its last frame (index -1), as the probes' first_reaching does
        refs['clean run'] = np.concatenate([clean[s][1] for s in val_seeds])
    with torch.no_grad():
        pred = model(norm(vz0), torch.from_numpy(vk).to(dev)).cpu().numpy()
    mean_k = np.stack([((target[k == j]-z_mean)/z_std).mean(0) for j in range(STAGES)])
    candidates = {'goal model': pred, 'training mean for k': mean_k[vk], 'first frame': (vz0-z_mean)/z_std}
    report = dict(train_pairs=len(z0), val_pairs=len(vz0), log=log, mse={})
    if args.self_dirs:
        rz0v, rkv, rtv = rollout_val
        with torch.no_grad():
            rpred = model(norm(rz0v), torch.from_numpy(rkv).to(dev)).cpu().numpy()
        r = (rtv-z_mean)/z_std
        cands = {'goal model': rpred, 'training mean for k': mean_k[rkv], 'first frame': (rz0v-z_mean)/z_std}
        report['rollout_val_pairs'] = int(len(rkv))
        report['rollout_val_pairs_by_k'] = [int((rkv == j).sum()) for j in range(STAGES)]
        report['mse']['rollout validation'] = {name: dict(all=float(((c-r)**2).mean()),
                                                          by_k=[float(((c-r)[rkv == j]**2).mean()) for j in range(STAGES)])
                                               for name, c in cands.items()}
    for ref, value in refs.items():
        r = (value-z_mean)/z_std
        report['mse'][ref] = {name: dict(all=float(((c-r)**2).mean()),
                                         by_k=[float(((c-r)[vk == j]**2).mean()) for j in range(STAGES)])
                              for name, c in candidates.items()}
    print(json.dumps(report['mse'], indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), config=dict(zdim=192, hidden=1024, depth=3), z_mean=z_mean, z_std=z_std,
                    folds=args.folds, holdout=args.holdout, init=str(args.init), args={k: str(v) for k, v in vars(args).items()}), args.out/'goal_model.pt')
    (args.out/'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
