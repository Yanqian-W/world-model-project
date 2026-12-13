"""Offline probe: which subgoal, given to the policy in which way, helps predict the scripted expert's actions.

MLP probes on frozen frame latents predict the clean action chunk (16 blocks, normalized as the policy's) of the
slot-order scripted demonstrations (finetune_policy.py --data). Every probe has the same hidden size; they differ
only in how the subgoal latent g enters:
  none       z                      (the current policy's input)
  concat     [z, g]
  diff       [z, g - z]
  film       z through the MLP, every hidden layer scaled and shifted by linear maps of g (zero-initialized,
             as AdaLN-zero in the policy)
  readout    [z, r(g) - r(z)]       r: a linear readout of the proprioception and the placed count, fitted on the
                                    training frames (ridge), so only readable quantities of the subgoal are used

Subgoals (frame indices of the same episode in training; the test-time kinds are given below):
  milestone  the first frame at which the placed count exceeds the count at the anchor (the last frame after
             the fourth box)
  ahead80    the frame 80 control steps (16 frames) later, clipped to the last frame

Evaluation on the validation demonstrations, with the subgoal taken
  same       from the same episode, as in training (hindsight; what the policy would see if the subgoal were the
             future of its own trajectory)
  clean      from a noise-free scripted run of the same scene (--clean-val): milestone is the first frame of that
             run whose placed count exceeds the anchor's, ahead80 the frame of that run 80 steps after the anchor's
             time. This is the kind of subgoal available at test time, a scripted run of the scene; 80 % of the
             validation demonstrations have execution noise, so their trajectories differ from it.
  predicted  (milestone only, with --goal-model) the goal model's prediction from the episode's first frame and
             the frame's placed count (4 placed: the prediction for the fourth box), so no rendered subgoal at all
             (assignment.training.training.goal_model)
  mean       (milestone only, with --goal-model) the training mean of the milestone latent for that placed count,
             the same for every scene: what is left of the gain when the subgoal carries no scene information
Metrics: MSE of the first block and of the whole chunk, over all frames and by scripted phase.

With --train-goal-models (goal_model.py checkpoints trained with --folds N --holdout i, one per fold) the milestone
probes are trained on predicted subgoals instead of the same episode's: each training frame gets the prediction,
from its episode's first frame and its placed count, of the model that left its scene out (cross-fitting), so the
probe learns how far to trust a predicted subgoal, as a policy trained with the goal model would.

With --stall-run (a diagnose_failures.py run of an image-only policy) and --clean-eval (noise-free scripted runs
of the evaluation scenes), the probes are also applied to the frames of the run's stopped episodes (no grasp
attempt in the last 447 steps; frames from 150 steps after the last attempt) with the milestone subgoal of the
clean run at the episode's stable tower count + 1; reported is the predicted wrist horizontal action of the first
block and the largest over the chunk (raw units), which shows whether the subgoal makes the first block move.

  PYTHONPATH=.:scripts/test python scripts/test/goal_probe.py --init outputs/train/ft-slot-10k/policy.pt \\
      --data dataset/script-demos-slot-self-collected/train --val-data dataset/script-demos-slot-self-collected/val \\
      --clean-val <dir> --clean-eval <dir> --stall-run outputs/diagnosis/gcp/ft-slot-10k --out <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

GOALS = ('milestone', 'ahead80')
MODES = ('none', 'concat', 'diff', 'film', 'readout')
HORIZON, AHEAD = 16, 16


def milestone(placed):
    """(F,) frame index of the first later frame whose placed count exceeds the frame's own."""
    n = len(placed)
    out = np.full(n, n-1)
    for t in range(n):
        later = np.flatnonzero(placed[t:] > placed[t])
        if len(later):
            out[t] = t+later[0]
    return out


def first_reaching(placed, count):
    """Index of the first frame whose placed count is at least `count` (the last frame if never)."""
    hit = np.flatnonzero(placed >= count)
    return int(hit[0]) if len(hit) else len(placed)-1


class Episodes:
    """Frames of the scripted demonstrations of one split, with the indices of each frame's subgoals."""

    def __init__(self, root, info, min_placed=4):
        z, act, prop, placed, phase, ep, start, names, seeds, goal = [], [], [], [], [], [], [], [], [], {g: [] for g in GOALS}
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        offset = 0
        for i, f in enumerate(sorted(Path(root).glob('episodes/*.npz'))):
            with np.load(f) as d:
                meta = json.loads(str(d['meta']))
                if meta['max_placed'] < min_placed:
                    continue
                n = len(d['latents'])
                z.append(d['latents'].astype(np.float32))
                act.append((d['clean'].reshape(n, -1)-a_mean)/a_std)
                prop.append(d['proprio'])
                placed.append(d['placed'].astype(np.int64))
                phase.append([meta['phases'][k] for k in d['phase'][:, 0]])
                goal['milestone'].append(offset+milestone(d['placed']))
                goal['ahead80'].append(offset+np.minimum(np.arange(n)+AHEAD, n-1))
            ep.append(np.full(n, len(seeds)))
            start.append(offset)
            seeds.append(meta['scene_seed'])
            offset += n
        self.z = np.concatenate(z)
        self.actions = np.concatenate(act).astype(np.float32)
        self.proprio = np.concatenate(prop).astype(np.float32)
        self.placed = np.concatenate(placed)
        self.phase = np.array(sum(phase, []))
        self.episode = np.concatenate(ep)
        self.start = np.asarray(start)
        self.seeds = seeds
        self.goal = {g: np.concatenate(v) for g, v in goal.items()}
        self.end = np.r_[self.start[1:], offset]                       # exclusive end of each frame's episode
        self.limit = self.end[self.episode]

    def chunks(self, idx):
        steps = idx[:, None]+np.arange(HORIZON)
        mask = steps < self.limit[idx][:, None]
        steps = np.minimum(steps, self.limit[idx][:, None]-1)
        return self.actions[steps], mask


def clean_runs(root):
    """{scene seed: (latents, placed)} of noise-free scripted runs."""
    out = {}
    for f in sorted(Path(root).glob('episodes/*.npz')):
        with np.load(f) as d:
            out[json.loads(str(d['meta']))['scene_seed']] = (d['latents'].astype(np.float32), d['placed'].astype(np.int64))
    return out


class Probe(nn.Module):
    def __init__(self, mode, zdim, rdim, out, hidden=1024, depth=3):
        super().__init__()
        self.mode = mode
        extra = {'none': 0, 'concat': zdim, 'diff': zdim, 'film': 0, 'readout': rdim}[mode]
        self.inp = nn.Linear(zdim+extra, hidden)
        self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(depth-1))
        self.head = nn.Linear(hidden, out)
        if mode == 'film':
            self.film = nn.ModuleList(nn.Linear(zdim, 2*hidden) for _ in range(depth))
            for m in self.film:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z, g, rz, rg):
        x = {'none': z, 'concat': torch.cat([z, g], -1), 'diff': torch.cat([z, g-z], -1), 'film': z,
             'readout': torch.cat([z, rg-rz], -1)}[self.mode]
        h = self.inp(x)
        for i, layer in enumerate([None, *self.layers]):
            if layer is not None:
                h = layer(h)
            if self.mode == 'film':
                scale, shift = self.film[i](g).chunk(2, -1)
                h = h*(1+scale)+shift
            h = torch.nn.functional.gelu(h)
        return self.head(h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy whose latent and action normalization is used')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--val-data', type=Path, required=True)
    p.add_argument('--clean-val', type=Path, required=True, help='Noise-free scripted runs of the validation scenes')
    p.add_argument('--clean-eval', type=Path, help='Noise-free scripted runs of the evaluation scenes (with --stall-run)')
    p.add_argument('--stall-run', type=Path, help='diagnose_failures.py run of an image-only policy')
    p.add_argument('--goal-model', type=Path, help='goal_model.pt: adds the predicted and mean milestone subgoals')
    p.add_argument('--train-goal-models', nargs='+', type=Path,
                   help='Cross-fitted goal_model.pt files: train the milestone probes on their predictions')
    p.add_argument('--goals', nargs='+', choices=GOALS, default=list(GOALS))
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda'
    info = torch.load(args.init, map_location='cpu', weights_only=False)['info']
    z_mean, z_std = np.asarray(info['z_mean'], np.float32), np.asarray(info['z_std'], np.float32)
    norm = lambda z: (z-z_mean)/z_std
    train, val = Episodes(args.data, info), Episodes(args.val_data, info)
    clean = clean_runs(args.clean_val)

    # linear readout of proprioception and the placed count (one-hot), fitted on the training frames
    target = np.concatenate([train.proprio, np.eye(5, dtype=np.float32)[train.placed]], 1)
    t_mean, t_std = target.mean(0), target.std(0)+1e-6
    X = np.c_[norm(train.z), np.ones(len(train.z), np.float32)]
    W = np.linalg.solve(X.T@X+1e-2*np.eye(X.shape[1]), X.T@((target-t_mean)/t_std)).astype(np.float32)
    readout = lambda z: np.c_[norm(z), np.ones(len(z), np.float32)]@W
    rdim = W.shape[1]

    model = None
    if args.goal_model is not None:
        from assignment.training.training.goal_model import STAGES, load
        model, gm_mean, gm_std = load(args.goal_model, dev)
        if not (np.allclose(gm_mean, z_mean) and np.allclose(gm_std, z_std)):
            raise ValueError('the goal model was trained with another latent normalization than --init')
        mean_k = np.stack([train.z[train.goal['milestone'][train.placed == j]].mean(0) for j in range(STAGES)])

    def goal_latents(data, kind, source, idx):
        if source == 'same':
            return data.z[data.goal[kind][idx]]
        if source in ('predicted', 'mean'):
            k = np.minimum(data.placed[idx], STAGES-1)
            if source == 'mean':
                return mean_k[k]
            z0 = torch.from_numpy(norm(data.z[data.start[data.episode[idx]]])).to(dev)
            with torch.no_grad():
                g = torch.cat([model(z0[i:i+8192], torch.from_numpy(k[i:i+8192]).to(dev))
                               for i in range(0, len(idx), 8192)]).cpu().numpy()
            return g*z_std+z_mean
        out = np.empty((len(idx), data.z.shape[1]), np.float32)
        for j, t in enumerate(idx):
            zc, pc = clean[data.seeds[data.episode[t]]]
            if kind == 'milestone':
                k = first_reaching(pc, data.placed[t]+1)
            else:
                k = min(t-data.start[data.episode[t]]+AHEAD, len(zc)-1)
            out[j] = zc[k]
        return out

    report = dict(train_frames=len(train.z), val_frames=len(val.z), results={})
    val_idx = np.arange(len(val.z))
    yv, mv = val.chunks(val_idx)
    yv, mv = torch.from_numpy(yv).to(dev), torch.from_numpy(mv).to(dev)
    phases = sorted(set(val.phase))
    zv = torch.from_numpy(norm(val.z)).to(dev)
    rzv = torch.from_numpy(readout(val.z)).to(dev)
    predicted_train = None
    if args.train_goal_models:
        if model is None or args.goals != ['milestone']:
            raise ValueError('--train-goal-models needs --goal-model and --goals milestone')
        folds = {}
        for path in args.train_goal_models:
            m, m_mean, m_std, (n, holdout) = load(path, dev, fold=True)
            if not (np.allclose(m_mean, z_mean) and np.allclose(m_std, z_std)):
                raise ValueError(f'{path} was trained with another latent normalization than --init')
            folds[holdout] = (n, m)
        n = next(iter(folds.values()))[0]
        if sorted(folds) != list(range(n)) or any(v[0] != n for v in folds.values()):
            raise ValueError(f'--train-goal-models must hold one model per fold 0..{n-1}')
        seed = np.asarray(train.seeds)[train.episode]
        k = np.minimum(train.placed, STAGES-1)
        predicted_train = np.empty_like(train.z)
        with torch.no_grad():
            for holdout, (_, m) in folds.items():
                rows = np.flatnonzero(seed % n == holdout)
                z0 = torch.from_numpy(norm(train.z[train.start[train.episode[rows]]])).to(dev)
                predicted_train[rows] = torch.cat([m(z0[i:i+8192], torch.from_numpy(k[rows[i:i+8192]]).to(dev))
                                                   for i in range(0, len(rows), 8192)]).cpu().numpy()
        predicted_train = predicted_train*z_std+z_mean
        report['train_goal'] = 'predicted (cross-fitted)'
    sources = {k: ('same', 'clean')+(('predicted', 'mean') if model is not None and k == 'milestone' else ())
               for k in GOALS}
    gval = {(k, s): goal_latents(val, k, s, val_idx) for k in args.goals for s in sources[k]}
    probes = {}
    Zt = torch.from_numpy(norm(train.z)).to(dev)
    Rt = torch.from_numpy(readout(train.z)).to(dev)
    At = torch.from_numpy(train.actions).to(dev)
    Lt = torch.from_numpy(train.limit).to(dev)
    Gt = {k: torch.from_numpy(v).to(dev) for k, v in train.goal.items()}
    if predicted_train is not None:
        Pt, PRt = torch.from_numpy(norm(predicted_train)).to(dev), torch.from_numpy(readout(predicted_train)).to(dev)
    offsets = torch.arange(HORIZON, device=dev)
    for kind in args.goals:
        for mode in args.modes:
            if mode == 'none' and kind != args.goals[0]:
                probes[(kind, mode)] = probes[(args.goals[0], mode)]
                report['results'][f'{kind}/{mode}'] = report['results'][f'{args.goals[0]}/{mode}']
                continue
            torch.manual_seed(args.seed)
            gen = torch.Generator(dev).manual_seed(args.seed)
            net = Probe(mode, 192, rdim, HORIZON*train.actions.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
            for step in range(args.steps):
                idx = torch.randint(len(Zt), (args.batch,), device=dev, generator=gen)
                steps = idx[:, None]+offsets
                m = steps < Lt[idx][:, None]
                y = At[torch.minimum(steps, Lt[idx][:, None]-1)]
                if predicted_train is None:
                    gi = Gt[kind][idx]
                    g, rg = Zt[gi], Rt[gi]
                else:
                    g, rg = Pt[idx], PRt[idx]
                pred = net(Zt[idx], g, Rt[idx], rg).view(len(idx), HORIZON, -1)
                loss = (((pred-y)**2).mean(-1)*m).sum()/m.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            net.eval()
            probes[(kind, mode)] = net
            res = {}
            with torch.no_grad():
                for source in sources[kind]:
                    gn = gval[(kind, source)]
                    g = torch.from_numpy(norm(gn)).to(dev)
                    rg = torch.from_numpy(readout(gn)).to(dev)
                    pred = torch.cat([net(zv[i:i+8192], g[i:i+8192], rzv[i:i+8192], rg[i:i+8192])
                                      for i in range(0, len(zv), 8192)]).view(len(zv), HORIZON, -1)
                    err = ((pred-yv)**2).mean(-1)
                    first = err[:, 0].cpu().numpy()
                    chunk = ((err*mv).sum(1)/mv.sum(1)).cpu().numpy()
                    res[source] = dict(first=float(first.mean()), chunk=float(chunk.mean()),
                                       by_phase={ph: dict(first=float(first[val.phase == ph].mean()),
                                                          chunk=float(chunk[val.phase == ph].mean())) for ph in phases})
            report['results'][f'{kind}/{mode}'] = res
            print(kind, mode, json.dumps({s: dict(first=round(r['first'], 4), chunk=round(r['chunk'], 4)) for s, r in res.items()}), flush=True)

    if args.stall_run is not None:
        from failure_modes import unfinished
        from tower_departures import stable_members
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        evalc = clean_runs(args.clean_eval)
        zs, gs = [], []
        for f in sorted(Path(args.stall_run, 'episodes').glob('*.json')):
            r = json.loads(f.read_text())
            if r['max_placed'] >= 4 or unfinished(r) != 'stopped trying':
                continue
            with np.load(f.with_suffix('.npz')) as d:
                truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
                lat = d['latents'].astype(np.float32)
            count = int(stable_members(r, truth)[r['steps']].sum())
            start = max([e['step'] for e in r['events'] if e['event'] == 'grasp_attempt'], default=0)
            zc, pc = evalc[r['scene_seed']]
            frames = lat[(start+150)//5:]
            zs.append(frames)
            gs.append(np.repeat(zc[first_reaching(pc, count+1)][None], len(frames), 0))
        zs, gs = np.concatenate(zs), np.concatenate(gs)
        stall = {}
        with torch.no_grad():
            z, g = torch.from_numpy(norm(zs)).to(dev), torch.from_numpy(norm(gs)).to(dev)
            rz, rg = torch.from_numpy(readout(zs)).to(dev), torch.from_numpy(readout(gs)).to(dev)
            for mode in args.modes:
                net = probes[('milestone', mode)]
                pred = net(z, g, rz, rg).view(len(zs), HORIZON, 5, 25).cpu().numpy()
                raw = np.clip(pred*a_std.reshape(5, 25)+a_mean.reshape(5, 25), -1, 1)
                horizontal = np.linalg.norm(raw[..., :2].mean(2), axis=-1)          # (N, 16)
                stall[mode] = dict(first=float(horizontal[:, 0].mean()), largest=float(horizontal.max(1).mean()),
                                   by_block=horizontal.mean(0).round(3).tolist())
                print('stall frames', mode, stall[mode], flush=True)
        report['stall'] = dict(frames=len(zs), **stall)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
