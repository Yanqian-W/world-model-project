"""Offline probe: which candidate variable, added to the image-only student's input, helps predict the expert's
actions on the student's own states (Experiment 3.6, step 1).

States and labels come from variable_labels.py (--labels, one directory per system; each episode names its
collect_rollouts.py episode, which gives the frame latents and the executed actions). The target is the expert's
first block (5 x 25 actions, normalized with the action statistics of --init). Every probe is the same MLP; they
differ only in what is concatenated to the normalized latent z:

  none       nothing (the current policy's input)
  align      the alignment offset and its valid bit (state_variables.GROUPS)
  place_xy   the horizontal offset of the held box from the tower top and its valid bit
  place_z    the height of the held box above the tower top and its valid bit
  subgoal        goal_model.subgoal_features mode 'k': [g_k, g_k - z], g_k the generator's subgoal from the
                 episode's first frame for k the official placed count before the frame (at most 3)
  subgoal_count  the same, but on the validation frames k is the count model's prediction (--count-model), as at
                 test time (training frames keep the true count, as finetune_goal.py)
  subgoal_all    mode 'all': all four subgoals and their differences from z
  command    the change of the commanded targets since the start (command_memory.py), divided by its std

align, place_xy and place_z are also run with Gaussian noise of --noise-mm (mm, per coordinate, valid entries only;
fresh noise every training batch, fixed noise on the validation frames). Offsets are divided by 50 mm.

The subgoals of the validation frames come from --goal-model; those of the training frames too, or, with
--goal-folds (goal_model.py --folds N --holdout i, needed when --goal-model was trained on the rollouts' training
scenes), from the fold whose holdout is seed % N, as in finetune_goal.py.

Scenes are split by seed (seed % 5 == 0: validation), the same scenes for every system. Reported per probe on the
validation frames: MSE over all frames, by expert phase, by action group (wrist horizontal: x, y of the 5 actions;
wrist height; fingers), by system, and in the grasp phases (approach, descend, close) by whether the box the wrist
is nearest is the expert's box. One random seed.

  PYTHONPATH=. python scripts/test/variable_probe.py --init outputs/train/ft-slot-10k/policy.pt \\
      --labels t1=dataset/variable-labels-self-collected/t1-stuck b=dataset/variable-labels-self-collected/b-stuck \\
      --goal-model outputs/train/goal-model/goal_model.pt --count-model outputs/train/count-model/count_model.pt --out outputs/diagnosis/gcp/variable-probe/report.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.state_variables import DIM, GROUPS, METRES

STRIDE, ACT = 5, 25
SCALE_M = .05
GRASP_PHASES = ('approach', 'descend', 'close')
ACTION_GROUPS = dict(wrist_xy=[a*ACT+j for a in range(STRIDE) for j in (0, 1)],
                     wrist_z=[a*ACT+2 for a in range(STRIDE)],
                     fingers=[a*ACT+j for a in range(STRIDE) for j in range(3, ACT)])


def load(labels):
    """Concatenated frames of all systems: dict of arrays."""
    from assignment.training.data.command_memory import command_change, from_env
    from cube_pick.varied_boxes import VariedBoxEnv
    env = VariedBoxEnv(seed=0)
    memory = from_env(env)
    env.close()
    out = defaultdict(list)
    for name, root in labels.items():
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        for f in files:
            with np.load(f) as d:
                lab = {k: d[k] for k in d.files}
            meta = json.loads(str(lab.pop('meta')))
            with np.load(meta['rollout']) as r:
                latents, actions, placed = r['latents'], r['actions'], r['placed']
            frame = lab['frame']
            out['count'].append(np.where(frame > 0, placed[np.maximum(frame*STRIDE-1, 0)], 0))
            command = command_change(memory, actions, len(latents))
            out['z'].append(latents[frame])
            out['z0'].append(np.repeat(latents[:1], len(frame), 0))
            out['command'].append(command[frame])
            out['seed'].append(np.full(len(frame), meta['scene_seed']))
            out['system'].append(np.full(len(frame), name))
            for k in ('label', 'phase', 'box', 'variables', 'stable', 'nearest'):
                out[k].append(lab[k])
    return {k: np.concatenate(v) for k, v in out.items()}


class MLP(nn.Module):
    def __init__(self, inp, out, hidden=1024, depth=3):
        super().__init__()
        layers, width = [], inp
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.GELU()]
            width = hidden
        self.net = nn.Sequential(*layers, nn.Linear(width, out))

    def forward(self, x):
        return self.net(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy whose latent and action normalization is used')
    p.add_argument('--labels', nargs='+', required=True, help='name=directory of variable_labels.py')
    p.add_argument('--goal-model', type=Path, required=True)
    p.add_argument('--goal-folds', type=Path, nargs='+', help='goal_model.pt of every holdout fold')
    p.add_argument('--count-model', type=Path, required=True)
    p.add_argument('--noise-mm', type=float, nargs='+', default=[3., 5., 10.])
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda'
    info = torch.load(args.init, map_location='cpu', weights_only=False)['info']
    z_mean, z_std = np.asarray(info['z_mean'], np.float32), np.asarray(info['z_std'], np.float32)
    a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
    data = load(dict(s.split('=', 1) for s in args.labels))
    z = (data['z']-z_mean)/z_std
    y = (data['label'].reshape(len(z), -1)-a_mean)/a_std

    from assignment.training.training import count_model
    from assignment.training.training.goal_model import load as load_goal, scene_goals, subgoal_features
    val = data['seed'] % 5 == 0
    full = load_goal(args.goal_model, dev)
    folds = {}
    for path in args.goal_folds or []:
        model, m_mean, m_std, (n, holdout) = load_goal(path, dev, fold=True)
        if n != len(args.goal_folds) or holdout in folds:
            raise ValueError(f'{path}: holdout {holdout} of {n} folds does not fit --goal-folds')
        folds[holdout] = (model, m_mean, m_std)
    counter = count_model.load(args.count_model, dev)
    for m, m_mean, m_std in [full, counter, *folds.values()]:
        if not (np.allclose(m_mean, z_mean) and np.allclose(m_std, z_std)):
            raise ValueError('a goal or count model was trained with another latent normalization than --init')
    with torch.no_grad():
        z0 = torch.from_numpy((data['z0']-z_mean)/z_std).to(dev)
        zt = torch.from_numpy(z).to(dev)
        goals = scene_goals(full[0], z0)
        for holdout, (model, _, _) in folds.items():
            pick = torch.from_numpy(~val & (data['seed'] % len(folds) == holdout)).to(dev)
            goals[pick] = scene_goals(model, z0[pick])
        true_k = torch.from_numpy(data['count'].astype(np.int64)).to(dev)
        counted = torch.cat([counter[0](zt[i:i+8192]).argmax(-1) for i in range(0, len(z), 8192)])
        counted = torch.where(torch.from_numpy(val).to(dev), counted, true_k)
        subgoal = subgoal_features(goals, zt, 'k', true_k).cpu().numpy()
        subgoal_count = subgoal_features(goals, zt, 'k', counted).cpu().numpy()
        subgoal_all = subgoal_features(goals, zt, 'all').cpu().numpy()
        report_count = dict(val_count_accuracy=float((counted == true_k)[torch.from_numpy(val).to(dev)].float().mean()))
    command = data['command']/np.maximum(data['command'].std(0), 1e-6)
    v = data['variables'].copy()
    metres = sorted({c for cols in METRES.values() for c in cols})
    v[:, metres] /= SCALE_M
    extra = dict(none=np.zeros((len(z), 0), np.float32), subgoal=subgoal, subgoal_count=subgoal_count,
                 subgoal_all=subgoal_all, command=command,
                 **{name: v[:, cols] for name, cols in GROUPS.items()})

    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    Z, Y = torch.from_numpy(z).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
    rng = np.random.default_rng(args.seed)
    runs = [(name, 0.) for name in ('none', 'subgoal', 'subgoal_count', 'subgoal_all', 'command', *GROUPS)]
    runs += [(name, mm) for mm in args.noise_mm for name in GROUPS]

    def groups_of(idx):
        out = dict(all=idx)
        for ph in sorted(set(data['phase'][idx])):
            out[f'phase:{ph}'] = idx[data['phase'][idx] == ph]
        for s in sorted(set(data['system'][idx])):
            out[f'system:{s}'] = idx[data['system'][idx] == s]
        grasp = idx[np.isin(data['phase'][idx], GRASP_PHASES)]
        same = data['nearest'][grasp] == data['box'][grasp]
        out['grasp:nearest_is_expert_box'], out['grasp:nearest_is_other_box'] = grasp[same], grasp[~same]
        return out

    report = dict(args={k: str(v) for k, v in vars(args).items()}, train_frames=len(tr), val_frames=len(va),
                  val_frames_by=dict((k, len(i)) for k, i in groups_of(va).items()), **report_count, results={})
    for name, mm in runs:
        x = extra[name].astype(np.float32)
        cols = [i for i, c in enumerate(GROUPS.get(name, [])) if c in metres]
        valid = (x[:, -1:] > 0).astype(np.float32) if name in GROUPS else None
        sigma = mm/1000/SCALE_M
        xv = x[va].copy()
        if mm:
            xv[:, cols] += rng.normal(0, sigma, (len(va), len(cols))).astype(np.float32)*valid[va]
        X = torch.from_numpy(x).to(dev)
        V = None if valid is None else torch.from_numpy(valid).to(dev)
        net = MLP(z.shape[1]+x.shape[1], y.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        trt = torch.from_numpy(tr).to(dev)
        for step in range(args.steps):
            idx = trt[torch.randint(len(tr), (args.batch,), device=dev)]
            xb = X[idx].clone()
            if mm:
                xb[:, cols] += torch.randn(len(idx), len(cols), device=dev)*sigma*V[idx]
            loss = ((net(torch.cat([Z[idx], xb], 1))-Y[idx])**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            pred = net(torch.cat([Z[va], torch.from_numpy(xv).to(dev)], 1))
            err = ((pred-Y[va])**2).cpu().numpy()
        pos = {t: i for i, t in enumerate(va)}
        res = {}
        for key, idx in groups_of(va).items():
            if not len(idx):
                continue
            e = err[[pos[t] for t in idx]]
            res[key] = dict(mse=float(e.mean()), **{g: float(e[:, c].mean()) for g, c in ACTION_GROUPS.items()})
        label = name if not mm else f'{name}@{mm:g}mm'
        report['results'][label] = res
        print(json.dumps(dict(probe=label, mse=res['all']['mse'], wrist_xy=res['all']['wrist_xy'])), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
