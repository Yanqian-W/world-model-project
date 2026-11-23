"""Probe: how well can the teacher's action on the student's states be predicted from frame latents, and does
adding earlier frames help?

Data: episodes labelled by label_teacher.py (every frame under student control carries the teacher's next action
block). A small MLP regresses that block (125 values, in the policy's normalized action units) from the latents
of the current frame and the K frames before it (z-scored with the policy's statistics, concatenated; before the
start of an episode the first frame is repeated, as the agents do). K = 0 is the current frame alone, the
student's present input and the reference of the probe.

The same frames are used for every K: frames whose max(K) previous frames were all under student control (or lie
before the start of the episode), so that no history contains frames the scripted controller produced. Models are
selected on --select-episodes training episodes held back from the fit and reported on --val-data, which holds
other scenes. The error is the mean squared difference per action dim; 'mean label' predicts the training mean
(the spread of the labels). A regression predicts the mean of what the teacher does in states that look alike,
so the error that remains is what the inputs do not determine.

  python scripts/test/teacher_label_probe.py --data dataset/dagger-self-collected/round1-teacher-only/train \
      --val-data dataset/dagger-self-collected/round1-teacher-only/val --policy outputs/train/ft-script/policy.pt \
      --out outputs/diagnosis/pod/teacher-label-probe/history.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import STRIDE
from assignment.training.data.collect_dagger import STUDENT
from assignment.training.data.label_teacher import TEACHER

GROUPS = dict(all=slice(0, 25), wrist=slice(0, 3), fingers=slice(3, 25))


def load(root, history, info):
    """Per episode: (inputs (N, history+1, dim), labels (N, 125)) for the usable teacher-labelled frames."""
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    z_mean, z_std = (np.asarray(info[k], np.float32) for k in ('z_mean', 'z_std'))
    a_mean, a_std = (np.asarray(info[k], np.float32) for k in ('action_mean', 'action_std'))
    out = []
    for f in files:
        with np.load(f) as d:
            sel = d['sample_kind'] == TEACHER
            frame, label = d['sample_frame'][sel], d['sample_labels'][sel][:, 0]
            z = (d['latents'].astype(np.float32)-z_mean)/z_std
            student = d['source'][::STRIDE] == STUDENT              # who controls the block that follows each frame
        back = frame[:, None]-np.arange(history, -1, -1)            # oldest ... current
        ok = (student[np.maximum(back, 0)] | (back < 0)).all(1)
        out.append((z[np.maximum(back[ok], 0)], (label[ok]-a_mean)/a_std))
    return out


def fit(x, y, xs, ys, seed, steps, width):
    """Train on (x, y); return the model state with the lowest error on the selection set (xs, ys).
    width 0 is a linear probe (one linear layer), otherwise an MLP with three hidden layers of that width."""
    torch.manual_seed(seed)
    layers = [nn.Linear(x.shape[1], y.shape[1])] if width == 0 else [
        nn.Linear(x.shape[1], width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
        nn.Linear(width, width), nn.GELU(), nn.Linear(width, y.shape[1])]
    model = nn.Sequential(*layers).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator('cuda').manual_seed(seed)
    best, state = np.inf, None
    for step in range(1, steps+1):
        i = torch.randint(len(x), (2048,), device='cuda', generator=gen)
        loss = (model(x[i])-y[i]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            with torch.no_grad():
                err = float((model(xs)-ys).square().mean())
            if err < best:
                best, state = err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Teacher-labelled episodes to fit on')
    p.add_argument('--val-data', type=Path, required=True, help='Teacher-labelled episodes of other scenes to report on')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent and action statistics are used')
    p.add_argument('--history', type=int, nargs='+', default=[0, 1, 2, 4, 8], help='Numbers of earlier frames to try')
    p.add_argument('--select-episodes', type=int, default=30, help='Training episodes held back to select the model')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe; 0 for a linear probe')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    longest = max(args.history)
    train, test = load(args.data, longest, info), load(args.val_data, longest, info)
    fit_part, select = train[:-args.select_episodes], train[-args.select_episodes:]
    cat = lambda part: tuple(torch.from_numpy(np.concatenate([e[i] for e in part])).cuda() for i in (0, 1))
    (x, y), (xs, ys), (xt, yt) = cat(fit_part), cat(select), cat(test)
    groups = lambda err: {g: float(err.reshape(len(err), STRIDE, 25)[..., dims].mean()) for g, dims in GROUPS.items()}
    rows = [dict(history='mean label', frames=len(yt), **groups((yt-y.mean(0)).square()))]
    for k in args.history:
        pick = lambda v: v[:, longest-k:].flatten(1)                 # the current frame and the k frames before it
        errs = []
        for seed in range(args.seeds):
            model = fit(pick(x), y, pick(xs), ys, seed, args.steps, args.width)
            with torch.no_grad():
                errs.append(groups((model(pick(xt))-yt).square()))
        rows.append(dict(history=k, frames=len(yt), **{g: float(np.mean([e[g] for e in errs])) for g in GROUPS},
                         spread=float(np.max([e['all'] for e in errs])-np.min([e['all'] for e in errs]))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(data=str(args.data), val_data=str(args.val_data), fit_frames=len(y),
                                        select_frames=len(ys), seeds=args.seeds, steps=args.steps, rows=rows), indent=1))
    print(f'fit on {len(y)} frames, selected on {len(ys)}, reported on {len(yt)} frames of other scenes; {args.seeds} seeds\n')
    print('| 输入 | 全部动作维 | 腕部 | 手指 | 各 seed 之间的极差（全部动作维） |')
    print('|---|---|---|---|---|')
    for r in rows:
        name = '训练集的平均标签' if r['history'] == 'mean label' else '只有当前帧' if r['history'] == 0 else f"当前帧 + 前 {r['history']} 帧"
        print(f"| {name} | {r['all']:.3f} | {r['wrist']:.3f} | {r['fingers']:.3f} | {r.get('spread', float('nan')):.3f} |")


if __name__ == '__main__':
    main()
