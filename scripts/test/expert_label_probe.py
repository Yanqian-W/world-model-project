"""Probe: can the residual expert's labels on the student's grasp frames be predicted from what a student sees?

Data: the student's rollouts labelled by label_expert.py. Only the frames with an expert label are used (the hand
is coming down on a box, or presses one that is not yet lifted for good). The label is the expert's next action
block (STRIDE x 25 values, in the policy's normalized action units). The MLP of teacher_label_probe.py regresses it
from

  latent + proprio                    the student's present input
  latent + proprio + relative pose    plus relative_pose.relative_pose (24 values, read from the simulator)
  latent + proprio + alignment error  plus the two values the residual itself sees of the alignment: the horizontal
                                      vector from the wrist to the grasp position of the nearest box that is not
                                      placed (residual_expert.alignment_error; zero while a box is lifted)
  expert's input                      the residual's observation (residual_expert.expert_observation): the
                                      teacher's privileged features and action, contact forces, alignment error;
                                      what this probe reaches when no input is missing

and two references need no fit: 'mean label' predicts the mean of the fit frames, 'teacher label' predicts the
teacher's label of the same frame, i.e. the error of a student that learns the teacher perfectly and nothing of
the residual. Proprioception and relative pose are z-scored with the statistics of the fit frames; the expert's
input is stored normalized. Models are selected on --select-episodes training episodes held back from the fit and
reported on --val-data, which holds other scenes. The error is the mean squared difference per action dim, for all
dims, the two horizontal wrist values, the wrist height and the fingers; the same on the fit frames (a probe that
does not fit its own training frames is too weak or has too few of them, one that does but fails on other scenes
does not generalize). The error of the horizontal wrist values is also given by the size of the alignment error at
the frame, in the bins of evaluate_expert.py; frames with a lifted box, where that error is undefined, are apart.

  python scripts/test/expert_label_probe.py --data dataset/dagger-self-collected/round2-expert/train \
      --val-data dataset/dagger-self-collected/round2-expert/val \
      --policy outputs/train/bl-dagger-proprio-10k/policy.pt --out outputs/diagnosis/pod/expert-label-probe/stage1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.residual_expert import RADIUS
from teacher_label_probe import fit

GROUPS = dict(all=slice(0, 25), wrist_xy=slice(0, 2), wrist_z=slice(2, 3), fingers=slice(3, 25))
ARMS = {'latent + proprio': ('z', 'proprio'), 'latent + proprio + relative pose': ('z', 'proprio', 'rel'),
        'latent + proprio + alignment error': ('z', 'proprio', 'align'), 'expert input': ('expert',)}
BINS = (0, .01, .02, .03, .05, np.inf)                            # m, alignment error at the frame
NAMES = {'mean label': '训练集的平均标签', 'teacher label': 'teacher 在同一帧的标签', 'latent + proprio': 'latent + proprio',
         'latent + proprio + relative pose': 'latent + proprio + 相对位姿',
         'latent + proprio + alignment error': 'latent + proprio + 对位偏差', 'expert input': '专家的全部输入'}


def load(root):
    """Per episode: the inputs and labels of its frames with an expert label (possibly none)."""
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    out = []
    for f in files:
        with np.load(f) as d:
            frames = d['expert_frame']
            out.append(dict(z=d['latents'][frames], proprio=d['proprio'][frames], rel=d['relative_pose'][frames],
                            expert=d['expert_obs'], align=d['expert_obs'][:, -2:], label=d['sample_labels'][frames, 0], teacher_label=d['expert_teacher']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Episodes labelled by label_expert.py to fit on')
    p.add_argument('--val-data', type=Path, required=True, help='Labelled episodes of other scenes to report on')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent and action statistics are used')
    p.add_argument('--select-episodes', type=int, default=30, help='Training episodes held back to select the model')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe; 0 for a linear probe')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    train, test = load(args.data), load(args.val_data)
    parts = dict(fit=train[:-args.select_episodes], select=train[-args.select_episodes:], report=test)
    raw = {part: {k: np.concatenate([e[k] for e in episodes]).astype(np.float32) for k in episodes[0]}
           for part, episodes in parts.items()}
    action = (info['action_mean'], info['action_std'])
    zero_one = (np.float32(0), np.float32(1))
    stats = dict(z=(info['z_mean'], info['z_std']), label=action, teacher_label=action, expert=zero_one, align=zero_one,
                 **{k: (raw['fit'][k].mean(0), np.maximum(raw['fit'][k].std(0), 1e-3)) for k in ('proprio', 'rel')})
    data = {part: {k: torch.from_numpy((v-np.asarray(stats[k][0], np.float32))/np.asarray(stats[k][1], np.float32)).cuda()
                   for k, v in values.items()} for part, values in raw.items()}
    y, ys, yt = (data[part]['label'] for part in ('fit', 'select', 'report'))
    offset = np.linalg.norm(raw['report']['align'], axis=1)*RADIUS
    lifted = offset == 0                                          # alignment_error is None: a box is lifted
    bins = {'lifted': lifted, **{f'{int(a*1000)}-{int(b*1000) if np.isfinite(b) else "inf"} mm': ~lifted & (offset >= a) & (offset < b)
                                 for a, b in zip(BINS[:-1], BINS[1:])}}
    masks = {k: torch.from_numpy(v).cuda() for k, v in bins.items()}

    def errors(err, binned=True):
        per_dim = err.reshape(len(err), STRIDE, 25)
        out = {g: float(per_dim[..., dims].mean()) for g, dims in GROUPS.items()}
        if binned:
            out['wrist_xy_bins'] = {k: float(per_dim[m][..., GROUPS['wrist_xy']].mean()) for k, m in masks.items()}
        return out

    mean = lambda errs: {k: {b: float(np.mean([e[k][b] for e in errs])) for b in errs[0][k]} if isinstance(errs[0][k], dict)
                         else float(np.mean([e[k] for e in errs])) for k in errs[0]}
    rows = [dict(inputs='mean label', dim=0, **errors((yt-y.mean(0)).square()), fit=errors((y-y.mean(0)).square(), False)),
            dict(inputs='teacher label', dim=0, **errors((yt-data['report']['teacher_label']).square()),
                 fit=errors((y-data['fit']['teacher_label']).square(), False))]
    for name, keys in ARMS.items():
        x, xs, xt = (torch.cat([data[part][k] for k in keys], 1) for part in ('fit', 'select', 'report'))
        errs, fits = [], []
        for seed in range(args.seeds):
            model = fit(x, y, xs, ys, seed, args.steps, args.width)
            with torch.no_grad():
                errs.append(errors((model(xt)-yt).square()))
                fits.append(errors((model(x)-y).square(), False))
        rows.append(dict(inputs=name, dim=x.shape[1], **mean(errs), fit=mean(fits),
                         spread={g: float(np.max([e[g] for e in errs])-np.min([e[g] for e in errs])) for g in GROUPS}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(data=str(args.data), val_data=str(args.val_data), fit_frames=len(y),
                                        select_frames=len(ys), report_frames=len(yt), seeds=args.seeds, steps=args.steps,
                                        width=args.width,
                                        bin_frames={k: int(v.sum()) for k, v in bins.items()}, rows=rows), indent=1))
    print(f'fit on {len(y)} frames, selected on {len(ys)}, reported on {len(yt)} frames of other scenes; {args.seeds} seeds\n')
    for title, pick in (('留出场景', lambda r: r), ('拟合用的帧', lambda r: r['fit'])):
        print(f'| 输入（{title}） | 输入维数 | 全部动作维 | 腕部水平 | 腕部高度 | 手指 |')
        print('|---|---|---|---|---|---|')
        for r in rows:
            print(f"| {NAMES[r['inputs']]} | {r['dim'] or '—'} | " + ' | '.join(f'{pick(r)[g]:.3f}' for g in GROUPS) + ' |')
        print()
    print('| 腕部水平的误差，按该帧的对位偏差（留出场景） | ' + ' | '.join(f'{k}（{int(v.sum())} 帧）' for k, v in bins.items()) + ' |')
    print('|---|' + '---|'*len(bins))
    for r in rows:
        print(f"| {NAMES[r['inputs']]} | " + ' | '.join(f"{r['wrist_xy_bins'][k]:.3f}" for k in bins) + ' |')
    print('\n各 seed 之间的极差（全部动作维 / 腕部水平 / 腕部高度 / 手指）：'
          + '；'.join(f"{NAMES[r['inputs']]} " + ' / '.join(f"{r['spread'][g]:.3f}" for g in GROUPS) for r in rows[2:]))


if __name__ == '__main__':
    main()
