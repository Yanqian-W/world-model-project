"""Can the alignment error be estimated from the camera images, and how exactly?

The alignment error is the horizontal vector from the wrist to the grasp position of the nearest box that is not
placed (residual_expert.alignment_error), the input a student is to get in addition to latent and proprio. The
alignment upper bound (Experiment 8) tolerates an error of about 3 mm in it. Data: the grasp frames of the
student's rollouts rendered by render_grasp_frames.py; frames with a lifted box, where the error is undefined, are
left out. Estimators (--arms):

  latent     MLP on the frozen latent the student's encoder gave during the rollout (the reference)
  encoder    the world model's ViT encoder, all weights trained, an MLP on its CLS output
  cnn        a small convolutional network trained from scratch on the same (128, 256) image
  cnn-hi     the same network on the (256, 512) rendering: not an input the student has, it tells whether the
             resolution is what limits the others

All regress the two values with a smooth L1 loss. --data may name several directories, e.g. the rendered grasp
frames and frames made by generate_alignment_frames.py. The model is selected on the last --select-episodes
episodes of --select-data (default: the first --data directory), which are held back from the fit, and reported
on --val-data (other scenes): the length of the difference between estimate
and truth in mm (median, mean, share within 3 and 5 mm), for all frames and by the true length of the error; the
median on the fit frames tells an estimator that memorizes from one that cannot fit.

  python scripts/test/alignment_estimator.py --data dataset/grasp-frames-self-collected/bl-dagger-proprio-10k/train \
      --val-data dataset/grasp-frames-self-collected/bl-dagger-proprio-10k/val \
      --out outputs/diagnosis/pod/alignment-estimator/result.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.training.jepa import load_model

UNIT = .02                                                       # m per regression unit
BINS = (0, .01, .02, .03, .05, np.inf)
NAMES = dict(latent='冻结的 latent + MLP', encoder='世界模型的编码器，全部权重一起训练', cnn='卷积网络，128 × 256 的图像',
             **{'cnn-hi': '卷积网络，256 × 512 的图像'})


def episodes(root):
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    return files


def load(files, keys):
    """Per episode file: the arrays `keys` and the alignment error of its frames where that error is defined."""
    out = []
    for f in files:
        with np.load(f) as d:
            ok = d['defined']
            out.append({k: d[k][ok] for k in (*keys, 'align')})
    return out


class CNN(nn.Module):
    """Stride-2 convolutions down to 1/32 of the image (1/64 with `deep`), then all positions flattened into an MLP,
    so that where something is in the image is kept."""

    def __init__(self, image, deep):
        super().__init__()
        widths = [3, 32, 64, 128, 192, 256]+([256] if deep else [])
        layers = []
        for a, b in zip(widths[:-1], widths[1:]):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.GELU()]
        down = 2**(len(widths)-1)
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(widths[-1]*(image[0]//down)*(image[1]//down), 512), nn.GELU(), nn.Linear(512, 2))

    def forward(self, x):
        return self.head(self.body(x))


class Encoder(nn.Module):
    def __init__(self, world_model):
        super().__init__()
        self.vit = world_model.encoder
        self.head = nn.Sequential(nn.Linear(world_model.cfg.dim, 512), nn.GELU(), nn.Linear(512, 2))

    def forward(self, x):
        return self.head(self.vit(x))


def train(model, prepare, x, y, xs, ys, steps, batch, lr, seed):
    """Fit `model` on (x, y); return it with the weights of the lowest median error on the selection set."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    gen = torch.Generator('cuda').manual_seed(seed)
    best, state = np.inf, None
    for step in range(1, steps+1):
        model.train()
        i = torch.randint(len(x), (batch,), device='cuda', generator=gen)
        with torch.autocast('cuda', torch.bfloat16):
            out = model(prepare(x[i]))
        loss = nn.functional.smooth_l1_loss(out.float(), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            err = float(distance(model, prepare, xs, ys).median())
            print(json.dumps(dict(step=step, loss=round(loss.item(), 4), select_median_mm=round(err, 2))), flush=True)
            if err < best:
                best, state = err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


@torch.no_grad()
def distance(model, prepare, x, y):
    """Length (mm) of estimate minus truth for every frame."""
    model.eval()
    out = []
    for i in range(0, len(x), 256):
        with torch.autocast('cuda', torch.bfloat16):
            out.append(model(prepare(x[i:i+256])).float())
    return (torch.cat(out)-y).norm(dim=1)*UNIT*1000


def summary(err, true):
    """err, true: (N,) mm. Statistics for all frames and by the true length of the alignment error."""
    stats = lambda e: dict(frames=len(e), median=float(np.median(e)), mean=float(e.mean()), within3=float((e < 3).mean()),
                           within5=float((e < 5).mean()))
    out = dict(all=stats(err))
    for a, b in zip(BINS[:-1], BINS[1:]):
        out[f'{int(a*1000)}-{int(b*1000) if np.isfinite(b) else "inf"}'] = stats(err[(true >= a*1000) & (true < b*1000)])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True,
                   help='Frames to fit on: directories of render_grasp_frames.py or generate_alignment_frames.py')
    p.add_argument('--select-data', type=Path, default=None, help='Directory whose last episodes select the model; default: the first of --data')
    p.add_argument('--val-data', type=Path, required=True, help='Rendered frames of other scenes to report on')
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--arms', nargs='+', default=list(NAMES), choices=list(NAMES))
    p.add_argument('--select-episodes', type=int, default=30, help='Training episodes held back to select the model')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = dict(latent='latent', encoder='image', cnn='image', **{'cnn-hi': 'image_hi'})
    world = load_model(args.world_model, 'cuda')[0]
    pixels = lambda x: (x.permute(0, 3, 1, 2).float()/255-world.pixel_mean)/world.pixel_std
    results = json.loads(args.out.read_text())['arms'] if args.out.exists() else {}
    for arm in args.arms:
        key = source[arm]
        held = episodes(args.select_data or args.data[0])[-args.select_episodes:]
        fit_files = [f for root in args.data for f in episodes(root) if f not in held]
        parts = dict(fit=load(fit_files, (key,)), select=load(held, (key,)), report=load(episodes(args.val_data), (key,)))
        x, y = ({part: torch.from_numpy(np.concatenate([e[k] for e in eps])).cuda() for part, eps in parts.items()} for k in (key, 'align'))
        y = {part: v/UNIT for part, v in y.items()}
        if arm == 'latent':
            mean, std = x['fit'].mean(0), x['fit'].std(0)
            model = nn.Sequential(nn.Linear(x['fit'].shape[1], 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(),
                                  nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 2)).cuda()
            prepare, batch, lr = (lambda v: (v-mean)/std), 2048, 1e-3
        elif arm == 'encoder':
            model, prepare, batch, lr = Encoder(load_model(args.world_model, 'cuda')[0]).cuda(), pixels, 128, 1e-4
        else:
            model, prepare, batch, lr = CNN(x['fit'].shape[1:3], deep=arm == 'cnn-hi').cuda(), pixels, 128, 5e-4
        print(f'--- {arm}: fit on {len(y["fit"])} frames of {len(fit_files)} episodes, select on {len(y["select"])}, report on {len(y["report"])}', flush=True)
        model = train(model, prepare, x['fit'], y['fit'], x['select'], y['select'], args.steps, batch, lr, args.seed)
        true = (y['report'].norm(dim=1)*UNIT*1000).cpu().numpy()
        results[arm] = dict(report=summary(distance(model, prepare, x['report'], y['report']).cpu().numpy(), true),
                            fit_median=float(distance(model, prepare, x['fit'][:5000], y['fit'][:5000]).median()),
                            fit_frames=len(y['fit']), fit_episodes=len(fit_files), select_frames=len(y['select']), steps=args.steps)
        mean_guess = (y['report']-y['fit'].mean(0)).norm(dim=1).cpu().numpy()*UNIT*1000
        results['mean'] = dict(report=summary(mean_guess, true))
        args.out.write_text(json.dumps(dict(data=[str(d) for d in args.data], fit_episodes=len(fit_files), val_data=str(args.val_data), seed=args.seed, arms=results), indent=1))
        del model, x, y
        torch.cuda.empty_cache()
    bins = list(results['mean']['report'])
    frames = results['mean']['report']
    print('\n| 估计器（留出场景，误差中位数 mm） | ' + ' | '.join('全部' if b == 'all' else f'真实偏差 {b} mm' for b in bins) + ' | 3 mm 以内 | 5 mm 以内 | 拟合帧上的中位数 |')
    print('|---|' + '---|'*(len(bins)+3))
    print('| 帧数 | ' + ' | '.join(str(frames[b]['frames']) for b in bins) + ' | | | |')
    for arm in ('mean', *NAMES):
        if arm in results:
            r = results[arm]
            print(f"| {NAMES.get(arm, '只猜训练集的平均值')} | " + ' | '.join(f"{r['report'][b]['median']:.1f}" for b in bins)
                  + f" | {r['report']['all']['within3']:.0%} | {r['report']['all']['within5']:.0%} | "
                  + (f"{r['fit_median']:.1f}" if 'fit_median' in r else '—') + ' |')


if __name__ == '__main__':
    main()
