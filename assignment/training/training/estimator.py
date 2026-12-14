"""Estimators of the candidate variables from the camera images (Experiment 3.6, step 2).

One network gives the alignment offset (align x, y), the held box's offset from the tower top (place x, y, z) and
the two valid bits of state_variables (logits), from one of three sources:

  cnn128  the two 128 px views the policy sees
  vit128  the same views through a copy of the world model's image encoder (--world-model), all weights trained,
          with an MLP on its output (the world model, the policy and the subgoal generator keep the frozen one)
  cnn384  the same views rendered at 384 px (evaluate.py --resolution; rendered beside the 128 px ones)
  crop    a hand locator (a CNN on the 128 px views, regressing state_variables.hand_pixels) places a 128 x 128 crop
          around the hand in each 384 px view; a CNN reads the two crops and their centres. It is trained with the
          true hand position plus jitter drawn from the locator's errors on the selection scenes, and evaluated
          with the locator's prediction. A hand out of the view (or near its edge) gets the crop at the edge.

Frames come from scripts/test/render_student_frames.py (the student's own states): --train directories (the
rollouts' training scenes, seed % 5 != 0; the scenes with seed % 25 == 1 are held out to select the weights and,
for crop, to measure the locator's errors) and --val directories (seed % 5 == 0), which are only reported on; the
noise model (noise_model) is fitted on --full, validation episodes rendered at every frame. The
384 px sources keep at most --max-frames training frames in memory, the same number from every episode; the
validation episodes are read one at a time.

--init continues from an estimator.pt of the same source. --new-train adds frames of other rollouts (rendered the
same way, from rollouts in --rollouts) and every batch draws --new-fraction of its frames from them, the rest from
--train; the selection frames (seed % 25 == 1) of both are used to pick the weights.

Report (report.json) on the validation frames: the error (mm; align and place_xy the length of the 2-D error,
place_z the absolute error) on the frames where the variable is valid, median and 90th percentile, by the true
offset's length (BINS_MM) and at the frames up to 3 before every grasp attempt, placement and drop of the rollout
(its json events); the accuracy of the valid bits; and the time of one decision (batch 1, from the uint8 views to
the 7 values, the 384 px rendering not included: it is the environment's). val_predictions.npz keeps every
validation frame's estimate and truth, for the noise model. Before training, the 128 px views of the first
validation episodes are encoded with the world model (one frame at a time) and compared with the latents the policy computed: a mean
relative difference above 1% means the rendering does not match the rollouts, and the run stops.

  python -m assignment.training.training.estimator --source cnn128 --out outputs/train/estimator-cnn128 \\
      --train dataset/student-frames-self-collected/t1-stuck-train dataset/student-frames-self-collected/b-stuck-train \\
      --val dataset/student-frames-self-collected/t1-stuck-val dataset/student-frames-self-collected/b-stuck-val \\
      --rollouts dataset/self-rollouts-self-collected/t1-stuck dataset/self-rollouts-self-collected/b-stuck
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from assignment.training.data.state_variables import DIM

SCALE_M = .05                     # regression targets in units of 50 mm
REG, VALID = [0, 1, 3, 4, 5], [2, 6]
BINS_MM = [0, 10, 20, 30, 50, np.inf]
CROP = 128                        # crop side at 384 px
SELECT_MOD, SELECT = 25, 1        # training scenes held out for selection: seed % 25 == 1
EVENTS = ('grasp_attempt', 'placement', 'drop')
BEFORE = 3                        # frames before an event


class CNN(nn.Module):
    """Stride-2 convolutions down to 1/32 of the image (1/64 with deep), all positions flattened into an MLP (where
    something is in the image matters), optionally with `extra` more inputs to the MLP."""

    def __init__(self, image, out, deep=False, extra=0):
        super().__init__()
        widths = [3, 32, 64, 128, 192, 256]+([256] if deep else [])
        layers = []
        for a, b in zip(widths[:-1], widths[1:]):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.GELU(),
                       nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.GELU()]
        down = 2**(len(widths)-1)
        self.body = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Sequential(nn.Linear(widths[-1]*(image[0]//down)*(image[1]//down)+extra, 512), nn.GELU(),
                                  nn.Linear(512, out))

    def forward(self, x, extra=None):
        h = self.body(x.permute(0, 3, 1, 2).float()/255-.5)
        return self.head(h if extra is None else torch.cat([h, extra], 1))


def crops(images, centres):
    """images (B, H, 2H, 3) uint8 (two views side by side), centres (B, 2, 2) (column, row) in [0, 1] of each view:
    (B, CROP, 2 CROP, 3) crops and the (B, 4) clamped centres they were cut at."""
    h = images.shape[1]
    c = (centres*h).round().long().clamp(CROP//2, h-CROP//2)
    out = torch.stack([torch.cat([images[b, c[b, v, 1]-CROP//2:c[b, v, 1]+CROP//2,
                                         v*h+c[b, v, 0]-CROP//2:v*h+c[b, v, 0]+CROP//2] for v in range(2)], 1)
                       for b in range(len(images))])
    return out, (c.float()/h).flatten(1)


class Estimator(nn.Module):
    """The trained estimator; forward(image128, image_hi) -> (B, 7) raw outputs (metres / SCALE_M and logits);
    variables() turns them into state_variables' layout (valid bits 0/1, invalid offsets 0)."""

    def __init__(self, source, world_model=None):
        super().__init__()
        self.source = source
        if source == 'cnn128':
            self.net = CNN((128, 256), DIM)
        elif source == 'vit128':
            from assignment.training.training.jepa import load_model
            wm = load_model(world_model, 'cpu')[0]
            self.vit = wm.encoder
            self.register_buffer('pixel_mean', wm.pixel_mean.clone())
            self.register_buffer('pixel_std', wm.pixel_std.clone())
            self.net = nn.Sequential(nn.Linear(wm.cfg.dim, 512), nn.GELU(), nn.Linear(512, DIM))
        elif source == 'cnn384':
            self.net = CNN((384, 768), DIM, deep=True)
        elif source == 'crop':
            self.locator = CNN((128, 256), 4)
            self.net = CNN((CROP, 2*CROP), DIM, extra=4)
        else:
            raise ValueError(source)

    def locate(self, image128):
        return self.locator(image128).float().view(-1, 2, 2)

    def forward(self, image128, image_hi, centres=None):
        if self.source == 'cnn128':
            return self.net(image128)
        if self.source == 'vit128':
            x = (image128.permute(0, 3, 1, 2).float()/255-self.pixel_mean)/self.pixel_std
            return self.net(self.vit(x))
        if self.source == 'cnn384':
            return self.net(image_hi)
        if centres is None:
            centres = self.locate(image128)
        x, c = crops(image_hi, centres)
        return self.net(x, c)

    @staticmethod
    def variables(out):
        out = out.float()
        v = torch.zeros_like(out)
        valid = out[:, VALID] > 0
        v[:, VALID] = valid.float()
        v[:, REG] = out[:, REG]*SCALE_M
        v[:, [0, 1]] *= valid[:, :1]
        v[:, [3, 4, 5]] *= valid[:, 1:]
        return v


def load(path, device='cuda'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = Estimator(ckpt['source'], ckpt['world_model'])
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def episode_files(dirs):
    files = [f for d in dirs for f in sorted(Path(d).glob('episodes/*.npz'))]
    if not files:
        raise FileNotFoundError(f'no episodes in {dirs}')
    return files


def read(f, keys, pick=None):
    with np.load(f) as d:
        out = {k: d[k] for k in keys}
    return out if pick is None else {k: v[pick] for k, v in out.items()}


def load_frames(files, hi, max_frames, seed):
    """Training frames of `files` in memory (CPU): image (uint8), image_hi with hi, variables, hand_px, seed."""
    keys = ['image', 'variables', 'hand_px']+(['image_hi'] if hi else [])
    per = None if not hi else -(-max_frames//len(files))

    def pick_of(f):
        with np.load(f) as d:
            n = len(d['frame'])
        rng = np.random.default_rng([seed, int(f.stem)])
        return np.arange(n) if per is None or n <= per else np.sort(rng.choice(n, per, replace=False))

    with ThreadPoolExecutor(8) as pool:
        picks = list(pool.map(pick_of, files))
    starts = np.concatenate([[0], np.cumsum([len(p) for p in picks])])
    first = read(files[0], keys, picks[0][:1])
    # Filled in place (images pinned) so the frames are held once: concatenating and then pinning holds them three times.
    out = {k: torch.empty((starts[-1],)+v.shape[1:], dtype=torch.from_numpy(v).dtype, pin_memory=k.startswith('image'))
           for k, v in first.items()}
    out['seed'] = torch.from_numpy(np.concatenate([np.full(len(p), int(f.stem)) for f, p in zip(files, picks)]))

    def fill(i):
        for k, v in read(files[i], keys, picks[i]).items():
            out[k][starts[i]:starts[i+1]] = torch.from_numpy(v)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fill, range(len(files))))
    return out


@torch.no_grad()
def check_rendering(files, world_model, device, episodes=2):
    """Mean relative latent difference of the rendered 128 px views from the rollouts' latents; one frame at a
    time, as the agent encodes (batches change the bf16 result by about 0.7%)."""
    from assignment.training.training.jepa import autocast, amp_dtype, load_model
    encoder, _ = load_model(world_model, device)
    diffs = []
    for f in files[:episodes]:
        d = read(f, ['image', 'latent'])
        x = torch.from_numpy(d['image']).to(device)[:, None]
        with autocast(amp_dtype()):
            z = torch.cat([encoder.encode(x[i:i+1])[:, 0].float() for i in range(len(x))])
        ref = torch.from_numpy(d['latent']).to(device).float()
        diffs.append(((z-ref).norm(dim=1)/ref.norm(dim=1)).cpu().numpy())
    diff = float(np.concatenate(diffs).mean())
    if diff > .01:
        raise RuntimeError(f'the rendered 128 px views give latents {diff:.1%} away from the rollouts on average')
    return diff


def targets(v):
    """(B, 7) network targets from state_variables rows: offsets / SCALE_M, valid bits 0/1."""
    t = v.clone()
    t[:, REG] /= SCALE_M
    return t


def loss_of(out, v):
    t = targets(v)
    out = out.float()
    reg = nn.functional.smooth_l1_loss(out[:, REG], t[:, REG], reduction='none')
    mask = torch.stack([v[:, 2], v[:, 2], v[:, 6], v[:, 6], v[:, 6]], 1)
    reg = (reg*mask).sum()/mask.sum().clamp(min=1)
    return reg+nn.functional.binary_cross_entropy_with_logits(out[:, VALID], t[:, VALID])


def batches(data, idx, size, device, keys):
    for i in range(0, len(idx), size):
        j = torch.from_numpy(idx[i:i+size])
        yield {k: data[k][j].to(device, non_blocking=True) for k in keys}


def fit(model, params, data, keys, train_idx, select_idx, forward, steps, batch, lr, seed, device, every=1000,
        train_p=None):
    """AdamW with one-cycle on the `keys` of data (frames drawn with probabilities train_p, None: uniform); keeps
    the weights with the lowest loss on select_idx and returns that loss."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    rng = np.random.default_rng(seed)
    best, state = np.inf, None
    for step in range(1, steps+1):
        model.train()
        j = torch.from_numpy(rng.choice(train_idx, batch, p=train_p))
        b = {k: data[k][j].to(device, non_blocking=True) for k in keys}
        with torch.autocast('cuda', torch.bfloat16):
            loss = forward(b, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                sel = [(float(forward(b, False)), len(b[keys[0]])) for b in batches(data, select_idx, 256, device, keys)]
            sel = sum(a*n for a, n in sel)/sum(n for _, n in sel)
            print(json.dumps(dict(step=step, loss=round(loss.item(), 4), select_loss=round(sel, 4))), flush=True)
            if sel < best:
                best, state = sel, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def stats(e):
    return dict(frames=int(len(e)), median=float(np.median(e)) if len(e) else None,
                p90=float(np.percentile(e, 90)) if len(e) else None)


def errors(pred, truth):
    """Per frame errors (mm) of the three variables, NaN where the truth is not valid."""
    out = {}
    for name, cols, bit in (('align', [0, 1], 2), ('place_xy', [3, 4], 6), ('place_z', [5], 6)):
        e = np.linalg.norm(pred[:, cols]-truth[:, cols], axis=1)*1000
        size = np.linalg.norm(truth[:, cols], axis=1)*1000
        out[name] = (np.where(truth[:, bit] > 0, e, np.nan), size)
    return out


def summarize(pred, truth, subsets):
    out = {}
    for sub, mask in subsets.items():
        res = dict(valid_accuracy={n: float((pred[mask, c] == truth[mask, c]).mean()) if mask.any() else None
                                   for n, c in (('align', 2), ('place', 6))})
        for name, (e, size) in errors(pred[mask], truth[mask]).items():
            ok = ~np.isnan(e)
            res[name] = dict(all=stats(e[ok]))
            for a, b in zip(BINS_MM[:-1], BINS_MM[1:]):
                res[name][f'{a}-{b}'] = stats(e[ok & (size >= a) & (size < b)])
        out[sub] = res
    return out


def event_frames(rollouts, seed, frames):
    """{event: mask of `frames` within BEFORE frames before an event of that kind in the rollout's json}."""
    path = next(p for p in (Path(r)/'episodes'/f'{seed}.json' for r in rollouts) if p.exists())
    events = json.loads(path.read_text())['events']
    out = {}
    for name in EVENTS:
        steps = np.asarray([e['step'] for e in events if e['event'] == name])
        at = frames[:, None]*5
        out[name] = ((at <= steps[None]) & (at >= steps[None]-5*BEFORE)).any(1) if len(steps) else np.zeros(len(frames), bool)
    return out


@torch.no_grad()
def predict_files(model, files, hi, rollouts, device):
    """Estimates and truths of every frame of `files`, read one episode at a time, with the event masks."""
    keep = dict(pred=[], truth=[], seed=[], frame=[], dense=[], **{e: [] for e in EVENTS})
    keys = ['image', 'variables', 'frame', 'dense']+(['image_hi'] if hi else [])
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(read, files[0], keys)
        for i, f in enumerate(files):
            d = nxt.result()
            if i+1 < len(files):
                nxt = pool.submit(read, files[i+1], keys)   # one episode read ahead, not all of them
            out = []
            with torch.autocast('cuda', torch.bfloat16):
                for i in range(0, len(d['frame']), 64):
                    x = torch.from_numpy(d['image'][i:i+64]).to(device)
                    y = torch.from_numpy(d['image_hi'][i:i+64]).to(device) if hi else None
                    out.append(Estimator.variables(model(x, y)).cpu().numpy())
            keep['pred'].append(np.concatenate(out))
            keep['truth'].append(d['variables'])
            keep['seed'].append(np.full(len(d['frame']), int(f.stem)))
            keep['frame'].append(d['frame'])
            keep['dense'].append(d['dense'])
            for e, m in event_frames(rollouts, int(f.stem), d['frame']).items():
                keep[e].append(m)
    return {k: np.concatenate(v) for k, v in keep.items()}


def noise_model(full, min_frames=10, outlier=4.):
    """Fit of the estimation error on episodes estimated at every frame (every decision), per variable, in metres,
    with robust statistics (the errors have heavy tails: a wrong valid bit or a switch of the nearest box gives an
    error as large as the offset itself):
      error = episode offset + scale(true offset's length) * u, u an AR(1) series of unit scale over consecutive
      valid frames, plus outliers.
    offset_scale: 1.4826 x the median absolute deviation of the per-episode median errors (episodes with at least
    min_frames valid frames), per coordinate. scale_by_mm: per BINS_MM bin of the true length, 1.4826 x the median
    absolute value of u (coordinates pooled), and the outlier rate (frames with a coordinate of u beyond `outlier`
    scales). lag1_correlation: of u between consecutive valid frames that are both not outliers (coordinates
    pooled). valid_rate: the valid bit estimated 1 when it is, and when it is not."""
    pred, truth, seed, frame = full['pred'], full['truth'], full['seed'], full['frame']
    out = {}
    for name, cols, bit in (('align', [0, 1], 2), ('place_xy', [3, 4], 6), ('place_z', [5], 6)):
        ok = truth[:, bit] > 0
        r = pred[:, cols]-truth[:, cols]
        size = np.linalg.norm(truth[:, cols], axis=1)*1000
        offsets, u = [], np.full(r.shape, np.nan)
        for s in np.unique(seed[ok]):
            m = ok & (seed == s)
            b = np.median(r[m], 0)
            if m.sum() >= min_frames:
                offsets.append(b)
            u[m] = r[m]-b
        mad = lambda x: float(1.4826*np.median(np.abs(x)))
        res = dict(episodes=len(offsets), frames=int(ok.sum()),
                   offset_scale=[mad(o-np.median(o)) for o in np.asarray(offsets).T] if offsets else None,
                   scale_by_mm={})
        inlier = np.zeros(len(r), bool)
        for a, b in zip(BINS_MM[:-1], BINS_MM[1:]):
            m = ok & (size >= a) & (size < b)
            if not m.any():
                res['scale_by_mm'][f'{a}-{b}'] = dict(frames=0, scale=None, outlier_rate=None)
                continue
            sc = mad(u[m])
            good = (np.abs(u[m]) <= outlier*sc).all(1)
            inlier[np.flatnonzero(m)[good]] = True
            res['scale_by_mm'][f'{a}-{b}'] = dict(frames=int(m.sum()), scale=sc, outlier_rate=float(1-good.mean()))
        nxt = inlier[:-1] & inlier[1:] & (seed[:-1] == seed[1:]) & (frame[1:] == frame[:-1]+1)
        a, b = u[:-1][nxt].ravel(), u[1:][nxt].ravel()
        res['lag1_correlation'] = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None
        res['valid_rate'] = dict(when_valid=float((pred[ok, bit] > 0).mean()) if ok.any() else None,
                                 when_invalid=float((pred[~ok, bit] > 0).mean()) if (~ok).any() else None)
        out[name] = res
    return out


@torch.no_grad()
def decision_time(model, device, hi, repeats=200):
    """Median seconds of one decision: uint8 views to GPU, network(s), the 7 values back to the CPU."""
    a = np.random.default_rng(0).integers(0, 255, (128, 256, 3), np.uint8)
    b = np.random.default_rng(1).integers(0, 255, (hi, 2*hi, 3), np.uint8)
    times = []
    for i in range(repeats+20):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = torch.from_numpy(a).to(device)[None]
        y = torch.from_numpy(b).to(device)[None] if model.source in ('cnn384', 'crop') else None
        with torch.autocast('cuda', torch.bfloat16):
            Estimator.variables(model(x, y)).cpu().numpy()
        torch.cuda.synchronize()
        if i >= 20:
            times.append(time.perf_counter()-t0)
    return float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', choices=('cnn128', 'vit128', 'cnn384', 'crop'), required=True)
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--new-train', type=Path, nargs='+', help='Frames of new rollouts, drawn --new-fraction of every batch')
    p.add_argument('--new-fraction', type=float, default=.5)
    p.add_argument('--init', type=Path, help='estimator.pt of the same source to continue from')
    p.add_argument('--val', type=Path, nargs='+', required=True)
    p.add_argument('--rollouts', type=Path, nargs='+', required=True, help='collect_rollouts.py outputs (events)')
    p.add_argument('--full', type=Path, nargs='+', help='Validation episodes rendered at every frame (noise model)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--world-model', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    p.add_argument('--max-frames', type=int, default=30000, help='Training frames in memory for the 384 px sources')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--locator-steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, help='Default 1e-4 for vit128, 1e-3 for the CNNs')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    device = 'cuda'
    if args.lr is None:
        args.lr = 1e-4 if args.source == 'vit128' else 1e-3
    args.out.mkdir(parents=True, exist_ok=True)
    val_files = episode_files(args.val)
    report = dict(args={k: str(v) for k, v in vars(args).items()},
                  rendering_latent_difference=check_rendering(val_files, args.world_model, device))
    print(json.dumps(dict(rendering_latent_difference=report['rendering_latent_difference'])), flush=True)
    hi = args.source in ('cnn384', 'crop')
    old_files = episode_files(args.train)
    new_files = episode_files(args.new_train) if args.new_train else []
    data = load_frames(old_files+new_files, hi, args.max_frames, args.seed)
    seeds = data['seed'].numpy()
    new = np.isin(seeds, [int(f.stem) for f in new_files])
    if new_files and np.isin([int(f.stem) for f in old_files], [int(f.stem) for f in new_files]).any():
        raise ValueError('--train and --new-train share scene seeds')
    select = seeds % SELECT_MOD == SELECT
    train_idx, select_idx = np.flatnonzero(~select), np.flatnonzero(select)
    train_p = None
    if new_files:
        is_new = new[train_idx]
        train_p = np.where(is_new, args.new_fraction/is_new.sum(), (1-args.new_fraction)/(~is_new).sum())
    report.update(train_frames=len(train_idx), select_frames=len(select_idx), new_train_frames=int(new[train_idx].sum()))
    print(json.dumps(dict(train_frames=len(train_idx), select_frames=len(select_idx),
                          new_train_frames=int(new[train_idx].sum()))), flush=True)
    model = Estimator(args.source, args.world_model).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location='cpu', weights_only=False)
        if ckpt['source'] != args.source:
            raise ValueError(f'{args.init} is a {ckpt["source"]} estimator, not {args.source}')
        model.load_state_dict(ckpt['model'])
    v = lambda b: b['variables'].float()

    if args.source == 'crop':
        locate = lambda b, train: nn.functional.smooth_l1_loss(model.locate(b['image'])*10, b['hand_px'].float()*10)
        fit(model, model.locator.parameters(), data, ['image', 'hand_px'], train_idx, select_idx, locate,
            args.locator_steps, args.batch, args.lr, args.seed, device)
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            residual = torch.cat([model.locate(b['image'])-b['hand_px'].float()
                                  for b in batches(data, select_idx, 256, device, ['image', 'hand_px'])])
        px = residual.abs()*384
        report['locator_error_px384'] = dict(median=float(px.median()), p90=float(px.flatten().quantile(.9)))
        print(json.dumps(dict(locator_error_px384=report['locator_error_px384'])), flush=True)
        gen = torch.Generator(device).manual_seed(args.seed)

        def estimate(b, train):
            if train:
                j = torch.randint(len(residual), (len(b['hand_px']),), device=device, generator=gen)
                centres = b['hand_px'].float()+residual[j]
            else:
                centres = model.locate(b['image'])
            return loss_of(model(None, b['image_hi'], centres), v(b))
        params, keys = model.net.parameters(), ['image', 'image_hi', 'hand_px', 'variables']
    else:
        def estimate(b, train):
            return loss_of(model(b['image'], b.get('image_hi')), v(b))
        params, keys = model.parameters(), ['image', 'image_hi', 'variables'] if hi else ['image', 'variables']
    report['select_loss'] = fit(model, params, data, keys, train_idx, select_idx, estimate, args.steps, args.batch, args.lr,
                                args.seed, device, train_p=train_p)
    del data
    model.eval()
    torch.save(dict(source=args.source, world_model=str(args.world_model), model=model.state_dict()),
               args.out/'estimator.pt')

    keep = predict_files(model, val_files, hi, args.rollouts, device)
    np.savez_compressed(args.out/'val_predictions.npz', **keep)
    subsets = dict(all=np.ones(len(keep['seed']), bool), dense=keep['dense'], **{f'before_{e}': keep[e] for e in EVENTS})
    report['val'] = summarize(keep['pred'], keep['truth'], subsets)
    if args.full:
        full = predict_files(model, episode_files(args.full), hi, args.rollouts, device)
        np.savez_compressed(args.out/'full_predictions.npz', **full)
        report['noise_model'] = noise_model(full)
    report['decision_seconds'] = decision_time(model, device, 384)
    (args.out/'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(decision_seconds=report['decision_seconds'],
                          **{n: report['val']['all'][n]['all'] for n in ('align', 'place_xy', 'place_z')})), flush=True)


if __name__ == '__main__':
    main()
