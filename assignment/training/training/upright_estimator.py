"""Estimator of the re-approach target (plan 3.10): where the nearest upright box is, and whether one is left.

When the student stops trying, the box nearest the hand is mostly a fallen one (Experiment 3.10 development); the
estimator.py target (state_variables.nearest_box) does not tell fallen from upright. This estimator reads the same
128 px frame and outputs, in metres, the wrist minus the scripted grasp pose of the nearest upright box (tilted less
than TILT_DEG, outside the tower, not lifted and off the ground), and a bit: whether such a box is left on the table.

Labels come from the rollouts' simulator rows at the frames render_student_frames.py rendered (frame f is control
step STRIDE f): the tower is the official score's membership (support_score.supported_height over the last 31
rows, as sim.score() and state_variables.nearest_box), the grasp pose box position - scripted.box_grasps offset, the wrist the
recorded proprio; the rollout of a frames directory <name>-train (-val, -full) is the --rollouts directory <name>. As a check of the frame alignment, the same computation for the nearest box of any tilt must give
the frames' own alignment offset (state_variables) wherever both are defined.

The network is the vit128 estimator's (a copy of the world model's encoder, trained with it) with a new head; the
encoder starts from --init (an estimator.py vit128 estimator). Training as estimator.py (AdamW, one cycle, weights
of the lowest loss on the held-out training scenes seed % SELECT_MOD == SELECT). The report gives, on the --val
frames, by the true distance to the target: the error, the estimate's size over the true size and the direction
error (angle), the accuracy of the bit, and how often the estimated target point is nearest the right box among the
boxes left (upright or fallen); separately for the frames whose nearest box is a fallen one.

  python -m assignment.training.training.upright_estimator --init outputs/train/estimator-vit128/estimator.pt \\
      --train dataset/student-frames-self-collected/{t1-stuck,b-stuck,r1-servo-stuck}-train \\
      --val dataset/student-frames-self-collected/{t1-stuck,b-stuck,r1-servo-stuck}-val \\
      --rollouts dataset/self-rollouts-self-collected/{t1-stuck,b-stuck,r1-servo-stuck} --out outputs/train/upright-vit128
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.training.estimator import SCALE_M, SELECT, SELECT_MOD, episode_files, fit

TILT_DEG = 20.
KINDS = ('upright', 'fallen', 'tower', 'gone')      # gone: lifted or on the ground
DIST_BINS_MM = (0, 40, 100, 200, 400, np.inf)


def tilt_deg(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1)))


def label_file(job):
    """Labels of one frames file: up (N, 3) wrist - target grasp pose and the bit, points (N, 4, 2) grasp poses of
    all boxes, kind (N, 4) index into KINDS, wrist (N, 2); and the largest disagreement (m) with the frames' own
    alignment offset."""
    frames_file, rollouts = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.signals import row_lifted
    from cube_pick.support_score import supported_height
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    seed = int(Path(frames_file).stem)
    # Frames of <rollout name>-train/-val/-full; several rollouts share scene seeds (two systems on the same scenes).
    name = Path(frames_file).parent.parent.name.rsplit('-', 1)[0]
    src = next(Path(r) for r in rollouts if Path(r).name == name)/'episodes'/f'{seed}.npz'
    meta = json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as d:
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        proprio = d['proprio']
    with np.load(frames_file) as d:
        frames, own = d['frame'], d['variables']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    grasps = box_grasps(env.env, seed, full_grip=True)
    env.close()
    offset = np.stack([grasps[b][0][:2] for b in range(len(grasps))])
    goal, half = tuple(meta['goal_xy']), meta['goal_half_width']
    n = len(frames)
    up, points = np.zeros((n, 3), np.float32), np.zeros((n, len(offset), 2), np.float32)
    kind, wrist, check = np.zeros((n, len(offset)), np.int8), np.zeros((n, 2), np.float32), 0.
    for i, f in enumerate(frames):
        t = int(f)*STRIDE
        row = {k: v[t] for k, v in truth.items()}
        members = np.zeros(len(offset), bool)
        members[supported_height([{k: v[s] for k, v in truth.items()} for s in range(max(0, t-30), t+1)], goal, half,
                                 window=31)['object_indices']] = True
        gone = row_lifted(row) | (row['object_ground_contacts'] > 0)
        fallen = tilt_deg(row['object_pose'][:, 3:]) > TILT_DEG
        kind[i] = np.where(members, 2, np.where(gone, 3, np.where(fallen, 1, 0)))
        wrist[i] = proprio[t, :2]
        points[i] = row['object_pose'][:, :2]-offset
        dist = np.linalg.norm(wrist[i]-points[i], axis=1)
        if (kind[i] == 0).any():
            b = np.flatnonzero(kind[i] == 0)[np.argmin(dist[kind[i] == 0])]
            up[i] = [*(wrist[i]-points[i, b]), 1.]
        left = np.flatnonzero(kind[i] <= 1)
        if own[i, 2] > 0 and len(left) and not row_lifted(row).any():
            b = left[np.argmin(dist[left])]
            check = max(check, float(np.abs(wrist[i]-points[i, b]-own[i, :2]).max()))
    return dict(up=up, points=points, kind=kind, wrist=wrist), check


def labels(files, rollouts, workers):
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(label_file, [(str(f), [str(r) for r in rollouts]) for f in files], chunksize=4))
    return [o for o, _ in out], max(c for _, c in out)


class UprightEstimator(nn.Module):
    """forward(image128) -> (B, 3): offset / SCALE_M and the logit of the bit; variables() -> metres and 0/1."""

    def __init__(self, world_model):
        super().__init__()
        from assignment.training.training.jepa import load_model
        wm = load_model(world_model, 'cpu')[0]
        self.vit = wm.encoder
        self.register_buffer('pixel_mean', wm.pixel_mean.clone())
        self.register_buffer('pixel_std', wm.pixel_std.clone())
        self.net = nn.Sequential(nn.Linear(wm.cfg.dim, 512), nn.GELU(), nn.Linear(512, 3))

    def forward(self, image128):
        x = (image128.permute(0, 3, 1, 2).float()/255-self.pixel_mean)/self.pixel_std
        return self.net(self.vit(x))

    @staticmethod
    def variables(out):
        out = out.float()
        valid = (out[:, 2] > 0).float()
        return torch.cat([out[:, :2]*SCALE_M*valid[:, None], valid[:, None]], 1)


def load(path, device='cuda'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = UprightEstimator(ckpt['world_model'])
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def loss_of(out, up):
    out = out.float()
    reg = nn.functional.smooth_l1_loss(out[:, :2], up[:, :2]/SCALE_M, reduction='none').sum(1)
    reg = (reg*up[:, 2]).sum()/up[:, 2].sum().clamp(min=1)
    return reg+nn.functional.binary_cross_entropy_with_logits(out[:, 2], up[:, 2])


def load_set(files, labs):
    n = sum(len(l['up']) for l in labs)
    with np.load(files[0]) as d:
        shape = d['image'].shape[1:]
    data = dict(image=torch.empty((n,)+shape, dtype=torch.uint8), up=torch.empty((n, 3)),
                seed=torch.empty(n, dtype=torch.long))
    i = 0
    for f, l in zip(files, labs):
        with np.load(f) as d:
            img = d['image']
        data['image'][i:i+len(img)] = torch.from_numpy(img)
        data['up'][i:i+len(img)] = torch.from_numpy(l['up'])
        data['seed'][i:i+len(img)] = int(f.stem)
        i += len(img)
    return data


def report(pred, labs):
    """The metrics of the module docstring on concatenated labels."""
    up = np.concatenate([l['up'] for l in labs])
    points = np.concatenate([l['points'] for l in labs])
    kind = np.concatenate([l['kind'] for l in labs])
    wrist = np.concatenate([l['wrist'] for l in labs])
    valid = up[:, 2] > 0
    dist = np.linalg.norm(wrist[:, None]-points, axis=2)
    left = kind <= 1
    nearest = np.where(left, dist, np.inf).argmin(1)
    nearest_fallen = left.any(1) & (kind[np.arange(len(kind)), nearest] == 1)
    true_t = np.where(kind == 0, dist, np.inf).argmin(1)
    est_point = wrist-pred[:, :2]
    est_t = np.where(left, np.linalg.norm(est_point[:, None]-points, axis=2), np.inf).argmin(1)
    size = np.linalg.norm(up[:, :2], axis=1)*1000
    err = np.linalg.norm(pred[:, :2]-up[:, :2], axis=1)*1000
    ratio = np.linalg.norm(pred[:, :2], axis=1)*1000/np.maximum(size, 1e-6)
    cos = (pred[:, :2]*up[:, :2]).sum(1)/np.maximum(np.linalg.norm(pred[:, :2], axis=1)*np.linalg.norm(up[:, :2], axis=1), 1e-12)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out = dict(frames=int(len(up)), bit_accuracy=float(((pred[:, 2] > 0) == valid).mean()),
               bit_true_share=float(valid.mean()))
    for name, sub in (('all', valid & (pred[:, 2] > 0)), ('nearest_fallen', valid & nearest_fallen & (pred[:, 2] > 0))):
        res = dict(frames=int(sub.sum()), right_box=float((est_t[sub] == true_t[sub]).mean()) if sub.any() else None)
        for a, b in zip(DIST_BINS_MM[:-1], DIST_BINS_MM[1:]):
            s = sub & (size >= a) & (size < b)
            if s.sum() < 10:
                continue
            res[f'{a}-{b}'] = dict(frames=int(s.sum()), error_median=float(np.median(err[s])),
                                   size_ratio_median=float(np.median(ratio[s])),
                                   angle_median=float(np.median(angle[s])), angle_over_45=float((angle[s] > 45).mean()),
                                   right_box=float((est_t[s] == true_t[s]).mean()))
        out[name] = res
    return out


@torch.no_grad()
def predict(model, data, device):
    out = []
    for i in range(0, len(data['image']), 256):
        with torch.autocast('cuda', torch.bfloat16):
            out.append(UprightEstimator.variables(model(data['image'][i:i+256].to(device))).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='estimator.py vit128 estimator.pt: the encoder starts from it')
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--val', type=Path, nargs='+', required=True)
    p.add_argument('--rollouts', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--world-model', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    p.add_argument('--count-only', action='store_true', help='Only label the frames and print the counts')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_files, val_files = episode_files(args.train), episode_files(args.val)
    train_labs, check_t = labels(train_files, args.rollouts, args.workers)
    val_labs, check_v = labels(val_files, args.rollouts, args.workers)
    check = max(check_t, check_v)
    if check > .002:
        raise RuntimeError(f'labels disagree with the frames\' alignment offsets by up to {check*1000:.1f} mm')

    def counts(labs):
        up = np.concatenate([l['up'] for l in labs])
        kind = np.concatenate([l['kind'] for l in labs])
        dist = np.linalg.norm(np.concatenate([l['wrist'] for l in labs])[:, None]-np.concatenate([l['points'] for l in labs]), axis=2)
        left = kind <= 1
        near_fallen = left.any(1) & (kind[np.arange(len(kind)), np.where(left, dist, np.inf).argmin(1)] == 1)
        return dict(frames=int(len(up)), upright_left=int((up[:, 2] > 0).sum()), nearest_fallen=int(near_fallen.sum()),
                    nearest_fallen_upright_left=int((near_fallen & (up[:, 2] > 0)).sum()),
                    no_upright_left=int((up[:, 2] == 0).sum()))
    rep = dict(args={k: str(v) for k, v in vars(args).items()}, label_check_mm=check*1000,
               train_counts=counts(train_labs), val_counts=counts(val_labs))
    print(json.dumps({k: rep[k] for k in ('label_check_mm', 'train_counts', 'val_counts')}), flush=True)
    if args.count_only:
        return
    device = 'cuda'
    data = load_set(train_files, train_labs)
    seeds = data['seed'].numpy()
    select = seeds % SELECT_MOD == SELECT
    model = UprightEstimator(args.world_model).to(device)
    init = torch.load(args.init, map_location='cpu', weights_only=False)
    if init['source'] != 'vit128':
        raise ValueError(f'{args.init} is not a vit128 estimator')
    missing, unexpected = model.load_state_dict({k: v for k, v in init['model'].items() if not k.startswith('net.')},
                                                strict=False)
    if unexpected or any(not k.startswith('net.') for k in missing):
        raise ValueError(f'encoder weights of {args.init} do not match: {missing} {unexpected}')
    forward = lambda b, train: loss_of(model(b['image']), b['up'].float())
    rep['select_loss'] = fit(model, model.parameters(), data, ['image', 'up'], np.flatnonzero(~select),
                             np.flatnonzero(select), forward, args.steps, args.batch, args.lr, args.seed, device)
    del data
    model.eval()
    torch.save(dict(world_model=str(args.world_model), model=model.state_dict()), args.out/'estimator.pt')
    val = load_set(val_files, val_labs)
    rep['val'] = report(predict(model, val, device), val_labs)
    (args.out/'report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep['val']), flush=True)


if __name__ == '__main__':
    main()
