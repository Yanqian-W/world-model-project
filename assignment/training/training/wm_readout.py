"""Readout heads on latents the world model imagines (world-model candidate selection, Experiment 3.9).

For every --stride-th agent frame j of recorded rollouts (collect_rollouts.py), the world model rolls out from the
real latents of frames j-C+1..j (C = its context) with the action blocks the agent executed, --horizon blocks ahead,
and the imagined latent of frame j+H is paired with what the simulator says at that frame:
  held    a box is lifted by the hand (signals.row_lifted, any box)
  count   the official count (the run's placed, 0-4)
Two small MLPs read them from the imagined latent; the same MLPs are also fitted on the real latent of frame j+H
(the ceiling: how readable the quantity is at all) and on the real latent of frame j (no imagination: the future
read from the present). At test time a candidate chunk is scored by the heads on its imagined latent.

--loss adds a third target for the safety check (plan 3.10): loss, whether within the H blocks the tower lost a box
or a box fell over: the stable tower (outcomes.stable_members, the debounced hands-free structure) at frame j+H is
smaller than at frame j, or more boxes are tilted over TILT_DEG and not lifted. A box the hand touches while placing
does not change either, so the dip of the official count during a placement is not a loss. Its head reads the real
latent of frame j and the imagined latent of frame j+H together (the ceiling: with the real latent of j+H; no
imagination: the latent of j alone). The labels need the rollouts' json (goal zone) and are computed in a process
pool before the world model runs.

Frames are split by scene seed (seed % 5 == 0 validation). The report gives, on the validation frames, the accuracy
of each head per phase of frame j (from the truth: 'grasp' no box held and the wrist below its reset height,
'carry' a box held, 'other'), and on the frames where the quantity changes between j and j+H (the decisions that
matter: a grasp that lifts or not, a placement that counts or not) the accuracy of the three inputs.

  python -m assignment.training.training.wm_readout --rollouts dataset/self-rollouts-self-collected/t1-stuck \\
      dataset/self-rollouts-self-collected/b-stuck --out outputs/train/wm-readout-h8 --horizon 8
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import STRIDE
from assignment.training.data.signals import row_lifted

TILT_DEG = 20.

PHASES = ('grasp', 'carry', 'other')
LOW_M = .003


def tower_series(path):
    """Per agent frame: the stable tower's size and the boxes tilted over TILT_DEG and not lifted (--loss)."""
    from assignment.training.data.outcomes import stable_members
    result = json.loads(Path(path).with_suffix('.json').read_text())
    with np.load(path) as d:
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    stable = stable_members(result, truth)
    rows = np.arange(0, len(truth['object_pose']), STRIDE)
    q = truth['object_pose'][rows, :, 3:]
    tilt = np.degrees(np.arccos(np.clip(1-2*(q[..., 1]**2+q[..., 2]**2), -1, 1)))
    lifted = np.stack([row_lifted({k: v[r] for k, v in truth.items()}) for r in rows])
    return stable[rows].sum(1), ((tilt > TILT_DEG) & ~lifted).sum(1)


def episode_samples(path, encoder, a_mean, a_std, horizon, stride, device, series=None):
    """Imagined latents of frames j+H, real latents of j and j+H, targets at j+H and the phase of j."""
    with np.load(path) as d:
        lat, act, placed, proprio = d['latents'], d['actions'], d['placed'], d['proprio']
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_object_')}
    frames, ctx = len(lat), encoder.cfg.context
    steps = len(act)//STRIDE
    blocks = (act[:steps*STRIDE].reshape(steps, -1)-a_mean)/a_std
    js = np.arange(ctx-1, min(frames, steps)-horizon, stride)
    if not len(js):
        return None
    rows = lambda t: {k: v[t] for k, v in truth.items()}
    held = np.array([bool(row_lifted(rows(STRIDE*j)).any()) for j in range(frames)])
    count = np.concatenate([[0], placed])[np.minimum(STRIDE*np.arange(frames), len(placed))]
    low = proprio[STRIDE*np.minimum(np.arange(frames), steps), 2] < proprio[0, 2]-LOW_M
    phase = np.where(held, 1, np.where(low, 0, 2))
    z = torch.from_numpy(lat).to(device)
    a = torch.from_numpy(blocks.astype(np.float32)).to(device)
    emb = torch.stack([z[j-ctx+1:j+1] for j in js])
    acts = torch.stack([a[j-ctx+1:j+horizon] for j in js])
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        pred = encoder.rollout(emb, encoder.action_encoder(acts), horizon)[:, -1].float()
    t = js+horizon
    out = dict(imagined=pred.cpu().numpy(), present=lat[js], future=lat[t], held=held[t].astype(np.int64),
               count=count[t].astype(np.int64), held_now=held[js].astype(np.int64), count_now=count[js].astype(np.int64),
               phase=phase[js], seed=np.full(len(js), int(path.stem)))
    if series is not None:
        size, fallen = series
        out['loss'] = ((size[t] < size[js]) | (fallen[t] > fallen[js])).astype(np.int64)
    return out


def fit_head(x, y, classes, val_x, steps, device, seed):
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0)+1e-6
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, classes)).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    X = torch.from_numpy((x-mean)/std).float().to(device)
    Y = torch.from_numpy(y).to(device)
    # Balanced classes: rare outcomes (a lift, a count increase) are what the scores must tell apart.
    w = torch.from_numpy(len(y)/(classes*np.maximum(np.bincount(y, minlength=classes), 1))).float().to(device)
    g = torch.Generator(device).manual_seed(seed)
    for _ in range(steps):
        j = torch.randint(len(X), (1024,), device=device, generator=g)
        loss = nn.functional.cross_entropy(net(X[j]), Y[j], weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net(torch.from_numpy((val_x-mean)/std).float().to(device)).softmax(-1).cpu().numpy()
    return dict(net=net.cpu(), mean=mean, std=std), out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, nargs='+', required=True)
    p.add_argument('--world-model', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    p.add_argument('--horizon', type=int, default=8, help='Blocks ahead')
    p.add_argument('--stride', type=int, default=2, help='Every this many agent frames')
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--loss', action='store_true', help='Also the loss target (module docstring)')
    p.add_argument('--workers', type=int, default=14, help='Processes for the --loss labels')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.training.jepa import load_model
    device = 'cuda'
    encoder, info = load_model(args.world_model, device)
    # Per-action statistics, tiled over the STRIDE actions of a block (as the world model's training cache does).
    a_mean = np.tile(np.asarray(info['action_mean'], np.float32), STRIDE)
    a_std = np.tile(np.asarray(info['action_std'], np.float32), STRIDE)
    files = [f for r in args.rollouts for f in sorted((r/'episodes').glob('*.npz'))]
    if not files:
        raise FileNotFoundError(f'no episodes in {args.rollouts}')
    series = [None]*len(files)
    if args.loss:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as pool:
            series = list(pool.map(tower_series, files, chunksize=8))
    parts = [s for s in (episode_samples(f, encoder, a_mean, a_std, args.horizon, args.stride, device, ser)
                         for f, ser in zip(files, series)) if s is not None]
    data = {k: np.concatenate([s[k] for s in parts]) for k in parts[0]}
    val = data['seed'] % 5 == 0
    report = dict(args={k: str(v) for k, v in vars(args).items()}, frames=int(len(val)), val_frames=int(val.sum()))
    heads = {}
    for target, classes in (('held', 2), ('count', 5)):
        y, now = data[target], data[f'{target}_now']
        changed = (y != now)[val]
        res = {}
        for source in ('imagined', 'future', 'present'):
            head, prob = fit_head(data[source][~val], y[~val], classes, data[source][val], args.steps, device, args.seed)
            pred = prob.argmax(1)
            ok = pred == y[val]
            res[source] = dict(accuracy=float(ok.mean()),
                               changed_accuracy=float(ok[changed].mean()) if changed.any() else None,
                               by_phase={ph: float(ok[data['phase'][val] == i].mean()) for i, ph in enumerate(PHASES)
                                         if (data['phase'][val] == i).any()},
                               changed_by_phase={ph: float(ok[changed & (data['phase'][val] == i)].mean())
                                                 for i, ph in enumerate(PHASES) if (changed & (data['phase'][val] == i)).any()})
            if source == 'imagined':
                heads[target] = head
        res['changed_frames'] = int(changed.sum())
        res['changed_by_phase_frames'] = {ph: int((changed & (data['phase'][val] == i)).sum()) for i, ph in enumerate(PHASES)}
        report[target] = res
        print(json.dumps({target: res}), flush=True)
    if args.loss:
        y = data['loss']
        res = dict(positive_share=float(y.mean()))
        inputs = dict(imagined=np.concatenate([data['present'], data['imagined']], 1),
                      future=np.concatenate([data['present'], data['future']], 1), present=data['present'])
        for source, x in inputs.items():
            head, prob = fit_head(x[~val], y[~val], 2, x[val], args.steps, device, args.seed)
            pv, yv = prob[:, 1], y[val]
            auc = float(((pv[yv == 1][:, None] > pv[yv == 0][None]).mean())) if 0 < yv.sum() < len(yv) else None
            res[source] = dict(auc=auc, recall=float((pv[yv == 1] > .5).mean()), false_alarm_rate=float((pv[yv == 0] > .5).mean()))
            if source == 'imagined':
                heads['loss'] = head
        report['loss'] = res
        print(json.dumps({'loss': res}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(heads=heads, horizon=args.horizon, world_model=str(args.world_model)), args.out/'heads.pt')
    (args.out/'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
