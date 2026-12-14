"""Fine-tune an image-only policy with the alignment offset as an extra input (Experiment 3.6, step 3; single GPU).

Data as finetune_policy.py on scripted demonstrations (one frame of context); the policy gets one extra input,
align_features of the alignment offset of state_variables (wrist minus the grasp pose of the nearest box,
horizontal, with its valid bit), through DFPolicy's extra-input embedding, which starts at zero, so training
starts from the behaviour of --init.

Training input: the true offset of the frame (demo_variables.py, the same definition the estimator learns) with
an estimation error drawn afresh in every batch from the errors the test-time estimator (--estimator,
estimator.py) made on the student's own validation frames (its val_predictions.npz and full_predictions.npz):
a frame whose offset is valid gets the error (estimate minus truth) and the estimated valid bit of a random
validation frame whose true offset falls in the same size bin (estimator.BINS_MM); a frame without a valid offset
gets the estimate of a random validation frame without one. The policy reads one frame, so this is the error
distribution it meets at a decision, with the estimator's outliers and valid-bit mistakes. The logged evaluations
use a fixed draw (eval, eval_train) and the true offset (eval_truth). At test time
(assignment/training/planning/align_agent.py) the offset comes from the estimator, whose path is kept in the
checkpoint's info (extra_input='align').

  python -m assignment.training.training.finetune_align --init outputs/train/ft-slot-10k/policy.pt \\
      --out outputs/train/align-vit128-10k --data dataset/script-demos-slot-self-collected/train \\
      --val-data dataset/script-demos-slot-self-collected/val --min-placed 4 \\
      --variables dataset/demo-variables-self-collected/slot-train --val-variables dataset/demo-variables-self-collected/slot-val \\
      --estimator outputs/train/estimator-vit128/estimator.pt
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.training.estimator import BINS_MM, SCALE_M
from assignment.training.training.finetune_policy import EpisodeData, evaluate
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy

ALIGN = [0, 1, 2]           # state_variables columns: align x, y (metres), align_valid


def align_features(v):
    """(B, 3) policy input of alignment offsets in state_variables' layout (metres, valid bit)."""
    return torch.cat([v[:, :2]/SCALE_M, v[:, 2:3]], 1).float()


def group_of(v):
    """0 for no valid offset, else 1 + the index of the offset's size bin (estimator.BINS_MM)."""
    v = torch.as_tensor(v)
    mm = torch.hypot(v[:, 0], v[:, 1])*1000
    inner = torch.tensor(BINS_MM[1:-1], dtype=mm.dtype, device=mm.device)
    return torch.where(v[:, 2] > 0, torch.bucketize(mm, inner, right=True)+1, 0)


class AlignNoise:
    """Estimation errors of an estimator on its validation frames, resampled per size bin (module docstring)."""

    def __init__(self, estimator_dir, device):
        pred, truth = [], []
        for name in ('val_predictions.npz', 'full_predictions.npz'):
            with np.load(Path(estimator_dir)/name) as d:
                pred.append(d['pred'][:, ALIGN])
                truth.append(d['truth'][:, ALIGN])
        pred, truth = torch.from_numpy(np.concatenate(pred)), torch.from_numpy(np.concatenate(truth))
        group = group_of(truth)
        order = torch.argsort(group, stable=True)
        valid = (pred[:, 2] > 0).float()
        self.delta = torch.cat([pred[:, :2]-truth[:, :2], valid[:, None]], 1)[order].to(device)
        self.counts = torch.bincount(group, minlength=len(BINS_MM)).to(device)
        if (self.counts == 0).any():
            raise ValueError(f'no validation frame in some group: {self.counts.tolist()}')
        self.starts = torch.cumsum(self.counts, 0)-self.counts
        self.summary = dict(frames_by_group=self.counts.tolist(), groups=['none']+[
            f'{a:g}-{b:g}' for a, b in zip(BINS_MM[:-1], BINS_MM[1:])])

    def __call__(self, v, generator):
        g = group_of(v)
        j = self.starts[g]+(torch.rand(len(v), device=v.device, generator=generator)*self.counts[g]).long()
        d = self.delta[j]
        return torch.cat([(v[:, :2]+d[:, :2])*d[:, 2:3], d[:, 2:3]], 1)


class AlignData:
    """An EpisodeData whose extra input is the alignment offset: with noise (AlignNoise) or the truth (None). The
    noise has its own generator (noise_gen), so with and without noise the frames and the policy's samples are the
    same."""

    def __init__(self, data, noise, seed=0):
        self.data, self.noise = data, noise
        self.noise_gen = torch.Generator(data.device).manual_seed(seed)

    def sample(self, generator, batch):
        z, actions, mask, v, *rest = self.data.sample(generator, batch)
        if self.noise is not None:
            v = self.noise(v, self.noise_gen)
        return z, actions, mask, align_features(v), *rest


def use_variables(data, root):
    """Replace the extra input of a loaded EpisodeData by the true alignment offsets of demo_variables.py."""
    out = []
    for f, keep in zip(data.files, data.keep):
        v = np.load(Path(root)/f.name)['variables']
        if len(v) != len(keep):
            raise ValueError(f'{root}/{f.name}: {len(v)} frames of variables for {len(keep)} frames')
        out.append(v[keep][:, ALIGN])
    data.proprio = torch.from_numpy(np.concatenate(out)).to(data.proprio.device)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Image-only policy checkpoint to start from')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, required=True, help='Scripted demonstrations (validation)')
    p.add_argument('--variables', type=Path, required=True, help='demo_variables.py output of --data')
    p.add_argument('--val-variables', type=Path, required=True, help='demo_variables.py output of --val-data')
    p.add_argument('--min-placed', type=int, default=0)
    p.add_argument('--estimator', type=Path, required=True,
                   help='estimator.pt used at test time; its directory holds the predictions the noise is drawn from')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if cfg.proprio_dim:
        raise SystemExit(f'{args.init} has an extra input; finetune_align.py starts from image-only policies')
    train = use_variables(EpisodeData(args.data, base, cfg.horizon, device, min_placed=args.min_placed), args.variables)
    val = use_variables(EpisodeData(args.val_data, base, cfg.horizon, device, proprio_stats=train.proprio_stats,
                                    min_placed=args.min_placed), args.val_variables)
    noise = AlignNoise(args.estimator.parent, device)
    batches = AlignData(train, noise, args.seed)
    evals = dict(eval=AlignData(val, noise), eval_train=AlignData(train, noise), eval_truth=AlignData(val, None))
    sizes = dict(train_episodes=train.episodes, train_anchors=len(train.anchors), val_episodes=val.episodes,
                 train_align_valid=float(train.proprio[:, 2].mean()), noise=noise.summary)
    cfg.proprio_dim = len(ALIGN)
    base.update(extra_input='align', estimator=str(args.estimator))
    model = DFPolicy(cfg).to(device)
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    if unexpected or any(not k.startswith('prop_in.') for k in missing):
        raise SystemExit(f'checkpoint does not match the model: missing {missing}, unexpected {unexpected}')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(base, args=json.loads(json.dumps(vars(args), default=str)), init=str(args.init),
                init_step=base.get('step'), parameters=sum(prm.numel() for prm in model.parameters()), **sizes)
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)

    def evaluate_all():
        out = {}
        for name, data in evals.items():
            val_gen.manual_seed(1234)
            data.noise_gen.manual_seed(1234)
            out[name] = evaluate(ema, data, val_gen, True)
        return out

    start = dict(step=0, **evaluate_all())
    print(json.dumps(dict(stage='start', **sizes, parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, extra = batches.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, extra)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-args.ema)
        running.append((loss.item(), grad))
        if step % 100 == 0 or step == args.steps:
            loss_avg, grad_avg = [sum(v)/len(v) for v in zip(*running)]
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                row.update(evaluate_all())
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
