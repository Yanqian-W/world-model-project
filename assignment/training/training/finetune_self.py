"""Fine-tune an image-only diffusion-forcing policy on scripted demonstrations mixed with segments of its own
successful rollouts (Experiment 3.4; single GPU).

--init may also be a policy with the alignment-offset input (finetune_align.py, extra_input 'align'; then --variables
and --val-variables are needed). Its input is kept: the demonstrations get the true offsets of demo_variables.py
with the errors of the init's estimator (finetune_align.AlignNoise, as finetune_align.py), and every segment frame
gets the estimate the agent's policy saw at that frame (the rollout's align_estimate), so its label (the executed
actions, corrections of the servo agent included) goes with the input that produced it.

  --data DIR --val-data DIR   scripted demonstrations, as finetune_policy.py (clean labels, --min-placed)
  --self DIR [DIR ...]        rollouts of assignment.training.data.collect_rollouts, each with the segments chosen by
                              assignment.training.data.self_segments in DIR/segments.json (--segments names the file)
  --self-fraction F           fraction of every batch drawn from the segments; the rest comes from --data
  --level-weight W            segments placed on a tower of 2 or more boxes (k >= 2) are drawn W times as often
  --balance-levels            instead, every tower level k draws the same share of the segment frames (each frame
                              weighted by 1 / the frames of its level)

The label of a segment frame is the 16 blocks of actions the agent executed from it on, block j being the actions of
the j-th following kept frame of the same segment (frames cut out of the segment are skipped, as finetune_policy.py
--drop-phase joins the frames around a cut); blocks past the end of the segment are masked. Optimizer, schedule, EMA,
checkpoints and the evaluation metrics are those of finetune_policy.py; every --eval-every steps the EMA weights
are evaluated on a fixed batch of the validation demonstrations ('eval'), the training demonstrations
('eval_train') and the segments ('eval_self'; trained on, so it shows how well they are fitted). The latent and action
normalization of --init is kept.

  python -m assignment.training.training.finetune_self --init outputs/train/ft-slot-10k/policy.pt \\
      --out outputs/train/self-r1 --data dataset/script-demos-slot-self-collected/train \\
      --val-data dataset/script-demos-slot-self-collected/val --min-placed 4 \\
      --self dataset/self-rollouts-self-collected/t1-stuck dataset/self-rollouts-self-collected/b-stuck \\
      --self-fraction 0.5 --balance-levels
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

from assignment.training.data.cache import STRIDE
from assignment.training.training.finetune_align import AlignData, AlignNoise, align_features, use_variables
from assignment.training.training.finetune_dagger import Mixture
from assignment.training.training.finetune_policy import EpisodeData, evaluate
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy


def frame_estimates(estimates, stuck_steps, frames, stuck_execute, name):
    """The estimate of every frame: the agent estimates at its decisions only, and after a stuck decision (stuck_steps)
    it executes stuck_execute blocks without deciding; those frames get the estimate of the decision that planned
    them (the input their executed blocks came from)."""
    fresh = np.ones(frames, bool)
    for t in stuck_steps:
        j = t//STRIDE
        fresh[j+1:j+stuck_execute] = False
    if fresh.sum() != len(estimates):
        raise ValueError(f'{name}: {len(estimates)} estimates for {fresh.sum()} decisions of {frames} frames')
    return estimates[np.cumsum(fresh)-1]


class SegmentData:
    """GPU-resident frames of the kept segments; sample() as EpisodeData, drawing segments with k >= 2 level_weight
    times as often, or with level_weight None every tower level equally often (share_by_k: the resulting share of
    every level). The frames of each segment are stored contiguously, so the target blocks of a frame are the
    following rows up to the segment's end (limit)."""

    def __init__(self, roots, segments_name, info, horizon, device, proprio_stats, level_weight, align=False):
        z, actions, proprio, limit, levels, offset, count = [], [], [], [], [], 0, 0
        self.align = align
        for root in roots:
            report = json.loads((Path(root)/segments_name).read_text())
            run = json.loads(json.loads((Path(root)/'run.json').read_text())['config'])
            # Without the stuck rule there are no stuck steps, and every frame is a decision.
            stuck_execute = run['stuck_execute'] if 'stuck_execute' in run else 1
            by_seed = {}
            for s in report['segments']:
                by_seed.setdefault(s['seed'], []).append(s)
            for seed, segs in sorted(by_seed.items()):
                with np.load(Path(root)/'episodes'/f'{seed}.npz') as d:
                    lat, act = d['latents'], d['actions']
                    prop = d['proprio']
                    if align:
                        prop = frame_estimates(d['align_estimate'], d['stuck_steps'] if 'stuck_steps' in d.files
                                               else np.zeros(0, int), len(lat), stuck_execute, f'{root} {seed}')
                for s in segs:
                    f = np.asarray(s['frames'])
                    if not len(f):
                        continue
                    z.append(lat[f])
                    actions.append(np.stack([act[i*STRIDE:(i+1)*STRIDE].reshape(-1) for i in f]))
                    proprio.append(prop[f] if align else prop[f*STRIDE])
                    offset += len(f)
                    limit.append(np.full(len(f), offset))
                    levels.append(np.full(len(f), s['k']))
                    count += 1
        if not count:
            raise FileNotFoundError(f'no kept segments in {roots}')
        self.segments, self.horizon, self.device = count, horizon, device
        self.z_mean = torch.tensor(info['z_mean'], dtype=torch.float32, device=device)
        self.z_std = torch.tensor(info['z_std'], dtype=torch.float32, device=device)
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        self.z = torch.from_numpy(np.concatenate(z).astype(np.float32)).to(device)
        self.actions = torch.from_numpy((np.concatenate(actions)-a_mean)/a_std).to(device, amp_dtype())
        if align:
            self.proprio = torch.from_numpy(np.concatenate(proprio).astype(np.float32)).to(device)
        else:
            self.proprio = torch.from_numpy((np.concatenate(proprio)-np.asarray(proprio_stats['mean'], np.float32))
                                            / np.asarray(proprio_stats['std'], np.float32)).to(device)
        self.limit = torch.from_numpy(np.concatenate(limit)).to(device)
        levels = np.concatenate(levels)
        frames = np.bincount(levels, minlength=4)
        if level_weight is None:
            weight = 1/frames[levels]
        else:
            weight = np.where(levels >= 2, level_weight, 1.)
        weight = weight.astype(np.float32)
        self.share_by_k = [float(weight[levels == k].sum()/weight.sum()) for k in range(4)]
        self.frames_by_k = frames.tolist()
        self.weight = torch.from_numpy(weight).to(device)

    def sample(self, generator, batch):
        g = torch.multinomial(self.weight, batch, replacement=True, generator=generator)
        steps = g[:, None]+torch.arange(self.horizon, device=self.device)
        mask = steps < self.limit[g][:, None]
        steps = torch.minimum(steps, self.limit[g][:, None]-1)
        z = (self.z[g]-self.z_mean)/self.z_std
        extra = align_features(self.proprio[g]) if self.align else self.proprio[g]
        return z[:, None], self.actions[steps].float(), mask, extra


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Image-only policy checkpoint to start from')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, required=True, help='Scripted demonstrations (validation)')
    p.add_argument('--min-placed', type=int, default=0)
    p.add_argument('--variables', type=Path, help='demo_variables.py output of --data (alignment-input --init)')
    p.add_argument('--val-variables', type=Path, help='demo_variables.py output of --val-data (alignment-input --init)')
    p.add_argument('--self', dest='self_dirs', type=Path, nargs='+', required=True, help='collect_rollouts.py outputs')
    p.add_argument('--segments', default='segments.json', help='File of self_segments.py in every --self directory')
    p.add_argument('--self-fraction', type=float, default=.5)
    level = p.add_mutually_exclusive_group()
    level.add_argument('--level-weight', type=float, default=3.)
    level.add_argument('--balance-levels', action='store_true')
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
    align = base.get('extra_input') == 'align'
    if cfg.proprio_dim and not align:
        raise SystemExit(f'{args.init} has an extra input other than the alignment offset')
    if align != (args.variables is not None and args.val_variables is not None):
        raise SystemExit('--variables and --val-variables go with an alignment-input --init, and only with it')
    train = EpisodeData(args.data, base, cfg.horizon, device, min_placed=args.min_placed)
    stats = train.proprio_stats
    val = EpisodeData(args.val_data, base, cfg.horizon, device, proprio_stats=stats, min_placed=args.min_placed)
    own = SegmentData(args.self_dirs, args.segments, base, cfg.horizon, device, stats,
                      None if args.balance_levels else args.level_weight, align)
    if align:
        train, val = use_variables(train, args.variables), use_variables(val, args.val_variables)
        noise = AlignNoise(Path(base['estimator']).parent, device)
        demos, val_demos = AlignData(train, noise, args.seed), AlignData(val, noise)
        evals = dict(eval=val_demos, eval_train=AlignData(train, noise), eval_self=own)
    else:
        demos = train
        evals = dict(eval=val, eval_train=train, eval_self=own)
    batches = Mixture(demos, [own], [args.self_fraction])
    sizes = dict(train_episodes=train.episodes, train_anchors=len(train.anchors), val_episodes=val.episodes,
                 self_segments=own.segments, self_frames=len(own.z), self_frames_by_k=own.frames_by_k,
                 self_share_by_k=own.share_by_k)
    model = DFPolicy(cfg).to(device)
    model.load_state_dict(ckpt['state_dict'])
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
            out[name] = evaluate(ema, data, val_gen, align)
        return out

    start = dict(step=0, **evaluate_all())
    print(json.dumps(dict(stage='start', **sizes, parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, extra = batches.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, extra if align else None)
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
