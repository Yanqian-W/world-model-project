"""Fine-tune a diffusion-forcing policy from a checkpoint (single GPU, data resident on the GPU).

Two data sources:
  --data DIR --val-data DIR   scripted demonstrations recorded by assignment.training.data.collect_script;
                              the labels are the controller's clean actions (--label executed for the noisy ones).
                              With --proprio the 75-D proprioception of the current frame is an extra input
                              (PolicyConfig.proprio_dim); its embedding starts at zero.
  --cache DIR --latents DIR   the released demonstration cache, as in train_policy.py (control run).

The latent and action normalization of the initial checkpoint is kept, so the fine-tuned policy is a
drop-in replacement for it. Checkpoints hold EMA weights and are written every --save-every steps.
Every --eval-every steps the EMA weights are evaluated on a fixed batch of the validation set ('eval')
and, with the same metrics, on a fixed batch of the training set ('eval_train').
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

from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, LatentData, PolicyConfig, save_policy


class EpisodeData:
    """GPU-resident episodes of collect_script.py; samples (latent, target blocks, mask, proprio).

    Every frame is an anchor. Blocks past the end of the episode are masked.
    """

    def __init__(self, root, info, horizon, device, label='clean', proprio_stats=None):
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        z, actions, proprio, limit, offset = [], [], [], [], 0
        for f in files:
            with np.load(f) as d:
                n = len(d['latents'])
                z.append(d['latents'])
                actions.append(d[label].reshape(n, -1))
                proprio.append(d['proprio'])
            offset += n
            limit.append(np.full(n, offset))
        self.episodes, self.horizon, self.device = len(files), horizon, device
        self.z_mean = torch.tensor(info['z_mean'], dtype=torch.float32, device=device)
        self.z_std = torch.tensor(info['z_std'], dtype=torch.float32, device=device)
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        self.z = torch.from_numpy(np.concatenate(z)).to(device)
        self.actions = torch.from_numpy((np.concatenate(actions)-a_mean)/a_std).to(device, amp_dtype())
        proprio = np.concatenate(proprio).astype(np.float32)
        if proprio_stats is None:
            proprio_stats = dict(mean=proprio.mean(0).tolist(), std=np.maximum(proprio.std(0), 1e-3).tolist())
        self.proprio_stats = proprio_stats
        self.proprio = torch.from_numpy((proprio-np.asarray(proprio_stats['mean'], np.float32))
                                        / np.asarray(proprio_stats['std'], np.float32)).to(device)
        self.limit = torch.from_numpy(np.concatenate(limit)).to(device)
        self.anchors = torch.arange(offset, device=device)

    def sample(self, generator, batch):
        g = self.anchors[torch.randint(len(self.anchors), (batch,), device=self.device, generator=generator)]
        steps = g[:, None]+torch.arange(self.horizon, device=self.device)
        mask = steps < self.limit[g][:, None]
        steps = torch.minimum(steps, self.limit[g][:, None]-1)
        z = (self.z[g].float()-self.z_mean)/self.z_std
        return z[:, None], self.actions[steps].float(), mask, self.proprio[g]


class CacheData(LatentData):
    """The released cache with the same sample() signature as EpisodeData (no proprioception)."""

    def sample(self, generator, batch):
        return (*super().sample(generator, batch), None)


@torch.no_grad()
def evaluate(model, val, generator, use_proprio, batch=4096):
    z, actions, mask, proprio = val.sample(generator, batch)
    proprio = proprio if use_proprio else None
    with autocast(amp_dtype(training=True)):
        out = dict(val_loss=float(model.loss(z, actions, mask, generator, proprio)))
        for h in (1, model.cfg.horizon):
            err = (model.sample(z, h, generator=generator, proprio=proprio)-actions[:, :h]).square().mean(-1)
            m = mask[:, :h]
            out[f'mse_h{h}_first'] = float(err[:, 0][m[:, 0]].mean())
            out[f'mse_h{h}_all'] = float((err*m).sum()/m.sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy checkpoint to start from')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, help='Scripted demonstrations (validation)')
    p.add_argument('--label', default='clean', choices=('clean', 'executed'))
    p.add_argument('--proprio', action='store_true', help='Add the proprioception input (needs --data)')
    p.add_argument('--cache', type=Path, help='Released demonstration cache (control run)')
    p.add_argument('--latents', type=Path)
    p.add_argument('--max-sigma', type=float, default=None, help='With --cache: only episodes with action noise <= this')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if (args.data is None) == (args.cache is None):
        raise SystemExit('give either --data/--val-data or --cache/--latents')
    if args.proprio and args.data is None:
        raise SystemExit('--proprio needs --data: the released cache has no proprioception')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if args.data is not None:
        train = EpisodeData(args.data, base, cfg.horizon, device, args.label)
        val = EpisodeData(args.val_data, base, cfg.horizon, device, args.label, train.proprio_stats)
        sizes = dict(train_episodes=train.episodes, val_episodes=val.episodes)
    else:
        train = CacheData(args.cache, args.latents, 'train', cfg.context, cfg.horizon, device, args.max_sigma)
        val = CacheData(args.cache, args.latents, 'val', cfg.context, cfg.horizon, device, args.max_sigma)
        sizes = {}
    if args.proprio:
        cfg.proprio_dim = train.proprio.size(1)
        base.update(proprio_mean=train.proprio_stats['mean'], proprio_std=train.proprio_stats['std'])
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
    info = dict(base, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                init=str(args.init), init_step=base.get('step'), train_anchors=len(train.anchors),
                val_anchors=len(val.anchors), parameters=sum(prm.numel() for prm in model.parameters()), **sizes)
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    val_gen.manual_seed(1234)
    start = dict(step=0, eval=evaluate(ema, val, val_gen, args.proprio))
    val_gen.manual_seed(1234)
    start['eval_train'] = evaluate(ema, train, val_gen, args.proprio)
    print(json.dumps(dict(stage='start', train_anchors=len(train.anchors), val_anchors=len(val.anchors), **sizes,
                          parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, proprio = train.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, proprio if args.proprio else None)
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
                val_gen.manual_seed(1234)
                row['eval'] = evaluate(ema, val, val_gen, args.proprio)
                # same metrics on a fixed batch of the training set, for an overfitting check on equal terms
                val_gen.manual_seed(1234)
                row['eval_train'] = evaluate(ema, train, val_gen, args.proprio)
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
