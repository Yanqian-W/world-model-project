"""Fine-tune a diffusion-forcing policy from a checkpoint (single GPU, data resident on the GPU).

Two data sources:
  --data DIR --val-data DIR   scripted demonstrations recorded by assignment.training.data.collect_script;
                              the labels are the controller's clean actions (--label executed for the noisy ones).
                              With --proprio the 75-D proprioception of the current frame is an extra input
                              (PolicyConfig.proprio_dim); its embedding starts at zero.
                              With --command the extra input is instead the agent's memory of its own commands,
                              the change of the commanded targets since the start of the episode, replayed from
                              the executed actions (assignment/training/data/command_memory.py, 25 dims). It is an
                              input the agent may use at test time (Experiment 1.2); the checkpoint's info records
                              extra_input='command', command_mean and command_std, and the policy is evaluated
                              with assignment/training/planning/command_agent.py (evaluate.py --kind command).
                              A checkpoint that already reads the command change (extra_input='command') keeps its
                              command normalization; continue training it with --command.
                              --min-placed N keeps only the episodes whose peak placed count reached N, in both
                              the training and the validation set.
                              --drop-phase NAME ... cuts the frames whose control steps all belong to these phases
                              of the scripted controller (meta phases, e.g. settle: the hand waits above the tower
                              after every placement) out of every episode, in both sets: the frames before and after
                              the cut are joined, so the target blocks skip it. The command change is computed on
                              the whole episode before the cut.
  --cache DIR --latents DIR   the released demonstration cache, as in train_policy.py (control run).

The latent and action normalization of the initial checkpoint is kept, so the fine-tuned policy is a
drop-in replacement for it. With --scratch only the configuration and the normalization of --init are used:
the weights are freshly initialized, as in train_policy.py (whose defaults are --lr 3e-4 --warmup 2000).
Checkpoints hold EMA weights and are written every --save-every steps.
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

from assignment.training.data.command_memory import command_change, from_env
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, LatentData, PolicyConfig, save_policy


class EpisodeData:
    """GPU-resident episodes of collect_script.py; samples (latent, target blocks, mask, proprio).

    Every frame is an anchor. Blocks past the end of the episode are masked. Only the episodes whose peak
    placed count (meta max_placed) is at least min_placed are loaded; `files` lists them. Frames whose control
    steps all belong to drop_phases are left out and the remaining frames joined; `keep` holds, for every file, the
    mask of the frames kept.
    """

    def __init__(self, root, info, horizon, device, label='clean', proprio_stats=None, min_placed=0, drop_phases=()):
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        z, actions, proprio, limit, offset, kept, masks = [], [], [], [], 0, [], []
        for f in files:
            with np.load(f) as d:
                meta = json.loads(str(d['meta']))
                if meta['max_placed'] < min_placed:
                    continue
                kept.append(f)
                drop = [meta['phases'].index(p) for p in drop_phases if p in meta['phases']]
                keep = ~np.isin(d['phase'], drop).all(1)
                masks.append(keep)
                n = int(keep.sum())
                z.append(d['latents'][keep])
                actions.append(d[label][keep].reshape(n, -1))
                proprio.append(d['proprio'][keep])
            offset += n
            limit.append(np.full(n, offset))
        if not kept:
            raise FileNotFoundError(f'no episodes in {root} with at least {min_placed} placed')
        if drop_phases and all(m.all() for m in masks):
            raise ValueError(f'no frame of {root} is in the phases {drop_phases}')
        self.files, self.keep, self.episodes, self.horizon, self.device = kept, masks, len(kept), horizon, device
        self.dropped_frames = int(sum((~m).sum() for m in masks))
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


def command_inputs(files, labelled, memory, keep=None):
    """The command change (command_memory.command_change) of the frames that a loader of these files holds, in
    its order: every frame (EpisodeData, labelled False) or the labelled frames sample_frame (finetune_dagger's
    DaggerData). keep: EpisodeData.keep, the frames kept of every file; the change is computed on the whole
    episode first."""
    out = []
    for i, f in enumerate(files):
        with np.load(f) as d:
            change = command_change(memory, d['executed'].reshape(-1, 25), len(d['latents']))
            out.append(change[d['sample_frame']] if labelled else change if keep is None else change[keep[i]])
    return np.concatenate(out)


def use_command(data, files, labelled, memory, stats, keep=None):
    """Replace the extra input of a loaded EpisodeData or DaggerData by the z-scored command change."""
    change = command_inputs(files, labelled, memory, keep)
    if len(change) != len(data.proprio):
        raise ValueError(f'{len(change)} command rows for {len(data.proprio)} frames')
    data.proprio = torch.from_numpy((change-np.asarray(stats['mean'], np.float32))
                                    / np.asarray(stats['std'], np.float32)).to(data.proprio.device)
    return data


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
    p.add_argument('--command', action='store_true',
                   help='Add the command-change input of command_memory.py instead (needs --data)')
    p.add_argument('--min-placed', type=int, default=0,
                   help='With --data: only episodes whose peak placed count reached this')
    p.add_argument('--drop-phase', nargs='+', default=[],
                   help='Cut the frames of these scripted-controller phases out of the demonstrations (needs --data)')
    p.add_argument('--scratch', action='store_true',
                   help='Freshly initialized weights; only the configuration and normalization of --init are kept')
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
    if (args.proprio or args.command or args.min_placed or args.drop_phase) and args.data is None:
        raise SystemExit('--proprio, --command, --min-placed and --drop-phase need --data')
    if args.proprio and args.command:
        raise SystemExit('give --proprio or --command, not both')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if args.data is not None:
        train = EpisodeData(args.data, base, cfg.horizon, device, args.label, min_placed=args.min_placed,
                            drop_phases=args.drop_phase)
        val = EpisodeData(args.val_data, base, cfg.horizon, device, args.label, train.proprio_stats,
                          args.min_placed, args.drop_phase)
        sizes = dict(train_episodes=train.episodes, val_episodes=val.episodes,
                     train_dropped_frames=train.dropped_frames, val_dropped_frames=val.dropped_frames)
    else:
        train = CacheData(args.cache, args.latents, 'train', cfg.context, cfg.horizon, device, args.max_sigma)
        val = CacheData(args.cache, args.latents, 'val', cfg.context, cfg.horizon, device, args.max_sigma)
        sizes = {}
    if args.proprio:
        cfg.proprio_dim = train.proprio.size(1)
        base.update(proprio_mean=train.proprio_stats['mean'], proprio_std=train.proprio_stats['std'])
    if args.command:
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0)
        memory = from_env(env)
        env.close()
        # a checkpoint that already reads the command change keeps its normalization
        if base.get('extra_input') != 'command':
            change = command_inputs(train.files, False, memory, train.keep)
            cfg.proprio_dim = change.shape[1]
            base.update(extra_input='command', command_mean=change.mean(0).tolist(),
                        command_std=np.maximum(change.std(0), 1e-3).tolist())
        cstats = dict(mean=base['command_mean'], std=base['command_std'])
        use_command(train, train.files, False, memory, cstats, train.keep)
        use_command(val, val.files, False, memory, cstats, val.keep)
    extra = args.proprio or args.command
    model = DFPolicy(cfg).to(device)
    if not args.scratch:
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
                init=str(args.init), init_step=None if args.scratch else base.get('step'), train_anchors=len(train.anchors),
                val_anchors=len(val.anchors), parameters=sum(prm.numel() for prm in model.parameters()), **sizes)
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    val_gen.manual_seed(1234)
    start = dict(step=0, eval=evaluate(ema, val, val_gen, extra))
    val_gen.manual_seed(1234)
    start['eval_train'] = evaluate(ema, train, val_gen, extra)
    print(json.dumps(dict(stage='start', train_anchors=len(train.anchors), val_anchors=len(val.anchors), **sizes,
                          parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, proprio = train.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, proprio if extra else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            # from scratch the EMA warms up as in train_policy.py
            decay = min(args.ema, (1+step)/(10+step)) if args.scratch else args.ema
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-decay)
        running.append((loss.item(), grad))
        if step % 100 == 0 or step == args.steps:
            loss_avg, grad_avg = [sum(v)/len(v) for v in zip(*running)]
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                val_gen.manual_seed(1234)
                row['eval'] = evaluate(ema, val, val_gen, extra)
                # same metrics on a fixed batch of the training set, for an overfitting check on equal terms
                val_gen.manual_seed(1234)
                row['eval_train'] = evaluate(ema, train, val_gen, extra)
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
