"""Fine-tune a diffusion-forcing policy on scripted demonstrations mixed with DAgger data (single GPU).

The DAgger counterpart of finetune_policy.py, which stays the entry point for fine-tuning without DAgger data.
Optimizer, schedule, EMA, checkpoints and the evaluation metrics are the same as there. The policy keeps the inputs
of --init: image latents, and the proprioception of the frame when the checkpoint has that input (a policy of
finetune_policy.py --proprio), normalized with the checkpoint's statistics. With --proprio the proprioception input
is added to an image-only --init, as in finetune_policy.py: its embedding starts at zero, so the policy starts as
--init, and it is normalized with the statistics of --data.

With --command the added input is instead the agent's memory of its own commands: the change of the commanded
targets since the start of the episode, replayed from the executed actions (assignment/training/data/command_memory.py,
25 dims). It is the input an agent may use at test time, which reads only the camera frames (Experiment 1.2); the
policy is evaluated with assignment/training/planning/command_agent.py. It goes through the same embedding as the
proprioception (PolicyConfig.proprio_dim); the checkpoint's info records extra_input='command' and its statistics
command_mean, command_std. An --init with that input keeps it.

  --data DIR --val-data DIR     scripted demonstrations of assignment.training.data.collect_script
  --dagger DIR [DIR ...]        frames labelled by assignment.training.data.collect_dagger
  --dagger-fraction F [F ...]   fraction of every batch drawn from each --dagger directory (one value per
                                directory); the rest of the batch comes from --data
  --dagger-val DIR [DIR ...]    held-out DAgger data of validation scenes, only evaluated

Every --eval-every steps the EMA weights are evaluated on a fixed batch of four sets: 'eval' and 'eval_train'
(scripted demonstrations, validation and training, as in finetune_policy.py), 'eval_dagger' (--dagger-val) and
'eval_dagger_train' (the --dagger directories pooled). eval_dagger is the loss on states the student reached
itself that were not trained on: when it rises while eval_dagger_train still falls, the DAgger frames are being
memorized.

  python -m assignment.training.training.finetune_dagger --init outputs/train/ft-script/policy.pt \
      --out outputs/train/dagger-r1 --data dataset/script-demos-self-collected/train \
      --val-data dataset/script-demos-self-collected/val --dagger dataset/dagger-self-collected/round1/train \
      --dagger-fraction 0.5 --dagger-val dataset/dagger-self-collected/round1/val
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

from assignment.training.data.command_memory import from_env
from assignment.training.training.finetune_policy import EpisodeData, command_inputs, evaluate, use_command
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy


class DaggerData:
    """GPU-resident labelled frames of collect_dagger.py from one or more directories; sample() as EpisodeData.

    Every frame has its own `horizon` target blocks and mask (sample_labels, sample_mask). The proprioception is
    z-scored with `proprio_stats` (mean, std), those of the scripted demonstrations.
    """

    def __init__(self, roots, info, horizon, device, proprio_stats):
        files = sorted(f for root in roots for f in Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {roots}')
        z, actions, mask, proprio = [], [], [], []
        for f in files:
            with np.load(f) as d:
                z.append(d['latents'][d['sample_frame']])
                actions.append(d['sample_labels'])
                mask.append(d['sample_mask'])
                proprio.append(d['proprio'][d['sample_frame']])
        actions = np.concatenate(actions)
        if actions.shape[1] != horizon:
            raise ValueError(f'{roots}: labels of {actions.shape[1]} blocks, the policy has {horizon}')
        self.episodes, self.device = len(files), device
        self.z_mean = torch.tensor(info['z_mean'], dtype=torch.float32, device=device)
        self.z_std = torch.tensor(info['z_std'], dtype=torch.float32, device=device)
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        self.z = torch.from_numpy(np.concatenate(z)).to(device)
        self.actions = torch.from_numpy((actions-a_mean)/a_std).to(device, amp_dtype())
        self.mask = torch.from_numpy(np.concatenate(mask)).to(device)
        self.proprio = torch.from_numpy((np.concatenate(proprio)-np.asarray(proprio_stats['mean'], np.float32))
                                        / np.asarray(proprio_stats['std'], np.float32)).to(device)

    def sample(self, generator, batch):
        g = torch.randint(len(self.z), (batch,), device=self.device, generator=generator)
        z = (self.z[g].float()-self.z_mean)/self.z_std
        return z[:, None], self.actions[g].float(), self.mask[g], self.proprio[g]


def episode_files(roots):
    files = sorted(f for root in roots for f in Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {roots}')
    return files


class Mixture:
    """Batches with a fixed fraction from each of `extra`; the rest comes from `base`."""

    def __init__(self, base, extra, fractions):
        self.sources, self.fractions = [base, *extra], fractions

    def sample(self, generator, batch):
        counts = [round(batch*f) for f in self.fractions]
        parts = [d.sample(generator, n) for d, n in zip(self.sources, [batch-sum(counts), *counts])]
        return tuple(torch.cat(x) for x in zip(*parts))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Policy checkpoint to start from; its inputs are kept')
    p.add_argument('--proprio', action='store_true', help='Add the proprioception input to an image-only --init')
    p.add_argument('--command', action='store_true',
                   help='Add the command-change input (command_memory.py) to an image-only --init')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, required=True, help='Scripted demonstrations (validation)')
    p.add_argument('--dagger', type=Path, nargs='+', required=True, help='DAgger data of collect_dagger.py')
    p.add_argument('--dagger-fraction', type=float, nargs='+', required=True,
                   help='Fraction of every batch drawn from each --dagger directory')
    p.add_argument('--dagger-val', type=Path, nargs='+', required=True, help='Held-out DAgger data, only evaluated')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if len(args.dagger_fraction) != len(args.dagger) or sum(args.dagger_fraction) > 1:
        raise SystemExit('give one --dagger-fraction per --dagger directory, summing to at most 1')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if args.proprio and args.command:
        raise SystemExit('give --proprio or --command, not both')
    if (args.proprio or args.command) and cfg.proprio_dim:
        raise SystemExit(f'{args.init} already has an extra input; drop --proprio/--command')
    command = args.command or base.get('extra_input') == 'command'
    # without statistics of its own (image-only --init) EpisodeData z-scores the proprioception with those of --data
    stats = dict(mean=base['proprio_mean'], std=base['proprio_std']) if cfg.proprio_dim and not command else None
    train = EpisodeData(args.data, base, cfg.horizon, device, proprio_stats=stats)
    stats = train.proprio_stats
    if args.proprio:
        cfg.proprio_dim = train.proprio.size(1)
        base.update(proprio_mean=stats['mean'], proprio_std=stats['std'])
    rounds = [DaggerData([d], base, cfg.horizon, device, stats) for d in args.dagger]
    # the same metrics on a fixed batch of each set
    evals = dict(eval=EpisodeData(args.val_data, base, cfg.horizon, device, proprio_stats=stats),
                 eval_dagger=DaggerData(args.dagger_val, base, cfg.horizon, device, stats),
                 eval_dagger_train=DaggerData(args.dagger, base, cfg.horizon, device, stats))
    if command:
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0)
        memory = from_env(env)
        env.close()
        if args.command:
            change = command_inputs(episode_files([args.data]), False, memory)
            cfg.proprio_dim = change.shape[1]
            base.update(extra_input='command', command_mean=change.mean(0).tolist(),
                        command_std=np.maximum(change.std(0), 1e-3).tolist())
        cstats = dict(mean=base['command_mean'], std=base['command_std'])
        use_command(train, episode_files([args.data]), False, memory, cstats)
        use_command(evals['eval'], episode_files([args.val_data]), False, memory, cstats)
        for r, d in zip(rounds, args.dagger):
            use_command(r, episode_files([d]), True, memory, cstats)
        use_command(evals['eval_dagger'], episode_files(args.dagger_val), True, memory, cstats)
        use_command(evals['eval_dagger_train'], episode_files(args.dagger), True, memory, cstats)
    use_proprio = cfg.proprio_dim > 0
    evals = dict(eval=evals['eval'], eval_train=train, eval_dagger=evals['eval_dagger'],
                 eval_dagger_train=evals['eval_dagger_train'])
    batches = Mixture(train, rounds, args.dagger_fraction)
    sizes = dict(train_episodes=train.episodes, train_anchors=len(train.anchors),
                 val_episodes=evals['eval'].episodes, val_anchors=len(evals['eval'].anchors),
                 dagger_episodes=[r.episodes for r in rounds], dagger_frames=[len(r.z) for r in rounds],
                 dagger_val_episodes=evals['eval_dagger'].episodes, dagger_val_frames=len(evals['eval_dagger'].z))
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
            out[name] = evaluate(ema, data, val_gen, use_proprio)
        return out

    start = dict(step=0, **evaluate_all())
    print(json.dumps(dict(stage='start', **sizes, parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, proprio = batches.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, proprio if use_proprio else None)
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
