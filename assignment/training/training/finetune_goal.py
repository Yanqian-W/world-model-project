"""Fine-tune an image-only policy with a subgoal input (Experiments 3.5, 3.6; single GPU).

Data and training as finetune_self.py (scripted demonstrations, with --self mixed with the kept segments of the agent's own
rollouts); the policy gets one extra input, goal_model.subgoal_features of the generator's subgoals for the frame's
scene (--mode k: the subgoal of the placed count; --mode all: all four), through DFPolicy's extra-input embedding,
which starts at zero, so training starts from the behaviour of --init.

The subgoals of a training frame come from a generator that has not seen its scene (cross-fitting): --goal-folds
names goal_model.py checkpoints trained with --folds N --holdout i, and a frame of scene seed s gets the subgoals of
the one with holdout s % N. In mode k the placed count is the true one: the demonstrations' per-frame placed count,
and for a rollout frame the official count after the control step before it. At test time
(assignment/training/planning/subgoal_agent.py) the subgoals come from --goal-model (trained on all scenes but the
evaluation ones) and, in mode k, the count from --count-model (count_model.py); both paths are kept in the
checkpoint's info (extra_input='subgoal').

  python -m assignment.training.training.finetune_goal --init outputs/train/self-r1/policy.pt \\
      --out outputs/train/goal-k --mode k --data dataset/script-demos-slot-self-collected/train \\
      --val-data dataset/script-demos-slot-self-collected/val --min-placed 4 \\
      --self dataset/self-rollouts-self-collected/t1-stuck dataset/self-rollouts-self-collected/b-stuck \\
      --goal-model outputs/train/goal-model-self/goal_model.pt \\
      --goal-folds outputs/train/goal-model-self-fold0/goal_model.pt outputs/train/goal-model-self-fold1/goal_model.pt \\
      --count-model outputs/train/count-model/count_model.pt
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
from assignment.training.training.finetune_dagger import Mixture
from assignment.training.training.finetune_policy import EpisodeData, evaluate
from assignment.training.training.finetune_self import SegmentData
from assignment.training.training.goal_model import STAGES, load as load_goal, scene_goals, subgoal_features
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy


def demonstration_rows(data):
    """Per row of a loaded EpisodeData: (scene seeds, first latents, placed counts), in its order."""
    seeds, z0, count = [], [], []
    for f, keep in zip(data.files, data.keep):
        with np.load(f) as d:
            meta = json.loads(str(d['meta']))
            n = int(keep.sum())
            seeds.append(np.full(n, meta['scene_seed']))
            z0.append(np.repeat(d['latents'][:1].astype(np.float32), n, 0))
            count.append(d['placed'][keep].astype(np.int64))
    return np.concatenate(seeds), np.concatenate(z0), np.concatenate(count)


def segment_rows(roots, segments_name):
    """The same for the rows of SegmentData(roots, segments_name, ...), in its order."""
    seeds, z0, count = [], [], []
    for root in roots:
        report = json.loads((Path(root)/segments_name).read_text())
        by_seed = {}
        for s in report['segments']:
            by_seed.setdefault(s['seed'], []).append(s)
        for seed, segs in sorted(by_seed.items()):
            with np.load(Path(root)/'episodes'/f'{seed}.npz') as d:
                first, placed = d['latents'][0].astype(np.float32), d['placed']
            for s in segs:
                f = np.asarray(s['frames'])
                if not len(f):
                    continue
                seeds.append(np.full(len(f), seed))
                z0.append(np.repeat(first[None], len(f), 0))
                count.append(np.where(f > 0, placed[np.maximum(f*STRIDE-1, 0)], 0).astype(np.int64))
    return np.concatenate(seeds), np.concatenate(z0), np.concatenate(count)


@torch.no_grad()
def use_subgoals(data, rows, folds, mode, z_mean, z_std, chunk=65536):
    """Replace the extra input of a loaded EpisodeData or SegmentData by the cross-fitted subgoal features."""
    seeds, z0, count = rows
    if len(seeds) != len(data.z):
        raise ValueError(f'{len(seeds)} subgoal rows for {len(data.z)} frames')
    dev = data.z.device
    n = len(folds)
    out = []
    for i in range(0, len(seeds), chunk):
        s = seeds[i:i+chunk]
        zn = (data.z[i:i+chunk].float()-data.z_mean)/data.z_std
        first = torch.from_numpy((z0[i:i+chunk]-z_mean)/z_std).to(dev)
        goals = torch.empty(len(s), STAGES, zn.size(1), device=dev)
        for holdout, model in folds.items():
            pick = torch.from_numpy(s % n == holdout).to(dev)
            goals[pick] = scene_goals(model, first[pick])
        out.append(subgoal_features(goals, zn, mode, torch.from_numpy(count[i:i+chunk]).to(dev)).to(amp_dtype()))
    data.proprio = torch.cat(out)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Image-only policy checkpoint to start from')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('k', 'all'), required=True)
    p.add_argument('--data', type=Path, required=True, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, required=True, help='Scripted demonstrations (validation)')
    p.add_argument('--min-placed', type=int, default=0)
    p.add_argument('--self', dest='self_dirs', type=Path, nargs='+',
                   help='collect_rollouts.py outputs; without it only the demonstrations are used')
    p.add_argument('--segments', default='segments.json')
    p.add_argument('--self-fraction', type=float, default=.5)
    level = p.add_mutually_exclusive_group()
    level.add_argument('--level-weight', type=float, default=3.)
    level.add_argument('--balance-levels', action='store_true')
    p.add_argument('--goal-model', type=Path, required=True, help='goal_model.pt used at test time')
    p.add_argument('--goal-folds', type=Path, nargs='+', required=True, help='goal_model.pt of every holdout fold')
    p.add_argument('--count-model', type=Path, help='count_model.pt used at test time (--mode k)')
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
    if (args.mode == 'k') != (args.count_model is not None):
        raise SystemExit('--count-model is needed with --mode k and only then')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if cfg.proprio_dim:
        raise SystemExit(f'{args.init} has an extra input; finetune_goal.py starts from image-only policies')
    z_mean, z_std = np.asarray(base['z_mean'], np.float32), np.asarray(base['z_std'], np.float32)
    folds = {}
    for path in args.goal_folds:
        model, m_mean, m_std, (n, holdout) = load_goal(path, device, fold=True)
        if not (np.allclose(m_mean, z_mean) and np.allclose(m_std, z_std)):
            raise ValueError(f'{path} was trained with another latent normalization than --init')
        if n != len(args.goal_folds) or holdout in folds:
            raise ValueError(f'{path}: holdout {holdout} of {n} folds does not fit --goal-folds')
        folds[holdout] = model
    for path in [args.goal_model]+([args.count_model] if args.count_model else []):
        info = torch.load(path, map_location='cpu', weights_only=False)
        if not (np.allclose(info['z_mean'], z_mean) and np.allclose(info['z_std'], z_std)):
            raise ValueError(f'{path} was trained with another latent normalization than --init')
    train = EpisodeData(args.data, base, cfg.horizon, device, min_placed=args.min_placed)
    stats = train.proprio_stats
    val = EpisodeData(args.val_data, base, cfg.horizon, device, proprio_stats=stats, min_placed=args.min_placed)
    use_subgoals(train, demonstration_rows(train), folds, args.mode, z_mean, z_std)
    use_subgoals(val, demonstration_rows(val), folds, args.mode, z_mean, z_std)
    evals = dict(eval=val, eval_train=train)
    sizes = dict(train_episodes=train.episodes, train_anchors=len(train.anchors), val_episodes=val.episodes)
    batches = Mixture(train, [], [])
    if args.self_dirs:
        own = SegmentData(args.self_dirs, args.segments, base, cfg.horizon, device, stats,
                          None if args.balance_levels else args.level_weight)
        use_subgoals(own, segment_rows(args.self_dirs, args.segments), folds, args.mode, z_mean, z_std)
        evals['eval_self'] = own
        batches = Mixture(train, [own], [args.self_fraction])
        sizes.update(self_segments=own.segments, self_frames=len(own.z), self_frames_by_k=own.frames_by_k,
                     self_share_by_k=own.share_by_k)
    cfg.proprio_dim = train.proprio.size(1)
    base.update(extra_input='subgoal', subgoal_mode=args.mode, goal_model=str(args.goal_model),
                count_model=None if args.count_model is None else str(args.count_model))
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
