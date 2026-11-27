"""Train the residual of the residual expert with PPO, on the student's state distribution.

The expert is the frozen privileged teacher plus a residual on all 25 action values
(assignment/training/data/residual_expert.py). Every training episode starts at a state that a closed-loop run of
the student went through while its hand came down on a box (student_starts.py), and from there the expert acts:
the student provides the start states, the expert's own rollouts are the training data. --stage lift trains up to
a stable lift (GraspEnv), --stage place up to the box standing in the tower (PlaceEnv; give it the carry weight,
--shaping 2 1 5 2; --success-bonus is its reward for a success; --init continues the first
stage's residual). The log of --stage place also has `lift`, the share of episodes with a stable lift, and
`carrying`, the share that end with a box still lifted.

--workers processes each run one GraspEnv on the CPU and sample --steps-per-worker control steps per iteration
with the current residual; the update runs on --device. A time-limit truncation bootstraps from the value of the
state it ends in.

Every --eval-every iterations the mean action of the residual (no sampling noise) is run from a fixed set of
start states of --val-starts (states of scenes that are not trained on): --eval-episodes of them for each number
of boxes in the tower, or all there are. Before training the same states are run with a zero residual, i.e. by
the teacher alone: `eval_teacher` in the first log line. `stages` in the log gives the success rate separately for
0, 1, 2 and 3 boxes in the tower at the start: the expert has to be reliable on all four boxes. `offsets` gives it
by the alignment error at the start (mm), with the median alignment error that is left when the grasp begins
(`grasp_offset`, mm): the teacher leaves the error as it is and fails when it is large.

Outputs in --out: train-log.jsonl (one line per iteration), iter-<n>.pt every --save-every iterations and
policy.pt at the end (residual_expert.load_residual). --init continues from one of them.

To stop a run, stop the main process by its pid and then the eight worker processes (its children): they do not
stop by themselves until they have finished the rollout they are in.

  python -m assignment.training.training.train_residual \\
      --starts dataset/student-starts-self-collected/bl-dagger-proprio-10k/train \\
      --val-starts dataset/student-starts-self-collected/bl-dagger-proprio-10k/val \\
      --out outputs/train/residual-teacher/lift
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch


def work(conn, starts, val_starts, teacher, seed, stage, env_kwargs, net_kwargs):
    """One worker: a training env and an evaluation env; answers 'rollout' and 'eval' requests until 'close'."""
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    from assignment.training.data.residual_expert import ENVS, Residual
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env, val = ENVS[stage](starts, teacher, seed, **env_kwargs), ENVS[stage](val_starts, teacher, seed, **env_kwargs)
    net = Residual(**net_kwargs)
    obs, ret, length = env.reset(), 0., 0
    while True:
        cmd, arg = conn.recv()
        if cmd == 'close':
            env.close()
            val.close()
            return
        if arg['weights'] is not None:
            net.load_state_dict(arg['weights'])
        if cmd == 'rollout':
            n = arg['steps']
            out = dict(obs=np.zeros((n, len(obs)), np.float32), next_obs=np.zeros((n, len(obs)), np.float32),
                       action=np.zeros((n, 25), np.float32), logp=np.zeros(n, np.float32), reward=np.zeros(n, np.float32),
                       terminated=np.zeros(n, bool), truncated=np.zeros(n, bool), episodes=[])
            for i in range(n):
                with torch.no_grad():
                    dist = net.distribution(torch.from_numpy(obs)[None])
                    action = dist.sample()
                    out['logp'][i] = dist.log_prob(action).sum()
                out['obs'][i], out['action'][i] = obs, action[0].numpy()
                obs, out['reward'][i], out['terminated'][i], out['truncated'][i], info = env.step(out['action'][i])
                out['next_obs'][i] = obs
                ret, length = ret+out['reward'][i], length+1
                if out['terminated'][i] or out['truncated'][i]:
                    out['episodes'].append(dict(ret=float(ret), length=length, **info))
                    obs, ret, length = env.reset(), 0., 0
            conn.send(out)
        if cmd == 'eval':
            results = []
            for start in arg['starts']:
                o, total, done = val.reset(start), 0., False
                while not done:
                    with torch.no_grad():
                        action = np.zeros(25, np.float32) if arg['weights'] is None else net.actor(torch.from_numpy(o)[None])[0].numpy()
                    o, reward, terminated, truncated, info = val.step(action)
                    total, done = total+reward, terminated or truncated
                results.append(dict(ret=float(total), length=val.t, **info))
            conn.send(results)


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


OFFSETS_MM = (0, 10, 20, 30, 50)


def summary(rows):
    """Means over episodes; the success rate by the number of boxes in the tower at the start, and by the alignment
    error at the start with the median alignment error left when the grasp begins (None if no grasp began). With
    --stage place also `lift`, the share of episodes with a stable lift, and `carrying`, the share that end with a box lifted."""
    stages = {int(k): [r for r in rows if r['placed'] == k] for k in sorted({r['placed'] for r in rows})}
    offsets = {f'{a}-{b}': [r for r in rows if a <= r['offset']*1e3 < b] for a, b in zip(OFFSETS_MM[:-1], OFFSETS_MM[1:])}
    left = lambda part: [r['grasp_offset']*1e3 for r in part if not np.isnan(r['grasp_offset'])]
    return dict(episodes=len(rows), success=mean(rows, 'success'), ret=mean(rows, 'ret'), length=mean(rows, 'length'),
                grasp=mean(rows, 'grasp'), ground=mean(rows, 'ground'),
                **(dict(lift=mean(rows, 'lift'), carrying=mean(rows, 'lifted')) if 'lift' in rows[0] else {}),
                stages={k: dict(episodes=len(part), success=mean(part, 'success')) for k, part in stages.items()},
                offsets={k: dict(episodes=len(part), success=mean(part, 'success'),
                                 grasp_offset=float(np.median(left(part))) if left(part) else None)
                         for k, part in offsets.items() if part})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--starts', type=Path, required=True, help='Start states of the training scenes (student_starts.py)')
    p.add_argument('--val-starts', type=Path, required=True, help='Start states of held-out scenes, for evaluation only')
    p.add_argument('--teacher', default='checkpoints/bc/step-050000.pt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init', type=Path, help='Continue from this checkpoint (weights, optimizer, iteration)')
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--steps-per-worker', type=int, default=512)
    p.add_argument('--stage', choices=('lift', 'place'), default='lift', help='Train up to a stable lift, or up to the box in the tower')
    p.add_argument('--horizon', type=int, help='Longest episode in control steps; default: 150 for --stage lift, 400 for place')
    p.add_argument('--hold', type=int, default=20, help='Control steps a box has to stay lifted for a success')
    p.add_argument('--grasp-parts', type=int, default=5, help='Hand parts on a box for the full grasp level')
    p.add_argument('--shaping', type=float, nargs=4, default=(2., 1., 5., 0.), help='Weights of the reach, grasp, lift, carry levels')
    p.add_argument('--scale', type=float, nargs=2, default=(2/3, .2),
                   help='Residual step of the wrist values and of the finger values, as fractions of the action range')
    p.add_argument('--align-weight', type=float, default=20., help='Weight of the alignment term of the reward')
    p.add_argument('--success-bonus', type=float, default=2., help='--stage place: reward added at a success')
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--log-std', type=float, nargs=3, default=(-1.2, -2.6, -1.4),
                   help='Initial log standard deviation of the residual: horizontal wrist values, wrist height, finger '
                        'values (residual_expert.Residual)')
    p.add_argument('--reset-log-std', type=float, nargs=3,
                   help='With --init: replace the log standard deviations of the checkpoint (horizontal wrist values, '
                        'wrist height, finger values), to continue a run with other sampling noise')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=.995)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--minibatches', type=int, default=8)
    p.add_argument('--target-kl', type=float, default=.02, help='Stop the epochs of an iteration above 1.5 times this')
    p.add_argument('--eval-every', type=int, default=20)
    p.add_argument('--eval-episodes', type=int, default=120, help='Evaluation start states per number of boxes in the tower')
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.reset_log_std and not args.init:
        p.error('--reset-log-std needs --init')
    from assignment.training.data.residual_expert import HORIZONS, Residual, list_starts, save_residual
    if args.horizon is None:
        args.horizon = HORIZONS[args.stage]
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(horizon=args.horizon, hold=args.hold, grasp_parts=args.grasp_parts, shaping=tuple(args.shaping),
                      align_weight=args.align_weight, scale=tuple(args.scale), gamma=args.gamma)
    if args.stage == 'place':
        env_kwargs['success_bonus'] = args.success_bonus
    net_kwargs = dict(width=args.width, log_std=tuple(args.log_std))
    net = Residual(**net_kwargs).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    first = 0
    if args.init:
        blob = torch.load(args.init, map_location=args.device, weights_only=False)
        net.load_state_dict(blob['state_dict'])
        opt.load_state_dict(blob['info']['optimizer'])
        first = blob['info']['iteration']
        if args.reset_log_std:
            xy, z, fingers = args.reset_log_std
            with torch.no_grad():
                net.log_std.copy_(torch.tensor([xy, xy, z]+[fingers]*(len(net.log_std)-3)))
    held_out = []
    states = [(f, int(i), int(k)) for f, (_, keep, placed) in enumerate(list_starts(args.val_starts, args.horizon))
              for i, k in zip(keep, placed)]
    for stage in sorted({k for _, _, k in states}):
        part = [(f, i) for f, i, k in states if k == stage]
        held_out += [part[i] for i in np.unique(np.linspace(0, len(part)-1, args.eval_episodes).astype(int))]
    ctx = mp.get_context('spawn')
    pipes, procs = [], []
    for w in range(args.workers):
        here, there = ctx.Pipe()
        procs.append(ctx.Process(target=work, args=(there, str(args.starts), str(args.val_starts), args.teacher,
                                                    args.seed*1000+w+first, args.stage, env_kwargs, net_kwargs), daemon=True))
        procs[-1].start()
        pipes.append(here)

    def ask(cmd, args_of):
        for w, pipe in enumerate(pipes):
            pipe.send((cmd, args_of(w)))
        return [pipe.recv() for pipe in pipes]

    def weights():
        return {k: v.cpu() for k, v in net.state_dict().items()}

    def evaluate(w):
        return summary([r for part in ask('eval', lambda i: dict(weights=w, starts=held_out[i::args.workers])) for r in part])

    info = lambda it: dict(iteration=it, optimizer=opt.state_dict(), args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                           scale=tuple(args.scale), teacher=args.teacher, stage=args.stage)
    log = (args.out/'train-log.jsonl').open('a')
    start, steps = time.time(), first*args.workers*args.steps_per_worker
    for it in range(first, args.iterations+1):
        line = dict(iteration=it, steps=steps, minutes=round((time.time()-start)/60, 1))
        if it == first:
            line['eval_teacher'] = evaluate(None)
        if it % args.eval_every == 0 or it == args.iterations:
            line['eval'] = evaluate(weights())
        if it and it % args.save_every == 0:
            save_residual(args.out/f'iter-{it:06d}.pt', net, info(it))
        if it == args.iterations:
            save_residual(args.out/'policy.pt', net, info(it))
        if it < args.iterations:
            w = weights()
            parts = ask('rollout', lambda i: dict(weights=w, steps=args.steps_per_worker))
            steps += args.workers*args.steps_per_worker
            cat = lambda key: torch.from_numpy(np.concatenate([part[key] for part in parts])).to(args.device)
            obs, next_obs, action, logp, reward = (cat(k) for k in ('obs', 'next_obs', 'action', 'logp', 'reward'))
            terminated, truncated = cat('terminated').float(), cat('truncated').float()
            with torch.no_grad():
                value, next_value = net.critic(obs)[:, 0], net.critic(next_obs)[:, 0]
            delta = reward+args.gamma*next_value*(1-terminated)-value
            advantage, last, n = torch.zeros_like(delta), 0., args.steps_per_worker
            for t in reversed(range(n)):             # every worker's segment is in time order: step t of all workers at once
                rows = torch.arange(t, len(delta), n, device=delta.device)
                last = delta[rows]+args.gamma*args.lam*(1-terminated[rows])*(1-truncated[rows])*last
                advantage[rows] = last
            target = advantage+value
            stats = dict(kl=[], value_loss=[], clipped=[])
            for epoch in range(args.epochs):
                kl = 0.
                for rows in torch.randperm(len(obs), device=obs.device).chunk(args.minibatches):
                    dist = net.distribution(obs[rows])
                    ratio = (dist.log_prob(action[rows]).sum(-1)-logp[rows]).exp()
                    adv = (advantage[rows]-advantage[rows].mean())/(advantage[rows].std()+1e-8)
                    policy_loss = -torch.min(ratio*adv, ratio.clamp(1-args.clip, 1+args.clip)*adv).mean()
                    value_loss = (net.critic(obs[rows])[:, 0]-target[rows]).square().mean()
                    opt.zero_grad()
                    (policy_loss+.5*value_loss).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
                    opt.step()
                    with torch.no_grad():
                        kl = float(((ratio-1)-ratio.log()).mean())
                    stats['kl'].append(kl)
                    stats['value_loss'].append(float(value_loss.detach()))
                    stats['clipped'].append(float(((ratio-1).abs() > args.clip).float().mean()))
                if kl > 1.5*args.target_kl:
                    break
            episodes = [e for part in parts for e in part['episodes']]
            line.update(train=summary(episodes),
                        update=dict(epochs=epoch+1, kl=float(np.mean(stats['kl'])), value_loss=float(np.mean(stats['value_loss'])),
                                    clipped=float(np.mean(stats['clipped'])), std=float(net.log_std.exp().mean()),
                                    residual=float(action.clamp(-1, 1).abs().mean()),
                                    explained=float(1-(target-value).var()/target.var())))
        log.write(json.dumps(line)+'\n')
        log.flush()
        print(json.dumps(line), flush=True)
    for pipe in pipes:
        pipe.send(('close', None))
    for proc in procs:
        proc.join()


if __name__ == '__main__':
    main()
