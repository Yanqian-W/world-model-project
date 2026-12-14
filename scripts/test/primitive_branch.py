"""Do grasp-primitive candidates differ in their true outcome, and does the world model rank them (plan 3.10, step 2)?

From evaluate.py --record episodes of the servo agent (they hold the executed actions), the episode is replayed and
the same servo agent (--config) is stepped along with the recorded actions as its own (its memory, latents and blocks
follow what was executed). At the decisions that start a descent on a box (servo_opened: where the finger reset
fires; the hand is still high, where the estimator is accurate), at most --per-episode of them, the candidates are
built from the policy's chunk at that frame (noise 0, its first --horizon blocks):
  policy      the chunk as it is
  offset θ    the first MOVE blocks' horizontal wrist actions move the wrist to the estimated grasp pose plus θ (at
              most STEP_M per control step), the later blocks' horizontal actions are 0 (the policy hardly moves
              sideways while it comes down); height and fingers are the policy's. θ: 0 and 8 directions at --radius.
--phase place (the place primitive): the states are the first decision of each carry at which the estimator sees the
held box less than PLACE_Z above the tower top; the candidates are the policy's chunk, the relative shifts (--relative)
and waits: every action 0 for w blocks (w in WAITS), then the chunk's first blocks; the outcome is the official count
at the end and the head is 'count' (its expectation).

With --horizon above the policy's chunk (16 blocks), every candidate is chained: the world model imagines its 16
blocks, the policy samples (noise 0) another chunk from the imagined latent, with the alignment input the decision's
estimate moved by the wrist's own commanded horizontal change, and the candidate goes on with that chunk up to
--horizon blocks; the simulator executes the same chained blocks.

Each candidate is executed open-loop in the simulator from the saved state (sim_branch.branch) and also imagined by
the world model from the last C real latents and the executed blocks; the readout head (--heads, its 'held' head,
--horizon blocks) scores the imagined latent. Reported: the share of states whose candidates differ in the true
outcome (a box held at the end), and, where they differ, how often the world model's top candidate is held, against
the policy's chunk, against offset 0 and against the best possible.

  PYTHONPATH=.:scripts/test python scripts/test/primitive_branch.py <record dir> --config '<the agent JSON>' \\
      --heads outputs/train/wm-readout-h16/heads.pt --out outputs/primitive/grasp-branch.json
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

MOVE, STEP_M = 3, .01
PLACE_Z, WAITS = .03, (2, 4)
POLICY = 'outputs/train/best.pt'
WORLD_MODEL = 'checkpoints/jepa/smwm-c3/model.pt'


RELATIVE_MOVE = 2


def offsets(radius, relative=False):
    """0 and 8 directions at radius; with relative also 8 directions at twice the radius."""
    a = np.arange(8)*np.pi/4
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    return np.concatenate([[[0., 0.]], radius*ring]+([2*radius*ring] if relative else []))


def chain(agent, cands, v, latents, blocks, z, past, a_mean_t, a_std_t, stage, horizon):
    """Each candidate (stage blocks, raw) continued with the policy's chunk sampled at its imagined latent (module
    docstring), up to horizon blocks."""
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.training.finetune_align import align_features
    k = len(cands)
    acts = (torch.from_numpy(np.stack(cands).reshape(k, stage, -1)).float().cuda()-a_mean_t.float())/a_std_t.float()
    hist = torch.stack(blocks[-past:])[None].expand(k, -1, -1)
    frames = torch.stack(latents[-past:]+[z])[None].expand(k, -1, -1)
    with torch.no_grad(), agent._autocast():
        mid = agent.encoder.rollout(frames, agent.encoder.action_encoder(torch.cat([hist, acts], 1)), stage)[:, -1].float()
    moved = np.stack(cands)[..., :2].sum((1, 2))*agent.memory.scale[:2]          # commanded horizontal change (m)
    align = np.concatenate([np.asarray(v[0:2])+moved*v[2], np.full((k, 1), v[2])], 1)
    ctx = ((mid-agent.z_mean)/agent.z_std)[:, None]
    with torch.no_grad():
        more = agent.policy.sample(ctx, agent.generate, agent.n_steps, agent.lag, agent.generator,
                                   proprio=align_features(torch.from_numpy(align).float().cuda()), noise=0.)[:, :horizon-stage]
    raw = (more*a_std_t+a_mean_t).clamp(-1, 1).reshape(k, horizon-stage, STRIDE, -1).cpu().numpy().astype(np.float64)
    return [np.concatenate([c, r]) for c, r in zip(cands, raw)]


def run(job):
    record, seed, config, heads_path, horizon, per_episode, radius, after, relative, phase = job
    import torch
    import sim_branch
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent
    d = np.load(Path(record)/'episodes'/f'{seed}.npz')
    actions = d['actions']
    truth_pose = d['truth_object_pose']
    targets = set()
    # decision index -> control step, as the agent decided (no decision inside a stuck chunk of 8 blocks)
    fresh = np.ones((len(actions)+STRIDE-1)//STRIDE, bool)
    for s in d['stuck_steps']:
        fresh[s//STRIDE+1:s//STRIDE+8] = False
    dec = STRIDE*np.flatnonzero(fresh)
    if phase == 'grasp':
        picks = [k+after for k in d['servo_opened'][:per_episode]]
    else:
        v = d['servo_variables']
        near = (v[:, 6] > 0) & (v[:, 5] > -.01) & (v[:, 5] < PLACE_Z)
        picks = [k for k in np.flatnonzero(near) if k == 0 or not near[k-1]][:per_episode]
    for k in picks:
        if k < len(dec):
            targets.add(int(dec[k]))
    if not targets:
        return []
    agent = make_agent('servo', POLICY, WORLD_MODEL, config)
    agent.reset(seed)
    ckpt = torch.load(heads_path, map_location='cpu', weights_only=False)
    if ckpt['horizon'] != horizon:
        raise ValueError(f'{heads_path} looks {ckpt["horizon"]} blocks ahead, not {horizon}')
    h = ckpt['heads']['held' if phase == 'grasp' else 'count']
    net, mean, std = h['net'].cuda().eval(), torch.from_numpy(h['mean']).float().cuda(), torch.from_numpy(h['std']).float().cuda()
    a_mean_t, a_std_t = torch.from_numpy(agent.a_mean).cuda(), torch.from_numpy(agent.a_std).cuda()
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    sim_branch.init(seed, 1795)
    past = agent.encoder.cfg.context-1
    latents, blocks, out = [], [], []
    for step in range(max(targets)+1):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            agent.step(frame)
            rec = actions[step:step+STRIDE]
            agent.executed = rec
            if agent.stuck_memory is not None:
                agent.pending = rec
            z = agent.history[-1]*agent.z_std+agent.z_mean
            if step in targets:
                v = agent.decision
                ctx = torch.stack([agent.history[0]]*(agent.policy.cfg.context-len(agent.history))+agent.history)[None]
                with torch.no_grad():
                    from assignment.training.training.finetune_align import align_features
                    extra = align_features(torch.from_numpy(v[None, 0:3]).float().cuda())
                    stage = min(horizon, agent.generate)
                chunk = agent.policy.sample(ctx, agent.generate, agent.n_steps, agent.lag, agent.generator,
                                                proprio=extra, noise=0.)[0][:stage]
                raw = (chunk*a_std_t+a_mean_t).clamp(-1, 1).reshape(stage, STRIDE, -1).cpu().numpy().astype(np.float64)
                cands = [raw.copy()]
                for th in offsets(radius, relative):
                    c = raw.copy()
                    if relative:
                        # The policy's own actions plus a shift of θ spread over the first RELATIVE_MOVE blocks.
                        add = np.zeros((stage*STRIDE, 2))
                        add[:RELATIVE_MOVE*STRIDE] = th/(RELATIVE_MOVE*STRIDE)/agent.memory.scale[:2]
                        c[..., :2] = np.clip(c[..., :2]+add.reshape(stage, STRIDE, 2), -1, 1)
                    else:
                        remaining = -np.asarray(v[0:2], np.float64)+th
                        xy = np.zeros((stage*STRIDE, 2))
                        for t in range(MOVE*STRIDE):
                            dd = np.clip(remaining, -STEP_M, STEP_M)
                            xy[t], remaining = dd/agent.memory.scale[:2], remaining-dd
                        c[..., :2] = xy.reshape(stage, STRIDE, 2)
                    cands.append(c)
                if phase == 'place':
                    for w in WAITS:
                        c = np.zeros_like(raw)
                        c[w:] = raw[:stage-w]
                        cands.append(c)
                if horizon > stage:
                    cands = chain(agent, cands, v, latents, blocks, z, past, a_mean_t, a_std_t, stage, horizon)
                snap = sim_branch.snapshot(env.env)
                runs = [sim_branch.branch((snap, c.reshape(-1, c.shape[-1]))) for c in cands]
                held = [float(b['lifted'][-1]) if phase == 'grasp' else float(b['count'][-1]) for b in runs]
                acts = torch.from_numpy(np.stack(cands).reshape(len(cands), horizon, -1)).float().cuda()
                assert past and len(latents) >= past
                acts = ((acts-a_mean_t.float())/a_std_t.float())
                if past and len(latents) >= past:
                    hist = torch.stack(blocks[-past:])[None].expand(len(cands), -1, -1)
                    frames = torch.stack(latents[-past:]+[z])[None].expand(len(cands), -1, -1)
                    acts = torch.cat([hist, acts], 1)
                    with torch.no_grad(), agent._autocast():
                        pred = agent.encoder.rollout(frames, agent.encoder.action_encoder(acts), horizon)[:, -1].float()
                        prob = net((pred-mean)/std).softmax(-1).float()
                        score = (prob[:, 1] if phase == 'grasp' else
                                 (prob*torch.arange(prob.shape[1], device=prob.device)).sum(-1)).cpu().numpy()
                    out.append(dict(seed=seed, step=step, held=held, score=score.tolist(),
                                    estimate_mm=(np.asarray(v[0:2])*1000).round(1).tolist()))
            latents.append(z)
            blocks.append(torch.from_numpy((actions[step:step+STRIDE].reshape(-1)-agent.a_mean)/agent.a_std).float().cuda())
        env.step(actions[step])
    env.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('record', type=Path)
    p.add_argument('--config', required=True)
    p.add_argument('--heads', default='outputs/train/wm-readout-h16/heads.pt')
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--per-episode', type=int, default=2)
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--radius', type=float, default=.01)
    p.add_argument('--phase', choices=('grasp', 'place'), default='grasp')
    p.add_argument('--after', type=int, default=0, help='Plan this many decisions after the descent starts')
    p.add_argument('--relative', action='store_true',
                   help='Offsets shift the policy\'s own horizontal actions (over RELATIVE_MOVE blocks) instead of moving to the estimate')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.planning.evaluate import init_worker
    seeds = sorted(int(f.stem) for f in (args.record/'episodes').glob('*.npz'))[:args.episodes]
    config = json.loads(args.config)
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(ctx.Value('i', 0), [0])) as pool:
        res = [r for rs in pool.map(run, [(str(args.record), s, config, args.heads, args.horizon, args.per_episode,
                                           args.radius, args.after, args.relative, args.phase) for s in seeds],
                                 chunksize=1)
               for r in rs]
    held = np.array([r['held'] for r in res], float)      # the outcome: held (grasp) or the official count (place)
    score = np.array([r['score'] for r in res])
    differ = held.max(1) > held.min(1)
    top = score.argmax(1)
    pick = held[np.arange(len(held)), top]
    best_pick = pick == held.max(1)
    summary = dict(phase=args.phase, states=len(res), candidates=held.shape[1], differ=float(differ.mean()),
                   outcome_policy=float(held[:, 0].mean()), outcome_offset0=float(held[:, 1].mean()),
                   outcome_wm_top=float(pick.mean()), outcome_best=float(held.max(1).mean()),
                   where_differ=dict(states=int(differ.sum()), policy=float(held[differ, 0].mean()),
                                     wm_top=float(pick[differ].mean()), best=float(held[differ].max(1).mean()),
                                     wm_top_is_best=float(best_pick[differ].mean()),
                                     policy_is_best=float((held[differ, 0] == held[differ].max(1)).mean())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, states=res), indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
