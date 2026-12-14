"""Can the world model warn before the tower loses a box (plan 3.10, the safety check)? Offline, on evaluate.py
--record episodes.

Every episode is replayed with its recorded actions (the replay must reproduce the recorded object poses) and the
128 px frame of every block is encoded with the world model, as the agent encoded it. At every --stride-th decision
j the world model imagines --horizon blocks of the actions actually executed next (the best case: an agent would
imagine its own planned blocks), and the readout head (--heads, 'count') gives the expected official count there;
count_model.py gives the count read from the current latent. The check fires when the imagined count is lower than
the current one by more than --drop. Against the truth (the episode's recorded rows):
  losses    tower departures (outcomes.departures: a stable box leaves and does not come back) and tower drops
            (failure_kinds.py: a lifted box released over the tower that falls); for each, whether the check fired at
            some decision in the --horizon blocks before it, and how many blocks ahead the first time
  alarms    decisions where it fired; a false alarm when the official count does not fall within --horizon blocks
With --near-tower only the checks near the tower count, as the agent can tell from its estimator and its own
actions: a held box (place_valid) whose bottom is 0 to NEAR_Z above the tower top and within NEAR_XY of it, or no
held box with the commanded wrist below the start height and within NEAR_RELEASE horizontally of where it was at the
last decision that saw a held box (the last release, i.e. the tower); losses and drops count as caught only by
alarms of such checks. Reported for several --drop values. With --loss-thresholds the heads' 'loss' head (wm_readout.py --loss: the tower
loses a box or a box falls over within the horizon, read from the real latent of j with the imagined one) fires
instead when its probability is above each threshold; no count read from the present is needed.

  PYTHONPATH=.:scripts/test python scripts/test/gate_audit.py <record dir> --out outputs/primitive/gate-audit.json
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

WORLD_MODEL = 'checkpoints/jepa/smwm-c3/model.pt'
NEAR_Z, NEAR_XY, NEAR_RELEASE = .08, .06, .10
POLICY = 'outputs/train/best.pt'


def run(job):
    record, seed, heads_path, count_path, horizon, stride, use_loss, near_tower = job
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import departures, stable_members
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.training import count_model
    from assignment.training.training.jepa import load_model
    from assignment.training.training.policy import load_policy
    d = np.load(Path(record)/'episodes'/f'{seed}.npz')
    r = json.loads((Path(record)/'episodes'/f'{seed}.json').read_text())
    actions, pose_rec = d['actions'], d['truth_object_pose']
    encoder, _ = load_model(WORLD_MODEL, 'cuda')
    _, info = load_policy(POLICY, 'cpu')
    a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    lat = []
    for step in range(len(actions)):
        if step % STRIDE == 0:
            frame = torch.from_numpy(np.concatenate(list(env.env.render()), axis=1)).cuda()[None, None]
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                lat.append(encoder.encode(frame)[0, 0].float())
        env.step(actions[step])
        if not np.allclose(env.env.history[-1]['object_pose'], pose_rec[step+1], atol=1e-6):
            raise RuntimeError(f'{seed}: the replay leaves the recorded poses at control step {step+1}')
    env.close()
    z = torch.stack(lat)
    # An episode that ends early (all 4 placed) may end inside a block: its last block is padded with zeros.
    padded = np.zeros((len(lat)*STRIDE, actions.shape[1]), np.float32)
    padded[:len(actions)] = actions
    blocks = torch.from_numpy(((padded.reshape(len(lat), -1)-a_mean)/a_std).astype(np.float32)).cuda()
    ckpt = torch.load(heads_path, map_location='cpu', weights_only=False)
    if ckpt['horizon'] != horizon:
        raise ValueError(f'{heads_path} looks {ckpt["horizon"]} blocks ahead, not {horizon}')
    h = ckpt['heads']['count']
    net, hm, hs = h['net'].cuda().eval(), torch.from_numpy(h['mean']).float().cuda(), torch.from_numpy(h['std']).float().cuda()
    cm, cmean, cstd = count_model.load(count_path, 'cuda')
    ctx = encoder.cfg.context
    js = np.arange(ctx-1, len(lat)-horizon, stride)
    emb = torch.stack([z[j-ctx+1:j+1] for j in js])
    acts = torch.stack([blocks[j-ctx+1:j+horizon] for j in js])
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        pred = encoder.rollout(emb, encoder.action_encoder(acts), horizon)[:, -1].float()
        p = net((pred-hm)/hs).softmax(-1).float()
        future = (p*torch.arange(p.shape[1], device=p.device)).sum(-1).cpu().numpy()
        now = cm(((z[js]-torch.from_numpy(cmean).cuda())/torch.from_numpy(cstd).cuda()).float()).argmax(-1).cpu().numpy()
        loss = None
        if use_loss:
            lh = ckpt['heads']['loss']
            x = torch.cat([z[js], pred], 1)
            loss = lh['net'].cuda().eval()((x-torch.from_numpy(lh['mean']).float().cuda())/torch.from_numpy(lh['std']).float().cuda()
                                           ).softmax(-1)[:, 1].float().cpu().numpy().tolist()
    placed = np.concatenate([[0], d['placed']])
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    stable = stable_members(r, truth)
    losses = [x['step'] for x in departures(r, truth, stable) if not x['withdrawal'] and not x['came_back']]
    drops = [e['step'] for e in r['events'] if e['event'] == 'drop'
             and (np.abs(pose_rec[e['step'], e['object'], :2]-np.array(r['goal_xy'])) <= r['goal_half_width']).all()
             and stable[e['step']].sum() >= 1]
    steps = STRIDE*js
    fut_true = placed[np.minimum(steps+STRIDE*horizon, len(placed)-1)]
    fall = np.array([placed[s:min(s+STRIDE*horizon, len(placed)-1)+1].min() < placed[s] for s in steps])
    from assignment.training.training.wm_readout import tower_series
    size, fallen = tower_series(Path(record)/'episodes'/f'{seed}.npz')
    last = len(size)-1
    tower_loss = np.array([(size[min(j+horizon, last)] < size[j]) or (fallen[min(j+horizon, last)] > fallen[j]) for j in js])
    near = np.ones(len(js), bool)
    if near_tower:
        v, targets = d['servo_variables'], d['proprio'][:, 50:53]
        fresh = np.ones(len(lat), bool)
        for s in d['stuck_steps']:
            fresh[s//STRIDE+1:s//STRIDE+8] = False
        dec_block = np.flatnonzero(fresh)[:len(v)]
        k_of = np.searchsorted(dec_block, np.arange(len(lat)), side='right')-1     # the decision that planned block j
        release, near_all = None, np.zeros(len(lat), bool)
        for j in range(len(lat)):
            k = k_of[j]
            if k < 0:
                continue
            w = targets[STRIDE*j]
            if v[k, 6] > 0:
                release = w[:2].copy()
                near_all[j] = 0 <= v[k, 5] < NEAR_Z and np.linalg.norm(v[k, 3:5]) < NEAR_XY
            else:
                near_all[j] = (release is not None and w[2] < targets[0, 2]
                               and np.linalg.norm(w[:2]-release) < NEAR_RELEASE)
        near = near_all[js]
    return dict(seed=seed, steps=steps.tolist(), now=now.tolist(), future=future.tolist(), loss=loss, count=placed[steps].tolist(),
                count_future=fut_true.tolist(), falls=fall.tolist(), tower_loss=tower_loss.tolist(), near=near.tolist(),
                losses=losses, drops=drops)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('record', type=Path)
    p.add_argument('--heads', default='outputs/train/wm-readout-h32/heads.pt')
    p.add_argument('--count-model', default='outputs/train/count-model/count_model.pt')
    p.add_argument('--horizon', type=int, default=32)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--drops', type=float, nargs='+', default=[.3, .5, .8])
    p.add_argument('--loss-thresholds', type=float, nargs='+', help='Use the loss head with these thresholds')
    p.add_argument('--near-tower', action='store_true', help='Only the checks near the tower (module docstring)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.planning.evaluate import init_worker
    from assignment.training.data.cache import STRIDE
    seeds = sorted(int(f.stem) for f in (args.record/'episodes').glob('*.npz'))
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(ctx.Value('i', 0), [0])) as pool:
        res = pool.map(run, [(str(args.record), s, args.heads, args.count_model, args.horizon, args.stride,
                              args.loss_thresholds is not None, args.near_tower) for s in seeds], chunksize=1)
    summary = {}
    rules = [(f'count drop {d}', lambda e, d=d: np.array(e['future']) < np.array(e['now'])-d) for d in args.drops]
    if args.loss_thresholds:
        rules += [(f'loss head p>{th}', lambda e, th=th: np.array(e['loss']) > th) for th in args.loss_thresholds]
    for name, rule in rules:
        caught = {'losses': [0, 0], 'drops': [0, 0]}
        lead = []
        alarms = false = false_loss = decisions = 0
        for e in res:
            near = np.array(e['near'])
            steps, fire = np.array(e['steps']), rule(e) & near
            decisions += int(near.sum())
            alarms += int(fire.sum())
            false += int((fire & ~np.array(e['falls'])).sum())
            false_loss += int((fire & ~np.array(e['tower_loss'])).sum())
            for kind in ('losses', 'drops'):
                for s in e[kind]:
                    w = fire & (steps < s) & (steps >= s-STRIDE*args.horizon)
                    caught[kind][1] += 1
                    if w.any():
                        caught[kind][0] += 1
                        lead.append((s-steps[w].min())/STRIDE)
        summary[name] = dict(decisions=decisions, alarm_rate=alarms/decisions,
                                  false_alarm_share=false/max(alarms, 1),
                                  false_alarm_share_no_tower_loss=false_loss/max(alarms, 1),
                                  departures_caught=f'{caught["losses"][0]}/{caught["losses"][1]}',
                                  tower_drops_caught=f'{caught["drops"][0]}/{caught["drops"][1]}',
                                  lead_blocks_median=float(np.median(lead)) if lead else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, episodes=res)))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
