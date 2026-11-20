"""Replay the baseline subgoal-advance rule offline on the episodes saved by diagnose_failures.py.

No simulation: the subgoal images are encoded again and the rule of GoalPlanningAgent.goal_index
is applied to the saved per-frame latents. Quantities (m is the 0-based subgoal index, t a frame):

  d[t, m]        ||z_t - g_m||^2
  gap[m]         ||g_m - g_{m-1}||^2, with g_{-1} the latent of the initial frame
  ratio[t, m]    d[t, m] / gap[m]; the rule advances m when ratio < tau
  ref_placed[m]  boxes placed in the scripted reference run at the step of subgoal m
                 (goals.npz: number of `steps` entries <= sub_steps[m])
  placed[t]      boxes placed in the episode at frame t (info['placed'] of the environment)

Writes <run>/subgoal_replay.json and prints one row per episode plus the pooled counts.
The run must have used the same precision as this script (fp32).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.training.jepa import load_model


def replay(episode, goal_frames, init_frame, sub_steps, stage_steps, encode, tau):
    z = episode['latents'].astype(np.float64)
    placed, logged = episode['placed'].astype(int), episode['goal_index'].astype(int)
    goals = encode(goal_frames)
    gap = np.square(goals-np.concatenate([encode(init_frame[None]), goals[:-1]])).sum(-1)
    ratio = np.square(z[:, None]-goals[None]).sum(-1)/gap[None]
    n = len(goals)
    ref_placed = np.array([(stage_steps[stage_steps >= 0] <= s).sum() for s in sub_steps])
    index, replayed = 0, []
    for t in range(len(z)):
        while index < n-1 and ratio[t, index] < tau:
            index += 1
        replayed.append(index)
    at = lambda t: int(placed[min(t*STRIDE, len(placed)-1)])  # noqa: E731
    advances = [dict(step=t*STRIDE, passed=int(logged[t-1]), to=int(logged[t]), placed=at(t),
                     ref_placed_passed=int(ref_placed[logged[t-1]]))
                for t in range(1, len(logged)) if logged[t] != logged[t-1]]
    last = int(logged[-1])
    since = advances[-1]['step']//STRIDE if advances else 0
    return dict(
        subgoals=n, replay_matches_log=float(np.mean(np.array(replayed) == logged)),
        gap=gap.round(2).tolist(), ref_placed=ref_placed.tolist(), min_ratio=ratio.min(0).round(3).tolist(),
        advances=advances, final_index=last, steps_on_final=(len(logged)-since)*STRIDE,
        min_ratio_on_final=float(ratio[since:, last].min()), placed_end=int(placed[-1]),
        ref_placed_final=int(ref_placed[last]),
        later_below_tau=int((ratio.min(0)[last+1:] < tau).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, default=Path('outputs/diagnosis/goal-c16'))
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--goals', default='dataset/goals/scripted-val300-every80/goals.npz')
    p.add_argument('--tau', type=float, default=.25)
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = load_model(args.world_model, device)

    @torch.no_grad()
    def encode(frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(device)[:, None]
        return model.encode(x)[:, 0].float().cpu().numpy().astype(np.float64)

    out = {}
    with np.load(args.goals) as g:
        row = {s: i for i, s in enumerate(g['seeds'].tolist())}
        for path in sorted((args.run/'episodes').glob('*.npz')):
            seed, i = int(path.stem), row[int(path.stem)]
            n = int(g['sub_count'][i])
            meta = json.loads(path.with_suffix('.json').read_text())
            with np.load(path) as episode:
                out[seed] = dict(max_placed=meta['max_placed'], stage_steps=meta['stage_steps'],
                                 **replay(episode, g['sub_frames'][i, :n], g['init_frames'][i],
                                          g['sub_steps'][i, :n], g['steps'][i], encode, args.tau))
    (args.run/'subgoal_replay.json').write_text(json.dumps(out, indent=1))

    print('| 场景 | 峰值 | 放置步 | 结束时子目标 | 停留步数 | 停留期间最小 d/gap | 参考已放置 / 实际 | 靠后子目标曾达标 |')
    print('|---|---|---|---|---|---|---|---|')
    for seed, r in out.items():
        print(f"| {seed} | {r['max_placed']} | {', '.join(map(str, r['stage_steps'])) or '—'} | "
              f"{r['final_index']+1} / {r['subgoals']} | {r['steps_on_final']} | {r['min_ratio_on_final']:.2f} | "
              f"{r['ref_placed_final']} / {r['placed_end']} | {r['later_below_tau']} |")
    runs = list(out.values())
    adv = [a for r in runs for a in r['advances']]
    stay = [r['steps_on_final'] for r in runs]
    print(json.dumps(dict(
        episodes=len(runs), replay_matches_log=min(r['replay_matches_log'] for r in runs),
        reached_last_subgoal=sum(r['final_index'] == r['subgoals']-1 for r in runs),
        steps_on_final=dict(median=float(np.median(stay)), mean=float(np.mean(stay)), min=min(stay), max=max(stay)),
        advances=len(adv), advances_skipping=sum(a['to']-a['passed'] > 1 for a in adv),
        passed_shows_more_placed=sum(a['ref_placed_passed'] > a['placed'] for a in adv),
        passed_shows_fewer_placed=sum(a['ref_placed_passed'] < a['placed'] for a in adv),
        passed_shows_equal_placed=sum(a['ref_placed_passed'] == a['placed'] for a in adv),
        later_below_tau=dict(min=min(r['later_below_tau'] for r in runs), max=max(r['later_below_tau'] for r in runs)),
        gap_median_final=float(np.median([r['gap'][r['final_index']] for r in runs])),
        gap_median_all=float(np.median([x for r in runs for x in r['gap'][:-1]]))), indent=1))
    for seed, r in out.items():
        more = [a for a in r['advances'] if a['ref_placed_passed'] != a['placed']]
        if more:
            print(seed, [(a['step'], a['passed']+1, a['ref_placed_passed'], a['placed']) for a in more])


if __name__ == '__main__':
    main()
