"""Select the placement segments of recorded rollouts (collect_rollouts.py) that are worth training on
(Experiment 3.4).

A segment runs from the control step at which the debounced goal-zone structure (outcomes.stable_members) first
holds k boxes (k = 0: the start of the episode) to the step at which it first holds k + 1, plus --tail control steps
of withdrawal. It is kept when all of these hold:
  one clean grasp   exactly one grasp attempt (outcomes.attempts) starts in it, and its outcome is placed
  closure           the largest finger closure from the start of that attempt to the lift is at least --min-closure
                    (finger targets projected on the scripted controller's open -> closed direction for the box,
                    scripted.box_grasps with the uniform grip of the slot-order demonstrations: 0 open, 1 closed)
  fast              without the tail and the cut stuck time (below) it lasts at most --max-steps[k] control steps:
                    by default 1.25 times the median steps the slot-order script takes to place box k + 1
                    (248, 333, 416, 448 on 1000 training demonstrations)
  tower kept        no box leaves the structure for good (outcomes.departures, not came back) during it or its tail
  full tower kept   for k = 3 only: the structure still holds 4 boxes at the last control step
When the agent decided to execute more blocks because its hand was stuck (stuck_steps), the stuck_window control
steps before that decision are cut out of the segment, so the policy learns to move on instead of waiting.

Training frames are the agent frames (one every STRIDE control steps) whose STRIDE actions were all executed and lie in
the segment and outside the cuts. Writes --out (JSON): the arguments, the count of segments that reached the next
tower size and of those kept by k, how many failed each condition, and the kept segments: scene seed, k, start and
end step, and the kept frame indices.

  python -m assignment.training.data.self_segments --rollouts dataset/self-rollouts-self-collected/t1-stuck \\
      --out dataset/self-rollouts-self-collected/t1-stuck/segments.json
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import STRIDE
from assignment.training.data.outcomes import attempts, departures, stable_members

STAGES = 4


def closure_until_lift(result, proprio, grasp, start, box):
    """Largest closure of the fingers' command targets from the attempt's start to its lift."""
    lift = next(e['step'] for e in result['events'] if e['object'] == box and e['step'] > start
                and e['event'] in ('lift', 'regrasp'))
    _, open_, closed = grasp
    direction = closed-open_
    return float(((proprio[start:lift+1, 53:]-open_)@direction/(direction@direction)).max())


def episode_segments(job):
    """(per-segment records of the episode, Counter of the failed conditions) for one rollout episode."""
    path, min_closure, max_steps, tail = job
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    result = json.loads(Path(path).read_text())
    with np.load(Path(path).with_suffix('.npz')) as d:
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        proprio, frames = d['proprio'], len(d['latents'])
        stuck = d['stuck_steps'].tolist() if 'stuck_steps' in d.files else []
    seed, steps = result['scene_seed'], result['steps']
    env = StackTaskEnv(TaskConfig(target_count=STAGES, horizon=steps, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    grasps = box_grasps(env.env, seed, full_grip=True)
    env.close()
    window = result['agent']['config'].get('stuck_window', 0)
    stable = stable_members(result, truth)
    size = stable[1:steps+1].sum(1)
    found = attempts(result)
    gone = [x['step'] for x in departures(result, truth, stable) if not x['came_back']]
    records, failed, start = [], Counter(), 0
    for k in range(STAGES):
        hit = np.flatnonzero(size >= k+1)
        if not len(hit) or hit[0]+1 <= start:
            break
        end = int(hit[0])+1
        stop = min(end+tail, steps)
        reasons = []
        inside = [a for a in found if start <= a[0] < end]
        if len(inside) != 1 or inside[0][2] != 'placed':
            reasons.append('one clean grasp')
        elif closure_until_lift(result, proprio, grasps[inside[0][1]], inside[0][0], inside[0][1]) < min_closure:
            reasons.append('closure')
        cuts = [(max(start, t-window), t) for t in stuck if start < t < end]
        if end-start-sum(hi-lo for lo, hi in cuts) > max_steps[k]:
            reasons.append('fast')
        if any(start <= t < stop for t in gone):
            reasons.append('tower kept')
        if k == STAGES-1 and stable[steps].sum() < STAGES:
            reasons.append('full tower kept')
        failed.update(reasons)
        keep = [f for f in range(-(-start//STRIDE), frames) if f*STRIDE+STRIDE <= stop
                and not any(lo <= f*STRIDE and f*STRIDE+STRIDE <= hi for lo, hi in cuts)]
        records.append(dict(seed=seed, k=k, start=start, end=end, kept=not reasons, frames=keep,
                            cut_steps=sum(hi-lo for lo, hi in cuts)))
        start = end
    return records, failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, required=True, help='Output directory of collect_rollouts.py')
    p.add_argument('--min-closure', type=float, default=.8)
    p.add_argument('--max-steps', type=int, nargs=STAGES, default=[310, 416, 520, 560],
                   help='Longest segment for k = 0..3, in control steps without the tail and the cut stuck time')
    p.add_argument('--tail', type=int, default=30)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.rollouts.glob('episodes/*.json'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.rollouts}')
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(episode_segments, [(str(f), args.min_closure, args.max_steps, args.tail) for f in files]))
    records = [r for rs, _ in results for r in rs]
    failed = sum((c for _, c in results), Counter())
    kept = [r for r in records if r['kept']]
    report = dict(args={k: str(v) for k, v in vars(args).items()}, episodes=len(files),
                  reached_by_k=dict(Counter(r['k'] for r in records)), kept_by_k=dict(Counter(r['k'] for r in kept)),
                  failed=dict(failed), kept_segments=len(kept), kept_frames=sum(len(r['frames']) for r in kept),
                  cut_steps=sum(r['cut_steps'] for r in kept),
                  segments=[{k: v for k, v in r.items() if k != 'kept'} for r in kept])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != 'segments'}, indent=1))


if __name__ == '__main__':
    main()
