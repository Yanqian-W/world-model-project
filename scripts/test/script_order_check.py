"""How well the scripted controller stacks with another box order or one finger closure for every box.

Each variant runs ScriptedStackPolicy (nominal plan with recovery, no action noise, no rendering) on the same scenes
for the full horizon of the evaluation task. Variants are name=JSON keyword arguments of ScriptedStackPolicy, e.g.
order=order_rule='slot' or slot_grip='{"order_rule": "slot", "full_grip": true}'. Reported per variant: the share of
episodes that stack all four boxes, the mean peak and final count, the mean control step of the fourth placement
(over the episodes that reach it), the mean number of recoveries (a retry after a failed grasp, a drop or a collapse)
and the share of episodes with a box on the ground.

  PYTHONPATH=. python scripts/test/script_order_check.py --seeds-from outputs/eval/gcp/n100/baseline \
      --variants original='{}' A='{"order_rule": "slot", "full_grip": true}' --out outputs/diagnosis/gcp/script-order/check.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
from pathlib import Path

import numpy as np

HORIZON = 1795


def run(job):
    seed, kwargs = job
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=HORIZON, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    policy = ScriptedStackPolicy(sim, 'nominal', seed, recovery=True, **kwargs)
    peak, fourth, info = 0, None, dict(placed=0)
    for step in range(HORIZON):
        action, _ = policy.action(sim, sim.elapsed_steps)
        if action is None:
            break
        _, _, terminated, truncated, info = env.step(action)
        peak = max(peak, info['placed'])
        if fourth is None and info['placed'] >= 4:
            fourth = step+1
        if terminated or truncated:
            break
    ground = bool((sim.privileged()['object_ground_contacts'] > 0).any())
    env.close()
    return dict(seed=seed, peak=int(peak), final=int(info['placed']), fourth=fourth, recoveries=int(policy.retries),
                ground=ground, order=[int(i) for i in policy.order])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seeds-from', type=Path, required=True, help='Output directory of evaluate.py whose scenes are used')
    p.add_argument('--variants', nargs='+', required=True, help='name=JSON keyword arguments of ScriptedStackPolicy')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    seeds = [e['scene_seed'] for e in json.load(open(glob.glob(str(args.seeds_from/'*.json'))[0]))['episodes']]
    variants = {name: json.loads(text) for name, text in (v.split('=', 1) for v in args.variants)}
    res = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, kwargs in variants.items():
            eps = list(pool.map(run, [(s, kwargs) for s in seeds]))
            fourth = [e['fourth'] for e in eps if e['fourth'] is not None]
            res[name] = dict(kwargs=kwargs, episodes=len(eps), full=float(np.mean([e['peak'] >= 4 for e in eps])),
                             peak=float(np.mean([e['peak'] for e in eps])), final=float(np.mean([e['final'] for e in eps])),
                             fourth_step=float(np.mean(fourth)) if fourth else None,
                             recoveries=float(np.mean([e['recoveries'] for e in eps])),
                             ground=float(np.mean([e['ground'] for e in eps])), per_episode=eps)
            r = res[name]
            print(f"{name}: full {r['full']:.0%} peak {r['peak']:.2f} final {r['final']:.2f} fourth step {r['fourth_step']} "
                  f"recoveries {r['recoveries']:.2f} ground {r['ground']:.0%}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(seeds_from=str(args.seeds_from), results=res), indent=1))


if __name__ == '__main__':
    main()
