"""Does the scripted controller that rendered a subgoal file stack the boxes in slot order?

For the first --scenes scenes of the goals file, compares the planned box order of ScriptedStackPolicy with the keyword
arguments of --script (the official goals.npz was rendered by the controller's own order: shorter boxes first, then
heavier) with slot order (box index; box 0 is the one the hand starts above). Prints how many scenes agree on the
first k boxes for k = 0..4; with recovery the controller may later change its order, which this does not count.

  PYTHONPATH=. python scripts/test/goal_order_check.py --goals dataset/goals/scripted-val300-every80/goals.npz
"""
import argparse
from collections import Counter
import json

import numpy as np

from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.data.task import StackTaskEnv, TaskConfig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--goals', required=True)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--script', default='{}', help='JSON keyword arguments of ScriptedStackPolicy')
    args = p.parse_args()
    kwargs = json.loads(args.script)
    with np.load(args.goals) as f:
        seeds = f['seeds'][:args.scenes].tolist()
    agree = Counter()
    for seed in seeds:
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(('init', seed))
        order = [int(i) for i in ScriptedStackPolicy(env.env, 'nominal', seed, recovery=True, **kwargs).order]
        env.close()
        k = 0
        while k < len(order) and order[k] == k:
            k += 1
        agree[k] += 1
    print(f'{len(seeds)} scenes; scenes whose first k boxes follow slot order exactly, by k:', dict(sorted(agree.items())))


if __name__ == '__main__':
    main()
