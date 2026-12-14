"""Where the hand is and what the fingers are told to do in every grasp attempt of recorded rollouts.

Reads episodes written by collect_dagger.py (they hold the proprioception of every frame, the simulator rows of
every control step and the grasp attempts of signals.events) and, for every attempt, relates the hand to the
scripted controller's grasp of the same box (ScriptedStackPolicy: grasp centre, open and closed finger pose of
that box):

  distance   horizontal distance between the wrist and the controller's grasp pose of the box, at the last frame
             before the attempt begins (the controller starts to close within 6 mm of that pose)
  height     wrist height above that grasp pose at the same frame
  closure    finger targets projected on the controller's open -> closed direction for the box: 0 is its open
             pose, 1 its closed pose. Reported at the start of the attempt and as the largest value in the first
             CLOSE control steps (the controller reaches 1 after 15 steps and lifts after 25)
  off-pose   rms over the 22 finger joints of the part of (finger targets - open pose) that is not along the
             open -> closed direction, in rad, at the start of the attempt: how far the hand shape is from any
             pose the controller passes through
  reopened   closure falls by more than 0.25 below its running maximum before the box is lifted (for an attempt
             without a lift: before the attempt ends)

Attempts are grouped by who started them (--runs name=dir takes the student's; the expert's attempts in the
takeovers of --expert-from dir are the reference) and by outcome (lifted or not, signals.events). Prints Markdown.

  PYTHONPATH=.:scripts/analysis python scripts/analysis/attempt_geometry.py --expert-from dataset/dagger-self-collected/round1/train \
      --runs ft-script=outputs/diagnosis/pod/dagger-r1-rollouts/ft-script
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import STRIDE

CLOSE = 40


def grasps(seed):
    """Per box: wrist offset of the grasp centre, open and closed finger pose of the scripted controller."""
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    out = box_grasps(env.env, seed)
    env.close()
    return out


def attempts(path, expert):
    """One dict per grasp attempt of the episode that was started by the expert (expert=True) or the student."""
    with np.load(path) as d:
        meta = json.loads(str(d['meta']))
        proprio, pose = d['proprio'], d['truth_object_pose']
    profile = grasps(meta['scene_seed'])
    out = []
    for a in meta['attempts']:
        if a['by_student'] == expert:
            continue
        box = next(e['object'] for e in meta['events'] if e['event'] == 'grasp_attempt' and e['step'] == a['start'])
        lift = [e['step'] for e in meta['events'] if e['event'] in ('lift', 'regrasp') and e['object'] == box
                and a['start'] <= e['step'] < a['end']]
        lifted = bool(lift)
        until = lift[0] if lifted else min(a['end'], meta['control_steps'])-1
        offset, open_, closed = profile[box]
        first = a['start']//STRIDE
        last = min((a['start']+CLOSE)//STRIDE, (min(a['end'], meta['control_steps'])-1)//STRIDE, len(proprio)-1)
        grasp = pose[a['start'], box, :3]-offset
        wrist = proprio[first, :3]
        direction = closed-open_
        delta = proprio[first:last+1, 53:]-open_
        closure = delta@direction/(direction@direction)
        whole = (proprio[first:until//STRIDE+1, 53:]-open_)@direction/(direction@direction)
        out.append(dict(lifted=lifted, distance=float(np.linalg.norm(wrist[:2]-grasp[:2])), height=float(wrist[2]-grasp[2]),
                        closure_start=float(closure[0]), closure_max=float(closure.max()),
                        off_pose=float(np.sqrt(np.mean((delta[0]-closure[0]*direction)**2))),
                        reopened=bool((np.maximum.accumulate(whole)-whole).max() > .25)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='name=directory of collect_dagger.py episodes')
    p.add_argument('--expert-from', type=Path, required=True, help='Directory whose takeover attempts are the reference')
    p.add_argument('--expert-episodes', type=int, default=60)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    groups = {}
    files = sorted(args.expert_from.glob('episodes/*.npz'))[:args.expert_episodes]
    if not files:
        raise FileNotFoundError(f'no episodes in {args.expert_from}')
    groups['脚本（接管段里）'] = [a for f in files for a in attempts(f, True)]
    for run in args.runs:
        name, root = run.split('=')
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        groups[name] = [a for f in files for a in attempts(f, False)]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(groups))
    med = lambda rows, key: np.median([r[key] for r in rows])
    print('| 运行 | 结果 | 尝试数 | 水平距离中位数（mm） | 距离 > 10 mm | 高度中位数（mm） | 开始时合拢程度 | 最大合拢程度 | 最大合拢 < 0.8 | 手型偏离（rad） | 中途张开 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for name, rows in groups.items():
        for label, part in (('全部', rows), ('抬起', [r for r in rows if r['lifted']]), ('没抬起', [r for r in rows if not r['lifted']])):
            if not part:
                continue
            print(f"| {name} | {label} | {len(part)} | {med(part, 'distance')*1e3:.1f} | {100*np.mean([r['distance'] > .01 for r in part]):.0f}% | "
                  f"{med(part, 'height')*1e3:.1f} | {med(part, 'closure_start'):.2f} | {med(part, 'closure_max'):.2f} | "
                  f"{100*np.mean([r['closure_max'] < .8 for r in part]):.0f}% | {med(part, 'off_pose'):.3f} | "
                  f"{100*np.mean([r['reopened'] for r in part]):.0f}% |")


if __name__ == '__main__':
    main()
