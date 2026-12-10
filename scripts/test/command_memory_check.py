"""How well the agent's memory of its own commands (assignment/training/data/command_memory.py) tracks the true
change of the commanded targets since the start of the episode.

For every frame f of every episode it compares the true change, proprio[f, 50:75] - proprio[0, 50:75], with
command_change() replayed on the episode's executed actions. Reported per dataset: the share of frames at which a
commanded target sits at a limit, and the largest and the 99th-percentile absolute difference per group of dims
(wrist xy and z in mm, fingers in degrees).

  python scripts/test/command_memory_check.py --data dataset/script-demos-self-collected/train \
      dataset/dagger-self-collected/round1-baseline-teacher-only/train --out outputs/diagnosis/gcp/memory/check.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assignment.training.data.command_memory import command_change, from_env
from cube_pick.varied_boxes import VariedBoxEnv

GROUPS = dict(wrist_xy=slice(0, 2), wrist_z=slice(2, 3), fingers=slice(3, 25))
UNITS = dict(wrist_xy=1e3, wrist_z=1e3, fingers=180/np.pi)       # m -> mm, rad -> degrees


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='Dataset roots with episodes/*.npz')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    env = VariedBoxEnv(seed=0)
    memory, low, high = from_env(env), env.low.copy(), env.high.copy()
    env.close()
    res = {}
    for root in args.data:
        files = sorted(root.glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        at_limit, diffs, frames = np.zeros(25), [], 0
        for path in files:
            with np.load(path) as d:
                target = d['proprio'][:, 50:75].astype(np.float64)
                actions = d['executed'].reshape(-1, 25)      # (frames, 5, 25) in demonstrations, (steps, 25) in DAgger data
            at_limit += ((target <= low+1e-6) | (target >= high-1e-6)).sum(0)
            frames += len(target)
            diffs.append(np.abs(command_change(memory, actions, len(target))-(target-target[0])))
        diffs = np.concatenate(diffs)
        res[str(root)] = dict(
            episodes=len(files), frames=int(frames),
            at_limit_share={g: float(at_limit[s].sum()/(frames*(s.stop-s.start))) for g, s in GROUPS.items()},
            max_abs_diff={g: float(diffs[:, s].max()*UNITS[g]) for g, s in GROUPS.items()},
            p99_abs_diff={g: float(np.percentile(diffs[:, s].max(1), 99)*UNITS[g]) for g, s in GROUPS.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print('| 数据 | 条数 | 帧数 | 碰到限位的帧占比：腕部水平 / 高度 / 手指 | 与真值的最大差：腕部水平 mm / 高度 mm / 手指度 | 99% 分位 |')
    print('|---|---|---|---|---|---|')
    for root, r in res.items():
        print(f"| {root} | {r['episodes']} | {r['frames']} | "
              + ' / '.join(f"{100*r['at_limit_share'][g]:.3f}%" for g in GROUPS) + ' | '
              + ' / '.join(f"{r['max_abs_diff'][g]:.3f}" for g in GROUPS) + ' | '
              + ' / '.join(f"{r['p99_abs_diff'][g]:.3f}" for g in GROUPS) + ' |')


if __name__ == '__main__':
    main()
