"""Videos of episodes saved by evaluate.py --record (or reapproach_dev.py --record), replayed in the simulator.

The record's executed actions are replayed (records without actions cannot be: actions recovered from the float32
actuator targets in proprio drift off within a few hundred steps); the replay must reproduce the recorded object
poses (checked at every step). Each frame shows both cameras, the control step, the placed count and, for the servo agent's rules, which
one acted at that decision: re-approach (approach), the lock after it (lock), no fallen boxes (skip), upright first
(redirect), stuck chunk of 8 blocks (C).

  PYTHONPATH=.:scripts/analysis python scripts/analysis/render_record.py <record dir> --seeds 100035 100038 --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rule_of_decisions(d, steps, start=0):
    """Per control step from `start`, the label of the servo agent's rule at the decision that planned it."""
    from assignment.training.data.cache import STRIDE
    n_frames = (steps-start+STRIDE-1)//STRIDE
    fresh = np.ones(n_frames, bool)
    stuck = set()
    for s in d['stuck_steps'] if 'stuck_steps' in d.files else []:
        j = s//STRIDE-start//STRIDE
        fresh[j+1:j+8] = False
        stuck.update(range(j, j+8))
    frames = np.flatnonzero(fresh)
    label = {}
    for key, name in (('servo_approaches', 'approach'), ('servo_locks', 'lock'), ('servo_skips', 'skip'),
                      ('servo_redirects', 'redirect')):
        if key in d.files:
            for k in d[key]:
                if k < len(frames):
                    label.setdefault(int(frames[k]), []).append(name)
    out = []
    for t in range(start, steps):
        f = (t-start)//STRIDE
        names = label.get(f, [])+(['C'] if f in stuck else [])
        out.append(' '.join(dict.fromkeys(names)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('record', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resolution', type=int, default=256)
    args = p.parse_args()
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        r = json.loads((args.record/'episodes'/f'{seed}.json').read_text())
        d = np.load(args.record/'episodes'/f'{seed}.npz')
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        placed = d['placed']
        steps = len(placed)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(('init', seed))
        sim = env.env
        sim.resolution = args.resolution
        sim.max_steps = 10**9
        rules = ['']*r.get('branch', 0)+rule_of_decisions(d, steps, r.get('branch', 0))
        frames = []
        for t in range(steps):
            if t % STRIDE == 0:
                img = Image.fromarray(np.concatenate(list(sim.render()), axis=1))
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, img.width, 20], fill=(0, 0, 0))
                draw.text((6, 4), f'{seed}  step {t}  placed {int(placed[t-1]) if t else 0}  {rules[t]}', fill=(255, 255, 0))
                frames.append(np.asarray(img))
            action = d['actions'][t]
            env.step(action)
            if any(not np.allclose(sim.history[-1][k], truth[k][t+1], atol=1e-6) for k in ('object_pose',)):
                raise RuntimeError(f'{seed}: the replay leaves the recorded object poses at control step {t+1}')
        env.close()
        imageio.mimwrite(args.out/f'{seed}.mp4', frames, fps=10, macro_block_size=None, quality=7)
        print(args.out/f'{seed}.mp4', flush=True)


if __name__ == '__main__':
    main()
