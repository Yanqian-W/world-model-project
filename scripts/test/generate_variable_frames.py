"""Generate camera images with known candidate variables (Experiment 3.6, step 2), to train their estimators.

No policy runs. Every scene of --split from --start-seed gives two kinds of samples, each in its own simulator:

  grasp   The slot-order scripted controller (ScriptedStackPolicy order_rule='slot', full_grip=True) places the
          first k boxes, k uniform in 0..3, and goes on through release and settle. Then --samples times: one of
          the boxes neither in the tower nor on the ground is drawn, and a wrist target horizontally at that box's
          grasp position plus an offset of length uniform in [0, --max-offset] in a uniform direction; the wrist
          height and finger targets are those of one of the student's grasp-phase frames (--pool), so the hand
          looks as when the student comes down on a box. The hand is driven there through the simulator's actions
          (up over every box, across, down; as generate_alignment_frames.py).
  place   The controller places the first k boxes, k uniform in 0..3, then grasps the next box of its plan and
          lifts it to its carrying height (start of its transport phase). Then --samples times the held box is
          driven, with the fingers kept as they are, to the tower top (the highest box of the stable structure,
          or the goal centre) plus a horizontal offset of length uniform in [0, --max-offset] and a height of its
          bottom above the tower top uniform in [--min-height, --max-height] (up to its carrying height first,
          then across, then down). A sample is dropped when the box is no longer held.

After the hand stops (5 idle control steps) both cameras are rendered at 128 px (as the policy sees them) and
at --hi px, and the variables are read (state_variables.variables, with the target box of the alignment offset
being state_variables.nearest_box, which is what an image shows; the drawn box is kept for checks). Samples are dropped when the simulator's time limit is reached.

--pool: variable_labels.py directories; the commanded wrist height and finger targets (proprio[52:75] of the
rollout) of their frames in the descend and close phases.

Output --out/episodes/<seed>.npz: kind (N,) 'grasp'/'place', image (N, 128, 256, 3), image_hi (N, hi, 2 hi, 3),
variables (N, 7), wrist (N, 3), hand_px (N, 2, 2) the palm's place in each camera image (state_variables.hand_pixels),
box (N,) the drawn (grasp) or held (place) box, stable (N,), offset_m (N,) the
drawn horizontal offset, height_m (N,) the drawn height (place; nan for grasp).

  PYTHONPATH=. python scripts/test/generate_variable_frames.py --pool dataset/variable-labels-self-collected/t1-stuck \\
      --out dataset/variable-frames-self-collected/train --start-seed 660000 --scenes 2000
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

REACH_STEPS = 150                    # control steps allowed per leg of the way
RETREAT = 61                         # the script's release takes 30 control steps, its settle 31
CLEARANCE = .17                      # m, wrist above the centre of the highest box while it moves across (grasp)
SCRIPT = dict(order_rule='slot', full_grip=True)


def student_poses(roots):
    """(M, 23): commanded wrist height and finger targets of the student's frames in the descend and close phases."""
    out = []
    for root in roots:
        files = sorted(Path(root).glob('episodes/*.npz'))
        if not files:
            raise FileNotFoundError(f'no episodes in {root}')
        for f in files:
            with np.load(f) as d:
                frames = d['frame'][np.isin(d['phase'], ('descend', 'close'))]
                meta = json.loads(str(d['meta']))
            if len(frames):
                with np.load(meta['rollout']) as r:
                    out.append(r['proprio'][frames*5, 52:75])
    return np.concatenate(out)


class Scene:
    """One simulator of the scene with the scripted controller, rendering at two resolutions."""

    def __init__(self, seed, hi):
        import mujoco
        from assignment.training.data.scripted import ScriptedStackPolicy, box_grasps
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        self.env = StackTaskEnv(TaskConfig(target_count=4, horizon=10**9, terminate_on_ground=False), seed)
        self.env.reset(('init', seed))
        self.sim = self.env.env
        self.renderers = {r: mujoco.Renderer(self.sim.model, height=r, width=r) for r in (128, hi)}
        self.grasps = box_grasps(self.sim, seed, full_grip=True)
        self.script = ScriptedStackPolicy(self.sim, 'nominal', seed, recovery=True, **SCRIPT)
        self.info = dict(placed=0)

    def running(self):
        return self.sim.status == 'running'

    def step(self, action):
        self.info = self.env.step(np.asarray(action, np.float32))[4]

    def script_until(self, done, limit=3000):
        for _ in range(limit):
            if done() or not self.running():
                return
            action, _ = self.script.action(self.sim, self.sim.elapsed_steps)
            if action is None:
                return
            self.step(action)

    def reach(self, desired):
        sim = self.sim
        for _ in range(REACH_STEPS):
            if not self.running() or np.abs(desired-sim.targets).max() < 1e-6:
                break
            self.step(np.clip((desired-sim.targets)/sim.action_scale, -1, 1))

    def rest(self):
        for _ in range(5):
            if self.running():
                self.step(np.zeros(25))

    def render(self):
        out = {}
        for r, renderer in self.renderers.items():
            self.sim.renderer, self.sim.resolution = renderer, r
            out[r] = np.concatenate(list(self.sim.render()), axis=1)
        self.sim.renderer = None
        return out

    def remaining(self):
        row = self.sim.history[-1]
        stable = set(self.sim.score()['object_indices'])
        return [i for i in range(len(self.grasps)) if i not in stable and row['object_ground_contacts'][i] == 0]

    def sample(self, kind, box, offset, height):
        from assignment.training.data.state_variables import from_env, hand_pixels, nearest_box
        sim = self.sim
        v = from_env(sim, nearest_box(sim, self.grasps), self.grasps)
        wrist, stable = sim.data.qpos[sim.qids[:3]].copy(), sim.score()['object_indices']
        images = self.render()
        return dict(kind=kind, image=images[128], image_hi=images[max(images)], variables=v, wrist=wrist,
                    hand_px=hand_pixels(sim), box=box,
                    stable=len(stable), offset_m=offset, height_m=height)

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.env.close()


def grasp_samples(seed, hi, pool, n, max_offset, rng):
    from assignment.training.data.scripted import reset_height
    s, out = Scene(seed, hi), []
    tower = int(rng.integers(0, 4))
    s.script_until(lambda: s.info['placed'] >= tower)
    if tower:
        for _ in range(RETREAT):
            action, _ = s.script.action(s.sim, s.sim.elapsed_steps)
            if action is None or not s.running():
                break
            s.step(action)
    clear = reset_height(s.sim)
    for _ in range(n):
        rest = s.remaining()
        if not rest or not s.running():
            break
        box = int(rng.choice(rest))
        length, angle = rng.uniform(0, max_offset), rng.uniform(0, 2*np.pi)
        pose = pool[rng.integers(len(pool))]
        row = s.sim.history[-1]
        xy = row['object_pose'][box, :2]-s.grasps[box][0][:2]+length*np.array([np.cos(angle), np.sin(angle)])
        high = max(clear, s.sim.targets[2], row['object_pose'][:, 2].max()+CLEARANCE)
        s.reach(np.r_[s.sim.targets[:2], high, pose[1:]])
        s.reach(np.r_[xy, high, pose[1:]])
        s.reach(np.r_[xy, pose])
        s.rest()
        if s.running():
            out.append(s.sample('grasp', box, length, np.nan))
    s.close()
    return out


def place_samples(seed, hi, n, max_offset, heights, rng):
    from assignment.training.data.signals import row_lifted
    s, out = Scene(seed, hi), []
    tower = int(rng.integers(0, 4))
    s.script_until(lambda: s.info['placed'] >= tower)
    s.script_until(lambda: s.script.phase == 'transport')
    if s.script.phase != 'transport' or not s.running():
        s.close()
        return out
    box, carry = int(s.script.index), float(s.sim.targets[2])
    for _ in range(n):
        sim = s.sim
        row = sim.history[-1]
        if not row_lifted(row)[box] or not s.running():
            break
        tower_now = [int(i) for i in sim.score()['object_indices'] if i != box]
        if tower_now:
            top = max(tower_now, key=lambda i: row['object_bounds'][i, 1, 2])
            goal, z = row['object_pose'][top, :2], row['object_bounds'][top, 1, 2]
        else:
            goal, z = np.array([sim.config.goal_x, sim.config.goal_y]), 0.
        length, angle = rng.uniform(0, max_offset), rng.uniform(0, 2*np.pi)
        height = rng.uniform(*heights)
        target = goal+length*np.array([np.cos(angle), np.sin(angle)])
        # The wrist moves the held box rigidly: wrist target = current target + (desired - current) box position.
        delta_xy = target-row['object_pose'][box, :2]
        delta_z = z+height-row['object_bounds'][box, 0, 2]
        fingers = sim.targets[3:].copy()
        s.reach(np.r_[sim.targets[:2], max(carry, sim.targets[2]), fingers])
        s.reach(np.r_[sim.targets[:2]+delta_xy, sim.targets[2], fingers])
        row = sim.history[-1]
        delta_z = z+height-row['object_bounds'][box, 0, 2]
        s.reach(np.r_[sim.targets[:2], sim.targets[2]+delta_z, fingers])
        s.rest()
        if s.running() and row_lifted(sim.history[-1])[box]:
            out.append(s.sample('place', box, length, height))
    s.close()
    return out


def generate(job):
    seed, dst, hi, pool, samples, max_offset, heights = job
    from assignment.training.data.recording import derived_seed
    rng = np.random.default_rng(derived_seed('variable-frames', seed, 'samples'))
    out = grasp_samples(seed, hi, pool, samples, max_offset, rng)+place_samples(seed, hi, samples, max_offset, heights, rng)
    if out:
        arrays = {k: np.stack([o[k] for o in out]) for k in out[0]}
        tmp = Path(dst).with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dst)
    return dict(grasp=sum(o['kind'] == 'grasp' for o in out), place=sum(o['kind'] == 'place' for o in out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pool', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', default='train')
    p.add_argument('--start-seed', type=int, required=True)
    p.add_argument('--scenes', type=int, required=True)
    p.add_argument('--samples', type=int, default=10, help='Samples of each kind per scene')
    p.add_argument('--max-offset', type=float, default=.06)
    p.add_argument('--min-height', type=float, default=.005)
    p.add_argument('--max-height', type=float, default=.12)
    p.add_argument('--hi', type=int, default=384)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    pool = student_poses(args.pool)
    done = args.out/'done.txt'                                   # scenes without a sample leave no file
    finished = set(map(int, done.read_text().split())) if done.exists() else set()
    jobs = [(s, str(args.out/'episodes'/f'{s}.npz'), args.hi, pool, args.samples, args.max_offset,
             (args.min_height, args.max_height)) for s in seeds if s not in finished]
    (args.out/'run.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(args).items()},
                                                     seeds=[seeds[0], seeds[-1]], pool_frames=len(pool)), indent=1))
    total = dict(grasp=0, place=0)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as executor, done.open('a') as log:
        for i, n in enumerate(executor.map(generate, jobs)):
            for k in total:
                total[k] += int(n[k])
            log.write(f'{jobs[i][0]}\n')
            log.flush()
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), **total)), flush=True)


if __name__ == '__main__':
    main()
