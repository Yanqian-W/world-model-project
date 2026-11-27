"""Generate images with a known alignment error in many scenes, to train alignment_estimator.py.

The grasp frames of the student's rollouts (render_grasp_frames.py) come from 300 scenes, and an image network
memorizes them. Here no policy runs. For every scene of --split from --start-seed:

  1. The scripted controller places the first k boxes of its plan, k drawn uniformly from 0..3, so the tower is
     as high as in the student's states (when the controller fails earlier, the scene goes on with what it built).
     It then goes on for RETREAT control steps, through its release and settle phases: stopped at the moment the
     box counts as placed, the fingers still rest on it.
  2. --samples times: one of the boxes that are neither in the tower nor on the ground is drawn, and a wrist
     target: horizontally the grasp position of that box plus an offset of length uniform in [0, --max-offset]
     in a uniform direction; the wrist height and the 22 finger targets are the commanded ones of one frame drawn
     from the student's grasp frames (--pool: episodes labelled by label_expert.py), so the hand looks as it does
     when the student comes down on a box. The hand is driven there through the simulator's actions (up to a
     height that clears every box by CLEARANCE while the fingers move, across, down), so every state is physically reached; boxes the hand
     pushes on the way stay where they end up. Then both cameras are rendered and the alignment error is read
     (residual_expert.alignment_error: to the nearest box that is neither placed nor on the ground, whichever box
     was drawn). A sample is dropped when that error is undefined (a box got lifted, no box left) or the
     simulator's time limit is reached.

Output, the format of render_grasp_frames.py without latent and image_hi: --out/episodes/<seed>.npz with image
(N, 128, 256, 3), align (N, 2) in metres, defined (N,) all True, and, for checks, wrist (N, 3), box (N,) the box
drawn, nearest (N,) the box the error refers to, placed (N,) boxes in the tower, drawn_offset (N,) metres.

  python scripts/test/generate_alignment_frames.py --pool dataset/dagger-self-collected/round2-expert/train \
      --out dataset/alignment-frames-self-collected/train --start-seed 630000 --scenes 300
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

REACH_STEPS = 150                                                # control steps allowed per leg of the way
RETREAT = 60                                                     # the script's release takes 30 control steps, its settle 31
CLEARANCE = .17                                                  # m, wrist above the centre of the highest box while it moves across


def student_poses(root):
    """(M, 23): commanded wrist height and finger targets of the student's grasp frames with a defined alignment error."""
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    out = []
    for f in files:
        with np.load(f) as d:
            frames = d['expert_frame'][(d['expert_obs'][:, -2:] != 0).any(1)]
            out.append(d['proprio'][frames, 52:75])
    return np.concatenate(out)


def generate(job):
    seed, dst, pool, samples, max_offset = job
    from assignment.training.data.recording import derived_seed
    from assignment.training.data.residual_expert import ALIGN_CAP, alignment_error
    from assignment.training.data.scripted import ScriptedStackPolicy, reset_height
    from assignment.training.data.student_starts import pregrasp_constants
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=10**9, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = 128
    offsets, _ = pregrasp_constants(sim, seed)
    clear = reset_height(sim)
    rng = np.random.default_rng(derived_seed('alignment-frames', seed, 'samples'))
    script, info = ScriptedStackPolicy(sim, 'nominal', seed, recovery=True), dict(placed=0)
    tower = int(rng.integers(0, 4))
    while info['placed'] < tower and sim.status == 'running':
        action, _ = script.action(sim, sim.elapsed_steps)
        if action is None:
            break
        info = env.step(action)[4]
    for _ in range(RETREAT if tower else 0):
        action, _ = script.action(sim, sim.elapsed_steps)
        if action is None or sim.status != 'running':
            break
        env.step(action)

    def reach(desired):
        for _ in range(REACH_STEPS):
            if sim.status != 'running' or np.abs(desired-sim.targets).max() < 1e-6:
                break
            env.step(np.clip((desired-sim.targets)/sim.action_scale, -1, 1).astype(np.float32))

    out = dict(image=[], align=[], wrist=[], box=[], nearest=[], placed=[], drawn_offset=[])
    for _ in range(samples):
        row = sim.history[-1]
        rest = np.flatnonzero(~env.members & (row['object_ground_contacts'] == 0))
        if not len(rest) or sim.status != 'running':
            break
        box = int(rng.choice(rest))
        length, angle = rng.uniform(0, max_offset), rng.uniform(0, 2*np.pi)
        pose = pool[rng.integers(len(pool))]
        xy = row['object_pose'][box, :2]-offsets[box]+length*np.array([np.cos(angle), np.sin(angle)])
        high = max(clear, sim.targets[2], row['object_pose'][:, 2].max()+CLEARANCE)
        reach(np.r_[sim.targets[:2], high, pose[1:]])
        reach(np.r_[xy, high, pose[1:]])
        reach(np.r_[xy, pose])
        for _ in range(5):                                       # let the hand and what it touched come to rest
            if sim.status == 'running':
                env.step(np.zeros(25, np.float32))
        error = alignment_error(env, offsets)
        if error is None or sim.status != 'running':
            continue
        row = sim.history[-1]
        rest = ~env.members & (row['object_ground_contacts'] == 0)
        wrist = sim.data.qpos[sim.qids[:3]].copy()
        distance = np.where(rest, np.linalg.norm(row['object_pose'][:, :2]-offsets-wrist[:2], axis=1), np.inf)
        out['image'].append(np.concatenate(list(sim.render()), axis=1))
        out['align'].append(np.clip(error, -ALIGN_CAP, ALIGN_CAP))
        out['wrist'].append(wrist)
        out['box'].append(box)
        out['nearest'].append(int(distance.argmin()))
        out['placed'].append(int(env.members.sum()))
        out['drawn_offset'].append(length)
    env.close()
    n = len(out['image'])
    if n:
        tmp = Path(dst).with_suffix('.tmp.npz')
        np.savez(tmp, image=np.stack(out['image']), align=np.asarray(out['align'], np.float32), defined=np.ones(n, bool),
                 frame=np.arange(n, dtype=np.int32), wrist=np.asarray(out['wrist'], np.float32), box=np.asarray(out['box'], np.int8),
                 nearest=np.asarray(out['nearest'], np.int8), placed=np.asarray(out['placed'], np.int8),
                 drawn_offset=np.asarray(out['drawn_offset'], np.float32), tower_drawn=np.int8(tower))
        tmp.replace(dst)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pool', type=Path, required=True, help="Episodes labelled by label_expert.py: the student's hand poses")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', default='train')
    p.add_argument('--start-seed', type=int, required=True)
    p.add_argument('--scenes', type=int, required=True)
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--max-offset', type=float, default=.06)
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
    jobs = [(s, str(args.out/'episodes'/f'{s}.npz'), pool, args.samples, args.max_offset) for s in seeds if s not in finished]
    total = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as executor, done.open('a') as log:
        for i, n in enumerate(executor.map(generate, jobs)):
            total += n
            log.write(f'{jobs[i][0]}\n')
            log.flush()
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), frames=total)), flush=True)


if __name__ == '__main__':
    main()
