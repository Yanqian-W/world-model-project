"""Start states for the residual expert: the states a student reached while its hand came down on a box.

The residual expert (assignment/training/data/expert_env.py, training/train_residual.py) is trained on the
student's state distribution: every one of its episodes starts at a state that a closed-loop run of the student
went through. This module defines which states those are and extracts them.

pregrasp_box() is the condition: the hand is coming down on a box and has not begun to grasp it. The alignment
upper bound (scripts/test/diagnosis_agents.py, AlignOracleAgent) acts under the same condition.

Run as a script, it replays closed-loop rollouts of a student (episodes written by collect_dagger.py with
--stall 100000 --label-fraction 0: the student alone controls the whole episode) from their scene seed and
executed actions, requires that the simulator rows come out exactly as recorded, and saves the simulator state
at every block boundary (every STRIDE-th control step) at which the condition holds. The first 30 control steps
of an episode are left out: a restored state needs the 31 simulator rows before it (collect_dagger.restore).

One file per episode, <out>/episodes/<scene seed>.npz (S saved states; it can hold none):
  step (S,) int32                 control step of the state in the student's episode
  box (S,) int8                   the box the hand is coming down on
  placed (S,) int8                boxes in the tower at the state (the count of StackTaskEnv)
  distance (S,) float32           horizontal distance (m) from the wrist to the scripted grasp pose of that box
  state (S, n), targets (S, 25)   simulator integration state and actuator targets (collect_dagger.snapshot)
  offsets (boxes, 2)              horizontal wrist offset of the scripted grasp of every box of the scene: the wrist
                                  grasps a box at box position - offset (pregrasp_constants)
  history_<key> (S, 31, ...)      simulator rows of the 31 control steps up to the state
  meta                            JSON string: scene seed, the rollout it comes from, its policy, the radius

Episodes that already exist are skipped.

  python -m assignment.training.data.student_starts \\
      --data dataset/student-rollouts-self-collected/bl-dagger-proprio-10k/train \\
      --out dataset/student-starts-self-collected/bl-dagger-proprio-10k/train
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from assignment.training.data.signals import row_hand_parts, row_lifted, tower

RADIUS = .05


def pregrasp_constants(sim, seed):
    """(boxes, 2) horizontal wrist offset of the scripted grasp of every box (the wrist grasps a box at box position
    - offset), and the height the wrist has to be below: its reset height less the 3 mm of scripted.resume_script."""
    from assignment.training.data.scripted import box_grasps, reset_height
    grasps = box_grasps(sim, seed)
    return np.stack([grasps[box][0][:2] for box in range(len(grasps))]), reset_height(sim)-.003


def pregrasp_box(sim, members, grasp, low, radius=RADIUS):
    """The box the hand is coming down on, or None.

    grasp (boxes, 2): horizontal wrist position at which each box is grasped; members (boxes,): the boxes in the
    structure (signals.structure). The box is the one, among those neither in the structure nor on the ground,
    whose grasp position is horizontally nearest to the wrist, when all of these hold:
      the wrist is below `low`;
      no box is lifted (signals.row_lifted) and no box is pressed by two or more hand parts (the contact that
        starts a grasp attempt in signals.events);
      that grasp position is within `radius` of the wrist.
    """
    row = sim.history[-1]
    wrist = sim.data.qpos[sim.qids[:3]]
    rest = ~members & (row['object_ground_contacts'] == 0)
    if wrist[2] >= low or not rest.any() or row_lifted(row).any() or (row_hand_parts(row)[0] >= 2).any():
        return None
    distance = np.where(rest, np.linalg.norm(grasp-wrist[:2], axis=1), np.inf)
    box = int(distance.argmin())
    return box if distance[box] < radius else None


def extract(job):
    src, dst, radius = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import STUDENT, snapshot
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(src) as f:
        executed, source, meta = f['executed'], f['source'], json.loads(str(f['meta']))
        truth = {k[6:]: f[k] for k in f.files if k.startswith('truth_')}
    if (source != STUDENT).any():
        raise ValueError(f'{src}: the expert controlled part of this episode; use rollouts without takeovers')
    seed = meta['scene_seed']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=len(executed), terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    offsets, low = pregrasp_constants(sim, seed)
    found = []
    for step in range(len(executed)):
        if step % STRIDE == 0 and len(sim.history) == sim.history.maxlen:
            grasp = sim.history[-1]['object_pose'][:, :2]-offsets
            box = pregrasp_box(sim, env.members, grasp, low, radius)
            if box is not None:
                placed = int(tower(sim.history[-1], env.goal, env.half)[0].sum())-env.start_count
                found.append(dict(step=step, box=box, placed=placed, distance=np.linalg.norm(grasp[box]-sim.data.qpos[sim.qids[:2]]),
                                  history={k: np.stack([r[k] for r in sim.history]) for k in truth}, **snapshot(sim)))
        env.step(executed[step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded simulator rows at control step {step+1}')
    size = len(snapshot(sim)['state'])
    rows = {k: np.asarray([s['history'][k] for s in found]).reshape(len(found), sim.history.maxlen, *v.shape[1:])
            for k, v in truth.items()}
    env.close()
    out = dict(scene_seed=seed, rollout=src, policy=meta['policy'], radius=radius, states=len(found))
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp, step=np.asarray([s['step'] for s in found], np.int32), box=np.asarray([s['box'] for s in found], np.int8),
        placed=np.asarray([s['placed'] for s in found], np.int8),
        distance=np.asarray([s['distance'] for s in found], np.float32),
        state=np.asarray([s['state'] for s in found]).reshape(len(found), size),
        targets=np.asarray([s['targets'] for s in found]).reshape(len(found), 25), offsets=offsets,
        **{f'history_{k}': v for k, v in rows.items()}, meta=np.array(json.dumps(out)))
    tmp.replace(dst)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Student rollouts written by collect_dagger.py without takeovers')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--radius', type=float, default=RADIUS, help='Horizontal distance (m) to the grasp pose within which a state counts')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.radius) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, _ in enumerate(pool.map(extract, jobs)):
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs))), flush=True)
    states, placed = [], []
    for f in sorted((args.out/'episodes').glob('*.npz')):
        with np.load(f) as d:
            states.append(len(d['step']))
            placed.append(d['placed'])
    summary = dict(source=str(args.data), episodes=len(states), extracted_now=len(jobs), radius=args.radius,
                   states=int(np.sum(states)), episodes_without_states=int(np.sum(np.asarray(states) == 0)),
                   states_by_placed={int(k): int((np.concatenate(placed) == k).sum()) for k in np.unique(np.concatenate(placed))},
                   episodes_by_placed={int(k): int(sum((q == k).any() for q in placed)) for k in np.unique(np.concatenate(placed))})
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
