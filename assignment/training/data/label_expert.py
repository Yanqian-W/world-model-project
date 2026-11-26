"""Label the student's frames of collect_dagger.py episodes with the residual expert.

The expert is the teacher plus the residual of residual_expert.py. The residual was trained from the states in
which a hand comes down on a box, up to a stable lift, so it labels only the frames of that part of an episode;
every other frame gets the teacher's label, as in label_teacher.py:

  expert label   the frame is in a grasp: the hand is coming down on a box (student_starts.pregrasp_box), or two
                 or more hand parts press a box that has not yet been lifted for HOLD consecutive control steps
                 since they began to press it (after that the box is being carried, until the hand lets go)
  teacher label  every other frame

A label is the next action block: the STRIDE actions the labeller executes before the student looks again; the
other blocks of the label are masked. The teacher's block comes from one forward pass. The residual looks at the
state at every control step, so for an expert label the expert really acts for STRIDE control steps from the
student's state, and the simulator is then put back.

For every episode of --data this script replays the episode from its scene seed and executed actions and requires
that the simulator rows come out exactly as recorded. The episodes must be the student's alone (collect_dagger.py
--stall 100000 --label-fraction 0). The output has the format of the input and is read by finetune_dagger.py, with

  sample_kind            2 teacher label (label_teacher.TEACHER), 3 expert label (EXPERT)
  relative_pose (F, 24)  relative_pose.relative_pose of every frame: the input a student is to get for the
                         alignment, read from the simulator
  expert_frame (E,), expert_obs (E, n), expert_teacher (E, STRIDE*25)
                         for the frames with an expert label: the frame, the expert's observation at it
                         (residual_expert.expert_observation) and the teacher's label of the same frame

  python -m assignment.training.data.label_expert --data dataset/student-rollouts-self-collected/bl-dagger-proprio-10k/train \\
      --residual outputs/train/residual-teacher/milestone-stage1-lift/policy.pt \\
      --out dataset/dagger-self-collected/round2-expert/train
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

EXPERT = 3
HOLD = 20


def label(job):
    src, dst, teacher, residual = job
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.collect_dagger import STUDENT
    from assignment.training.data.label_teacher import TEACHER
    from assignment.training.data.relative_pose import box_constants, relative_pose
    from assignment.training.data.residual_expert import ResidualExpert
    from assignment.training.data.scripted import reset_height
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.student_starts import pregrasp_box
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    if (d['source'] != STUDENT).any():
        raise ValueError(f'{src}: the expert controlled part of this episode; use rollouts without takeovers')
    meta = json.loads(str(d['meta']))
    seed, steps, blocks = meta['scene_seed'], meta['control_steps'], d['sample_labels'].shape[1]
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    offsets, sizes = box_constants(sim, seed)
    low = reset_height(sim)-.003
    expert = ResidualExpert(teacher, residual, offsets[:, :2])
    rows, lifted, carrying = [sim.history[-1]], 0, False
    labels, kinds, relative, frames, observations, teachers = [], [], [], [], [], []
    for step in range(steps):
        row = sim.history[-1]
        pressed = bool((row_hand_parts(row)[0] >= 2).any())
        lifted = lifted+1 if row_lifted(row).any() else 0
        carrying = pressed and (carrying or lifted >= HOLD)
        if step % STRIDE == 0:
            wrist = sim.data.qpos[sim.qids[:3]]
            relative.append(relative_pose(row['object_pose'][:, :3], wrist, env.members, offsets, sizes))
            block = expert.teacher_block(env)
            coming_down = pregrasp_box(sim, env.members, row['object_pose'][:, :2]-offsets[:, :2], low) is not None
            if coming_down or (pressed and not carrying):
                frames.append(step//STRIDE)
                teachers.append(block.reshape(-1))
                block, obs = expert.block(env, rows)
                observations.append(obs)
            kinds.append(EXPERT if frames and frames[-1] == step//STRIDE else TEACHER)
            labels.append(block.reshape(-1))
        env.step(d['executed'][step])
        rows.append(sim.history[-1])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded simulator rows at control step {step+1}')
    env.close()
    n = len(labels)
    block = np.zeros((n, blocks, STRIDE*RAW_ACTION_DIM), np.float32)
    block[:, 0] = np.asarray(labels, np.float32)
    mask = np.zeros((n, blocks), bool)
    mask[:, 0] = True
    counts = dict(teacher=int(n-len(frames)), expert=len(frames))
    d.update(sample_frame=np.arange(n, dtype=np.int32), sample_kind=np.asarray(kinds, np.int8), sample_labels=block, sample_mask=mask,
             relative_pose=np.stack(relative), expert_frame=np.asarray(frames, np.int32),
             expert_obs=np.asarray(observations, np.float32).reshape(len(frames), -1),
             expert_teacher=np.asarray(teachers, np.float32).reshape(len(frames), STRIDE*RAW_ACTION_DIM))
    meta.update(samples=counts, teacher=teacher, residual=residual, labelled_from=src)
    d['meta'] = np.array(json.dumps(meta))
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **d)
    tmp.replace(dst)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Student rollouts written by collect_dagger.py without takeovers')
    p.add_argument('--residual', required=True, help='Checkpoint of the residual (train_residual.py)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher', default='checkpoints/bc/step-050000.pt')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.teacher, args.residual) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    total = dict(teacher=0, expert=0)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, r in enumerate(pool.map(label, jobs)):
            for k, v in r.items():
                total[k] += v
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs))), flush=True)
    summary = dict(source=str(args.data), episodes=len(files), labelled_now=len(jobs), teacher=args.teacher,
                   residual=args.residual, frames=total)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
