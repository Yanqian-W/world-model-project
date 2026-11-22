"""Label the student's frames of collect_dagger.py episodes with the privileged teacher.

The teacher (teacher.BCPolicy, an MLP on the privileged state features) is a function of the current state only:
it has no phases, timers or plan to lose when it is asked about a state it did not reach itself. So every frame at
which the student was in control gets a label, also inside a grasp attempt. The label is the teacher's next action
block in that state (the STRIDE actions it would execute before it looks again); the other blocks of the label
are masked.

For every episode of --data this script replays the episode from its scene seed and executed actions, requires
that the simulator rows come out exactly as recorded, and asks the teacher at every frame under student control.
The takeover frames keep the labels they have (the actions the scripted controller executed). The output has the
format of the input and is read by finetune_dagger.py.

  sample_kind   2 for a teacher label (collect_dagger: 0 branch, 1 takeover); branch labels are not copied

  python -m assignment.training.data.label_teacher --data dataset/dagger-self-collected/round1/train \
      --out dataset/dagger-self-collected/round1-teacher/train
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

TEACHER = 2


def label(job):
    src, dst, checkpoint = job
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.collect_dagger import STUDENT, TAKEOVER
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.data.teacher import BCPolicy
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(str(d['meta']))
    seed, steps, blocks = meta['scene_seed'], meta['control_steps'], d['sample_labels'].shape[1]
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    teacher = BCPolicy(sim, dict(checkpoint=checkpoint, execute=STRIDE))
    frame, labels = [], []
    for step in range(steps):
        if step % STRIDE == 0 and d['source'][step] == STUDENT:
            teacher.queue = []
            frame.append(step//STRIDE)
            labels.append(np.stack([teacher.action(sim, sim.elapsed_steps)[0] for _ in range(STRIDE)]).reshape(-1))
        env.step(d['executed'][step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded simulator rows at control step {step+1}')
    env.close()
    kept = np.flatnonzero(d['sample_kind'] == TAKEOVER)
    block = np.zeros((len(frame), blocks, STRIDE*RAW_ACTION_DIM), np.float32)
    block[:, 0] = np.asarray(labels, np.float32).reshape(len(frame), STRIDE*RAW_ACTION_DIM)
    mask = np.zeros((len(frame), blocks), bool)
    mask[:, 0] = True
    counts = dict(teacher=len(frame), takeover=len(kept))
    d['sample_frame'] = np.concatenate([d['sample_frame'][kept], np.asarray(frame, np.int32)])
    d['sample_kind'] = np.concatenate([d['sample_kind'][kept], np.full(len(frame), TEACHER, np.int8)])
    d['sample_labels'] = np.concatenate([d['sample_labels'][kept], block])
    d['sample_mask'] = np.concatenate([d['sample_mask'][kept], mask])
    meta.update(samples=counts, teacher=checkpoint, labelled_from=src)
    d['meta'] = np.array(json.dumps(meta))
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **d)
    tmp.replace(dst)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher', default='checkpoints/bc/step-050000.pt')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.teacher) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    total = dict(teacher=0, takeover=0)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, r in enumerate(pool.map(label, jobs)):
            for k, v in r.items():
                total[k] += v
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs))), flush=True)
    summary = dict(source=str(args.data), episodes=len(files), labelled_now=len(jobs), checkpoint=args.teacher, frames=total)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
