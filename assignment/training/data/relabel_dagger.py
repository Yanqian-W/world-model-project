"""Label the saved student states of a collect_dagger.py data set again, with other expert options.

collect_dagger.py keeps the simulator state of every frame it considered for a branch label (snap_*), the
simulator rows of every control step (truth_*) and the executed actions, so the labels can be produced again
without running the student. For every episode of --data this script

  1. replays the episode from its scene seed and executed actions and requires that the simulator rows, the
     saved states and the actions of the expert in every takeover come out exactly as recorded;
  2. labels every saved state outside the grasp attempts, and outside the --settle control steps after one,
     with the actions of a freshly started expert with --commit-radius (collect_dagger.expert_blocks), unless
     that expert would go to another box than the one the wrist is over (within --commit-radius of its grasp
     pose): such a frame gets no label;
  3. keeps the labels of the takeover frames, which are the actions the recorded expert executed, except at the
     frames where an expert with --commit-radius, started in that state, would continue a descent (see
     scripted.resume_script) on a different box than the recorded expert was handling or where the recorded
     expert was still rising to its clear height, and at the frames where the recorded expert leaves a box
     the wrist is over.

The output has the format of the input (latents, executed actions and saved states are copied), so it is read by
finetune_dagger.py and can be relabelled again.

  python -m assignment.training.data.relabel_dagger --data dataset/dagger-self-collected/round1/train \
      --out dataset/dagger-self-collected/round1-commit/train --commit-radius 0.03 --settle 31
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


def relabel(job):
    src, dst, radius, settle = job
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.collect_dagger import (BRANCH, EXPERT, STUDENT, TAKEOVER, expert_blocks,
                                                         over_other_box, recorded_expert, restore, snapshot)
    from assignment.training.data.scripted import box_grasps, resume_script
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(str(d['meta']))
    seed, steps, blocks = meta['scene_seed'], meta['control_steps'], d['sample_labels'].shape[1]
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    rows = [{k: v[t] for k, v in truth.items()} for t in range(steps+1)]
    spans = [(a['start'], a['end']) for a in meta['attempts']]
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.max_steps = 10**9
    grasps = box_grasps(sim, seed)
    # 1. replay
    saved = {int(f)*STRIDE: i for i, f in enumerate(d['snap_frame'])}
    old = {int(f): i for i, f in enumerate(d['sample_frame']) if d['sample_kind'][i] == TAKEOVER}
    starts, ends = {t['start'] for t in meta['takeovers']}, {t['end'] for t in meta['takeovers']}
    script, kept, conflict = None, [], 0
    for step in range(steps):
        if step in ends:
            script = None
        if step in starts:
            script = resume_script(sim, seed, commit_radius=recorded_expert(meta), grasps=grasps)
        if step in saved and not np.array_equal(snapshot(sim)['state'], d['snap_state'][saved[step]]):
            raise RuntimeError(f'{src}: the state saved at control step {step} is not the replayed state')
        if d['source'][step] != STUDENT:
            action = script.action(sim, sim.elapsed_steps)[0]
            if (action is None) != (d['source'][step] != EXPERT) or (action is not None
                                                                     and not np.array_equal(action, d['executed'][step])):
                raise RuntimeError(f'{src}: the expert does not reproduce the recorded action of control step {step}')
            if step % STRIDE == 0 and step//STRIDE in old:
                new = resume_script(sim, seed, commit_radius=radius, grasps=grasps)
                if ((new.phase == 'descend' and (new.index != script.index or script.phase == 'clear'))
                        or over_other_box(sim, script, grasps, radius)):
                    conflict += 1
                else:
                    kept.append(old[step//STRIDE])
        env.step(d['executed'][step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded simulator rows at control step {step+1}')
    # 2. branch labels from the saved states
    frame, labels, mask = [], [], []
    skipped = dict(in_attempt=0, in_settle=0, over_other_box=0, nothing_to_do=0)
    for f, state, targets in zip(d['snap_frame'].tolist(), d['snap_state'], d['snap_targets']):
        s = f*STRIDE
        if any(a <= s < b for a, b in spans):
            skipped['in_attempt'] += 1
            continue
        if any(b <= s < b+settle for _, b in spans):
            skipped['in_settle'] += 1
            continue
        restore(sim, state, targets, s, rows)
        label = expert_blocks(sim, seed, blocks, radius, grasps)
        if label is None:
            skipped['over_other_box'] += 1
            continue
        label, valid = label
        if not valid[0]:
            skipped['nothing_to_do'] += 1
            continue
        frame.append(f)
        labels.append(label*valid[:, None])
        mask.append(valid)
    env.close()
    counts = dict(branch=len(frame), takeover=len(kept))
    d['sample_frame'] = np.concatenate([d['sample_frame'][kept], np.asarray(frame, np.int32)])
    d['sample_kind'] = np.concatenate([d['sample_kind'][kept], np.full(len(frame), BRANCH, np.int8)])
    d['sample_labels'] = np.concatenate([d['sample_labels'][kept], np.asarray(labels, np.float32).reshape(
        len(frame), blocks, STRIDE*RAW_ACTION_DIM)])
    d['sample_mask'] = np.concatenate([d['sample_mask'][kept], np.asarray(mask, bool).reshape(len(frame), blocks)])
    meta.update(takeover_commit_radius=recorded_expert(meta), commit_radius=radius, settle=settle, samples=counts,
                relabelled_from=src, saved_skipped=skipped, takeover_frames_dropped=conflict)
    d['meta'] = np.array(json.dumps(meta))
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **d)
    tmp.replace(dst)
    return dict(counts, takeover_dropped=conflict, saved_states=len(d['snap_frame']), **skipped)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--commit-radius', type=float, required=True, help='Expert option of the new labels, in m (scripted.resume_script)')
    p.add_argument('--settle', type=int, default=31, help='No branch label for this many control steps after a grasp attempt')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.commit_radius, args.settle) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    total = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, r in enumerate(pool.map(relabel, jobs)):
            for k, v in r.items():
                total[k] = total.get(k, 0)+v
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs))), flush=True)
    summary = dict(source=str(args.data), episodes=len(files), relabelled_now=len(jobs), commit_radius=args.commit_radius,
                   settle=args.settle, **total)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
