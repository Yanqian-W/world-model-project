"""Replay episodes of collect_dagger.py or relabel_dagger.py, check the recording and its labels in the
simulator, and write annotated videos.

The episodes store no images. Each episode is rebuilt from its scene seed and the executed actions it recorded
are applied open loop; the simulator is deterministic on the same machine, so the replay is the recorded run.

Recording, per episode (as scripts/replay_demos.py):
  pose_diff      largest |replayed - recorded| object pose entry over all control steps
  placed_match   the replayed placed count equals the recorded one at every control step
  proprio_diff   largest |replayed - recorded| proprioception entry over all frames
  latent_err     ||z_replay - z_recorded|| / ||z_recorded|| per frame (median and max), frames encoded the way
                 collect_script.py encodes them; latent_err_next is the same against the next frame, for scale
  expert_diff    largest |action of the expert run again - recorded action| over the control steps of the takeovers

Labels, per episode:
  takeover_diff  largest |label - executed action| over the labelled blocks of the takeover frames
  branch_diff    largest |label - action of a freshly started expert with the episode's expert options, in the
                 replayed state| over the branch frames (infinite when the block mask differs or the expert
                 options would leave the frame without a label)

Where the branch labels take the hand. The stored label of every branch frame is executed open loop from the
replayed state. Boxes that are neither in the stable structure nor on the ground at the frame are "remaining";
the distance of a box is the horizontal distance between the wrist and the scripted controller's grasp pose of it.
  near        the frame starts within --near of a remaining box (the nearest one is "its box")
  low         the wrist starts below the height it is reset to (by more than 3 mm): in the scripted demonstrations
              the hand is only that low over the box it is about to grasp, or at the structure
  elsewhere   after the label the wrist is nearer to another remaining box than to its box: the label took the
              hand away from the box it was over
With --compare DIR the labels that DIR has for the same frames are executed too (columns "before").

Videos for the first --videos episodes, 10 frames per second, one frame per action block:
  videos/s<seed>.mp4         the episode: scene, control step, placed count, who is in control, kind of label
  videos/s<seed>-labels.mp4  up to --clips branch frames that start near a box, each followed by the frames its
                             label produces; with --compare the label of DIR is on the left, this one on the right

  python scripts/replay_dagger.py --data dataset/dagger-self-collected/round1-commit/train --episodes 20 \
      --compare dataset/dagger-self-collected/round1/train --videos 4 --out outputs/replay/dagger-round1-commit
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def init_worker():
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


def caption(frame, lines):
    """Frame upscaled 2x under two lines of text."""
    from PIL import Image, ImageDraw
    body = frame.repeat(2, axis=0).repeat(2, axis=1)
    canvas = Image.new('RGB', (body.shape[1], body.shape[0]+32), (0, 0, 0))
    canvas.paste(Image.fromarray(body), (0, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), lines[0], fill=(255, 255, 255))
    draw.text((4, 17), lines[1], fill=(255, 220, 80))
    return np.asarray(canvas)


def replay(job):
    path, compare, model, near, out, video, clips = job
    import imageio.v2 as imageio
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.collect_dagger import (BRANCH, STUDENT, TAKEOVER, expert_blocks, recorded_expert,
                                                         restore, snapshot)
    from assignment.training.data.collect_script import encode
    from assignment.training.data.scripted import box_grasps, reset_height, resume_script
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(str(d['meta']))
    seed, steps = meta['scene_seed'], meta['control_steps']
    kinds = {BRANCH: {}, TAKEOVER: {}}
    for i, (f, k) in enumerate(zip(d['sample_frame'].tolist(), d['sample_kind'].tolist())):
        kinds[k][f] = i
    before = {}
    if compare is not None:
        with np.load(Path(compare)/'episodes'/Path(path).name) as f:
            before = {int(fr): (f['sample_labels'][i], f['sample_mask'][i])
                      for i, (fr, k) in enumerate(zip(f['sample_frame'], f['sample_kind'])) if k == BRANCH}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = 128
    sim.max_steps = 10**9
    grasps = box_grasps(sim, seed)
    grasp = {b: g[0] for b, g in grasps.items()}
    tile = lambda: np.concatenate(list(sim.render()), axis=1)
    starts, ends = {t['start'] for t in meta['takeovers']}, {t['end'] for t in meta['takeovers']}
    rows, images, placed, saved = [sim.history[-1]], [], [], {}
    pose_diff = proprio_diff = expert_diff = 0.
    script = None
    for step in range(steps):
        if step in ends:
            script = None
        if step in starts:
            script = resume_script(sim, seed, commit_radius=recorded_expert(meta), grasps=grasps)
        if step % STRIDE == 0:
            f = step//STRIDE
            images.append(tile())
            proprio_diff = max(proprio_diff, float(np.abs(sim.proprio()-d['proprio'][f]).max()))
            if f in kinds[BRANCH]:
                saved[f] = snapshot(sim)
        if d['source'][step] != STUDENT:
            action = script.action(sim, sim.elapsed_steps)[0]
            action = np.zeros(RAW_ACTION_DIM, np.float32) if action is None else action
            expert_diff = max(expert_diff, float(np.abs(action-d['executed'][step]).max()))
        _, _, _, _, info = env.step(d['executed'][step])
        rows.append(sim.history[-1])
        pose_diff = max(pose_diff, float(np.abs(sim.history[-1]['object_pose']-d['truth_object_pose'][step+1]).max()))
        placed.append(info['placed'])
    z, rec = encode(model, np.stack(images)).astype(np.float32), d['latents'].astype(np.float32)
    err = np.linalg.norm(z-rec, axis=1)/np.linalg.norm(rec, axis=1)
    err_next = np.linalg.norm(z[:-1]-rec[1:], axis=1)/np.linalg.norm(rec[1:], axis=1)
    takeover_diff = 0.
    for f, i in kinds[TAKEOVER].items():
        m = d['sample_mask'][i]
        label = d['sample_labels'][i][m].reshape(-1, RAW_ACTION_DIM)
        takeover_diff = max(takeover_diff, float(np.abs(label-d['executed'][f*STRIDE:f*STRIDE+len(label)]).max()))

    def distances(boxes):
        wrist, pose = sim.data.qpos[sim.qids[:2]], sim.history[-1]['object_pose']
        return {b: float(np.linalg.norm(wrist-(pose[b, :3]-grasp[b])[:2])) for b in boxes}

    def execute(f, label, mask, render):
        """Put the simulator at frame f and apply the label; (nearest remaining box at the start, its distance,
        nearest of the same boxes at the end, distance of the start box at the end, rendered frames)."""
        restore(sim, saved[f]['state'], saved[f]['targets'], f*STRIDE, rows)
        stable = sim.score()['object_indices']
        boxes = [b for b in grasp if b not in stable and sim.history[-1]['object_ground_contacts'][b] == 0]
        start = distances(boxes)
        box = min(start, key=start.get)
        low = bool(sim.data.qpos[sim.qids[2]] < reset_height(sim)-.003)
        shots = [tile()] if render else []
        for k, action in enumerate(label[mask].reshape(-1, RAW_ACTION_DIM)):
            sim.step(action)
            if render and k % STRIDE == STRIDE-1:
                shots.append(tile())
        end = distances(boxes)
        return box, start[box], min(end, key=end.get), end[box], shots, low

    branch_diff, frames = 0., []
    expert_radius = meta.get('commit_radius')       # None in episodes written before the expert options existed
    for f, i in sorted(kinds[BRANCH].items()):
        label, mask = d['sample_labels'][i], d['sample_mask'][i]
        restore(sim, saved[f]['state'], saved[f]['targets'], f*STRIDE, rows)
        again = expert_blocks(sim, seed, len(mask), expert_radius, grasps)
        same = again is not None and np.array_equal(again[1], mask)
        branch_diff = max(branch_diff, float(np.abs(again[0]*mask[:, None]-label).max()) if same else np.inf)
        box, d0, end_box, d1, _, low = execute(f, label, mask, False)
        row = dict(frame=f, box=box, start_mm=d0*1e3, end_box=end_box, end_mm=d1*1e3, low=low)
        if f in before:
            row['before_end_box'] = execute(f, *before[f], False)[2]
        frames.append(row)
    if video:
        (Path(out)/'videos').mkdir(parents=True, exist_ok=True)
        who = ('student', 'expert', 'expert stopped')
        full = [caption(img, (f"scene {seed}  step {f*STRIDE}  placed {int(placed[f*STRIDE-1]) if f else 0}  control: {who[d['source'][f*STRIDE]]}",
                              'label: '+('branch' if f in kinds[BRANCH] else 'takeover' if f in kinds[TAKEOVER] else 'none')))
                for f, img in enumerate(images)]
        imageio.mimwrite(Path(out)/'videos'/f's{seed}.mp4', full, fps=10, macro_block_size=None, quality=7)
        close = [r for r in frames if r['start_mm'] < near*1e3]
        moved = [r for r in close if r['low'] and r.get('before_end_box', r['box']) != r['box']]
        chosen = (moved+[r for r in close if r['low'] and r not in moved]+[r for r in close if not r['low']])[:clips]
        film = []
        for r in sorted(chosen, key=lambda r: r['frame']):
            f, i = r['frame'], kinds[BRANCH][r['frame']]
            shots = execute(f, d['sample_labels'][i], d['sample_mask'][i], True)[4]
            text = f"{'low' if r['low'] else 'high'}, box {r['box']} at {r['start_mm']:.0f} mm -> ends nearest box {r['end_box']}"
            if f in before:
                old = execute(f, *before[f], True)[4]
                shots = [np.concatenate([old[min(k, len(old)-1)], shots[min(k, len(shots)-1)]], axis=1)
                         for k in range(max(len(old), len(shots)))]
                text = f"left: before (ends nearest box {r['before_end_box']})   right: {text}"
            lines = (f'scene {seed}  label of step {f*STRIDE}', text)
            film += [caption(shots[0], lines)]*5+[caption(s, lines) for s in shots]+[caption(shots[-1], lines)]*5
        if film:
            imageio.mimwrite(Path(out)/'videos'/f's{seed}-labels.mp4', film, fps=10, macro_block_size=None, quality=7)
    env.close()
    return dict(scene_seed=seed, frames=len(images), samples=meta['samples'], pose_diff=pose_diff,
                placed_match=bool(np.array_equal(placed, d['placed'])), proprio_diff=proprio_diff,
                latent_err_median=float(np.median(err)), latent_err_max=float(err.max()),
                latent_err_next_median=float(np.median(err_next)), expert_diff=expert_diff, takeover_diff=takeover_diff,
                branch_diff=branch_diff, branch_frames=frames)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_dagger.py or relabel_dagger.py')
    p.add_argument('--episodes', type=int, default=20, help='Replay the first N episodes')
    p.add_argument('--seeds', type=int, nargs='+', default=None, help='Replay these scene seeds instead')
    p.add_argument('--compare', type=Path, default=None, help='Data set with other labels for the same episodes')
    p.add_argument('--near', type=float, default=.03, help='Horizontal distance (m) within which the hand counts as over a box')
    p.add_argument('--model', default='checkpoints/jepa/smwm-c3/model.pt', help='Encoder used for the recording')
    p.add_argument('--videos', type=int, default=4, help='Write videos for the first N replayed episodes')
    p.add_argument('--clips', type=int, default=6, help='Label clips per episode video')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    files = ([args.data/'episodes'/f'{s}.npz' for s in args.seeds] if args.seeds
             else sorted(args.data.glob('episodes/*.npz'))[:args.episodes])
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), None if args.compare is None else str(args.compare), args.model, args.near, str(args.out),
             i < args.videos, args.clips) for i, f in enumerate(files)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_worker) as pool:
        rows = list(pool.map(replay, jobs))
    (args.out/'check.json').write_text(json.dumps(dict(data=str(args.data), compare=None if args.compare is None else str(args.compare),
                                                       near=args.near, episodes=rows)))
    print('| scene | frames | branch / takeover labels | pose diff | placed match | proprio diff | latent err median / max | vs next frame '
          '| expert diff | takeover label diff | branch label diff |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['scene_seed']} | {r['frames']} | {r['samples']['branch']} / {r['samples']['takeover']} | {r['pose_diff']:.1e} | "
              f"{r['placed_match']} | {r['proprio_diff']:.1e} | {r['latent_err_median']:.4f} / {r['latent_err_max']:.4f} | "
              f"{r['latent_err_next_median']:.4f} | {r['expert_diff']:.1e} | {r['takeover_diff']:.1e} | {r['branch_diff']:.1e} |")
    frames = [f for r in rows for f in r['branch_frames']]
    close = [f for f in frames if f['start_mm'] < args.near*1e3 and f['low']]
    high = [f for f in frames if f['start_mm'] < args.near*1e3 and not f['low']]
    far = [f for f in frames if f['start_mm'] >= args.near*1e3]
    share = lambda part, key: f"{100*np.mean([f[key] != f['box'] for f in part]):.0f}%" if part else '—'
    print(f"\n{len(rows)} episodes, {len(frames)} branch frames\n")
    print('| 分支帧 | 帧数 | 标签把手带到别的箱子 | 改之前的标签（同样的帧） |')
    print('|---|---|---|---|')
    for name, part in ((f'手低于复位高度，且在某个剩余箱子 {args.near*1e3:.0f} mm 以内', close),
                       (f'手不低于复位高度，且在某个剩余箱子 {args.near*1e3:.0f} mm 以内', high), ('手不在任何剩余箱子附近', far)):
        old = [f for f in part if 'before_end_box' in f]
        print(f"| {name} | {len(part)} | {share(part, 'end_box')} | {share(old, 'before_end_box')}（{len(old)} 帧） |")


if __name__ == '__main__':
    main()
