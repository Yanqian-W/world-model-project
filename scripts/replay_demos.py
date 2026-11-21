"""Replay scripted demonstrations recorded by collect_script.py and write annotated videos.

The episodes store no images. Each episode is rebuilt from its scene seed and the executed actions it
recorded are applied open loop; the simulator is deterministic on the same machine, so the replay is
the recorded run. Checks, per episode:
  pose_diff        largest |replayed - recorded| object pose entry over all frames
  placed_match     the replayed placed count equals the recorded one at every frame
  latent_err       ||z_replay[t] - z_recorded[t]|| / ||z_recorded[t]|| (median and max over frames), with
                   the frame encoded the way collect_script.py encodes it
  latent_err_next  the same against the recorded latent of the next frame (median), for scale: a
                   recording whose frames and labels were shifted by one would match here instead

Video (videos/s<seed>.mp4, 10 frames per second, one frame per action block): the tiled front|side
frame upscaled 2x, with scene, control step, placed count, the controller phase of the block and the
episode's noise sigma.

  python scripts/replay_demos.py --data dataset/script-demos-self-collected/train --seeds 600001 600003 \
    --out outputs/replay/script-demos
"""
import argparse
import json
from pathlib import Path

import numpy as np


def annotate(frames, placed, phases, seed, sigma):
    from PIL import Image, ImageDraw
    from assignment.training.data.cache import STRIDE
    out = []
    for i, frame in enumerate(frames):
        body = frame.repeat(2, axis=0).repeat(2, axis=1)
        canvas = Image.new('RGB', (body.shape[1], body.shape[0]+32), (0, 0, 0))
        canvas.paste(Image.fromarray(body), (0, 32))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 2), f'scene {seed}  step {i*STRIDE}  placed {int(placed[i])}  sigma {sigma:.3f}',
                  fill=(255, 255, 255))
        draw.text((4, 17), f'phase {phases[i]}', fill=(255, 220, 80))
        out.append(np.asarray(canvas))
    return out


def replay(path, model, out):
    import imageio.v2 as imageio
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_script import encode
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(str(d['meta']))
    seed, n = meta['scene_seed'], meta['frames']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = 128
    frames, pose_diff, placed, info = [], 0., [], dict(placed=0)
    for step in range(n*STRIDE):
        i, k = divmod(step, STRIDE)
        if k == 0:
            frames.append(np.concatenate(list(sim.render()), axis=1))
            pose_diff = max(pose_diff, float(np.abs(sim.history[-1]['object_pose'] - d['object_pose'][i]).max()))
            placed.append(info['placed'])
        _, _, _, _, info = env.step(d['executed'][i, k])
    env.close()
    z = encode(model, np.stack(frames)).astype(np.float32)
    rec = d['latents'].astype(np.float32)
    err = np.linalg.norm(z-rec, axis=1)/np.linalg.norm(rec, axis=1)
    err_next = np.linalg.norm(z[:-1]-rec[1:], axis=1)/np.linalg.norm(rec[1:], axis=1)
    phases = [meta['phases'][p] for p in d['phase'][:, 0]]
    (out/'videos').mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out/'videos'/f's{seed}.mp4', annotate(frames, d['placed'], phases, seed, meta['sigma']),
                     fps=10, macro_block_size=None, quality=7)
    return dict(scene_seed=seed, sigma=round(meta['sigma'], 4), max_placed=meta['max_placed'],
                recoveries=meta['recoveries'], frames=n, pose_diff=pose_diff,
                placed_match=bool(np.array_equal(placed, d['placed'])),
                latent_err_median=float(np.median(err)), latent_err_max=float(err.max()),
                latent_err_next_median=float(np.median(err_next)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Directory written by collect_script.py')
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--model', default='checkpoints/jepa/smwm-c3/model.pt', help='Encoder used for the recording')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [replay(args.data/'episodes'/f'{s}.npz', args.model, args.out) for s in args.seeds]
    (args.out/'check.json').write_text(json.dumps(rows, indent=1))
    print('| scene | sigma | peak | recoveries | frames | pose diff | placed match | latent err median / max | vs next frame |')
    print('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['scene_seed']} | {r['sigma']} | {r['max_placed']} | {r['recoveries']} | {r['frames']} | "
              f"{r['pose_diff']:.1e} | {r['placed_match']} | {r['latent_err_median']:.4f} / {r['latent_err_max']:.4f} | "
              f"{r['latent_err_next_median']:.4f} |")


if __name__ == '__main__':
    main()
