"""Render the camera images of the grasp frames of the student's rollouts, for alignment_estimator.py.

The rollouts store latents, not images. Every episode of --data (labelled by label_expert.py) is replayed from its
scene seed and executed actions; the simulator rows must come out as recorded. At every frame with an expert label
(the hand is coming down on a box or presses one that is not yet lifted for good) both cameras are rendered, at
128 pixels per camera (what the student's encoder gets: the two views side by side, (128, 256, 3)) and at 256.

Output, one file per episode with at least one such frame, --out/episodes/<seed>.npz:
  frame (N,)              frame index in the episode
  image (N, 128, 256, 3)  uint8, as the agents see it
  image_hi (N, 256, 512, 3)
  align (N, 2)            the alignment error in metres (residual_expert.alignment_error, each component capped at
                          ALIGN_CAP); zero where it is undefined, see `defined`
  defined (N,)            False while a box is lifted
  latent (N, D)           the latent the student's encoder gave for the frame during the rollout
  pixel_mm (2,)           size of one pixel of the 128-pixel image at the scene's goal position, per camera

  python scripts/test/render_grasp_frames.py --data dataset/dagger-self-collected/round2-expert/train \
      --out dataset/grasp-frames-self-collected/bl-dagger-proprio-10k/train
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

LOW, HIGH = 128, 256


def render(job):
    src, dst = job
    import mujoco
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.residual_expert import RADIUS
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from cube_pick.env import CAMERAS
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    frames = d['expert_frame']
    if not len(frames):
        return 0
    meta = json.loads(str(d['meta']))
    seed = meta['scene_seed']
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = LOW
    hi = mujoco.Renderer(sim.model, height=HIGH, width=HIGH)
    goal = np.r_[np.asarray(env.goal, float).ravel()[:2], 0.]
    fovy = np.deg2rad([sim.model.cam_fovy[sim.model.camera(c).id] for c in CAMERAS])
    distance = np.array([np.linalg.norm(sim.data.cam_xpos[sim.model.camera(c).id]-goal) for c in CAMERAS])
    pixel_mm = 2*distance*np.tan(fovy/2)/LOW*1000
    wanted, low, high = set((frames*STRIDE).tolist()), [], []
    for step in range(int(frames[-1])*STRIDE+1):
        if step in wanted:
            low.append(np.concatenate(list(sim.render()), axis=1))
            views = []
            for camera in CAMERAS:
                hi.update_scene(sim.data, camera=camera)
                views.append(hi.render().copy())
            high.append(np.concatenate(views, axis=1))
        env.step(d['executed'][step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded simulator rows at control step {step+1}')
    hi.close()
    env.close()
    align = d['expert_obs'][:, -2:]*RADIUS
    tmp = Path(dst).with_suffix('.tmp.npz')
    np.savez(tmp, frame=frames, image=np.stack(low), image_hi=np.stack(high), align=align.astype(np.float32),
             defined=(align != 0).any(1), latent=d['latents'][frames], pixel_mm=pixel_mm.astype(np.float32))
    tmp.replace(dst)
    return len(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Episodes labelled by label_expert.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    files = sorted(args.data.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.data}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(args.out/'episodes'/f.name)) for f in files if not (args.out/'episodes'/f.name).exists()]
    total = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for i, n in enumerate(pool.map(render, jobs)):
            total += n
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), frames=total)), flush=True)


if __name__ == '__main__':
    main()
