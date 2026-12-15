"""Videos of recorded episodes drawn from the recorded states, without physics: the hand's 25 actuated joints
(proprio[:, :25]) and the four boxes' poses (truth_object_pose) at every control step, as evaluate.py --record and the
older diagnosis records store them. The hand model has no other joints, so the drawn scene is the recorded one.

Several episodes of the same scene go in one video, one row each, so runs can be compared step by step. Each row shows
the front and side cameras and a close-up that follows the palm from the side; its header gives the run's label, the
control step, the official placed count at that step and the peak so far, and "stall rule: executing 8 blocks" while
the agent runs the rule for a stalled hand (stuck_steps, when recorded). A row whose episode has ended keeps its last frame (an episode ends
early when all four boxes have stayed stacked for 10 control steps). --readouts adds, from the recorded actuator
targets, the commanded wrist height relative to the start, how far the hand is held above that command (a hand
resting on a box) and the finger closure (0 open, 1 closed; servo_agent.py).

  PYTHONPATH=. python scripts/analysis/render_states.py --scene 100947 --row 'Official student' <episodes dir> \
      --row 'Best system' <episodes dir> --out video.mp4 [--px 320] [--steps 0:300:1,300:1795:25] [--fps 15]
      [--title text] [--readouts]

<episodes dir> holds <scene>.npz and <scene>.json (evaluate.py: <out-dir>/record/<report>/episodes).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HEADER = 46


def load(directory, scene):
    d = np.load(Path(directory)/f'{scene}.npz')
    r = json.loads((Path(directory)/f'{scene}.json').read_text())
    if 'proprio' not in d.files or 'truth_object_pose' not in d.files:
        raise ValueError(f'{directory}/{scene}.npz has no proprio or truth_object_pose')
    q, targets = d['proprio'][:, :25], d['proprio'][:, 50:75]
    placed = d['placed'] if 'placed' in d.files else None
    stuck = np.zeros(len(q), bool)
    for s in (d['stuck_steps'] if 'stuck_steps' in d.files else []):
        stuck[s:s+40] = True                      # 8 blocks of 5 control steps
    return dict(q=q, targets=targets, boxes=d['truth_object_pose'], placed=placed, stuck=stuck, peak=r['max_placed'],
                steps=len(q))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scene', type=int, required=True)
    p.add_argument('--row', nargs=2, action='append', required=True, metavar=('LABEL', 'EPISODES_DIR'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--px', type=int, default=320, help='side of each square panel in pixels')
    p.add_argument('--steps', default='0:1795:5', help='first:last:stride control steps, several joined by commas')
    p.add_argument('--fps', type=int, default=15)
    p.add_argument('--quality', type=float, default=5, help='imageio/ffmpeg quality, 0-10')
    p.add_argument('--title', default='')
    p.add_argument('--readouts', action='store_true')
    args = p.parse_args()
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from cube_pick.varied_boxes import VariedBoxEnv
    env = VariedBoxEnv(seed=args.scene, resolution=args.px)
    env.reset()
    m, d = env.model, env.data
    if m.nq != len(env.qids)+7*len(env.object_qids):
        raise ValueError('the model has joints the record does not hold')
    palm = m.body('right_hand_C_MC').id
    renderer = mujoco.Renderer(m, height=args.px, width=args.px)
    close = mujoco.MjvCamera()
    close.type = mujoco.mjtCamera.mjCAMERA_FREE
    close.distance, close.azimuth, close.elevation = .42, 90., -15.
    rows = [(label, load(directory, args.scene)) for label, directory in args.row]
    font = ImageFont.load_default(size=16)
    if args.readouts:
        from assignment.training.planning.servo_agent import grasp_poses
        open_, closed = grasp_poses()[.05]
        closure_dir = closed-open_
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=args.fps, macro_block_size=1, quality=args.quality)
    steps = [t for part in args.steps.split(',') for t in range(*(int(x) for x in part.split(':')))]
    for t in steps:
        images = []
        for label, r in rows:
            T = min(t, r['steps']-1)
            d.qpos[env.qids] = r['q'][T]
            for i, adr in enumerate(env.object_qids):
                d.qpos[adr:adr+7] = r['boxes'][T, i]
            mujoco.mj_forward(m, d)
            panels = []
            for camera in ('front', 'side'):
                renderer.update_scene(d, camera=camera)
                panels.append(renderer.render().copy())
            close.lookat[:] = d.xpos[palm]+np.array([.02, 0., -.04])
            renderer.update_scene(d, camera=close)
            panels.append(renderer.render().copy())
            img = Image.fromarray(np.concatenate(panels, 1))
            canvas = Image.new('RGB', (img.width, img.height+HEADER))
            canvas.paste(img, (0, HEADER))
            draw = ImageDraw.Draw(canvas)
            now = int(r['placed'][min(T, len(r['placed'])-1)]) if r['placed'] is not None else None
            peak = int(r['placed'][:T+1].max()) if r['placed'] is not None else r['peak']
            line = f'{label}   step {T}/1795' + (f'   placed {now}, peak so far {peak}' if now is not None else '')
            if t >= r['steps']:
                line += '   (episode ended)'
            draw.text((6, 3), line, fill=(255, 255, 80), font=font)
            note = 'stall rule: executing 8 blocks' if r['stuck'][T] else ''
            if args.readouts:
                change = r['targets'][T]-r['targets'][0]
                closure = float(change[3:]@closure_dir/(closure_dir@closure_dir))
                note = (f'commanded wrist height {1000*change[2]:+.0f} mm   held above command '
                        f'{1000*(r["q"][T, 2]-r["targets"][T, 2]):.0f} mm   finger closure {closure:.2f}   '+note)
            draw.text((6, 24), (args.title+'   ' if args.title else '')+note, fill=(255, 255, 255), font=font)
            images.append(np.asarray(canvas))
        writer.append_data(np.concatenate(images, 0))
    writer.close()
    print('wrote', args.out)


if __name__ == '__main__':
    main()
