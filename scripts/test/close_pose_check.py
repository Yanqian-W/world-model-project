"""Does closing the fingers to the 50 mm closed pose squeeze out wider boxes? (finish_close of servo_agent.py)

The scripted controller (slot order, uniform grasp, no recovery) grasps one box of a scene, starting from the reset,
and carries it until it starts lowering it at the goal. The run ends at the lower phase (carried), at
failed_grasp (lost or not lifted) or after a step limit. Two settings per box, the same in everything else:
  script   the controller's own closed pose for the box's width (box_grasps with full_grip)
  closed50 the closed pose of the uniform grasp of a 50 mm box, which finish_close closes to on every box
  closed55, closed60  the closed pose of the uniform grasp of a 55 / 60 mm box of the same scene
(--settings picks which of them run)
Per box width and setting it prints the share of boxes lifted to the carrying height and carried to the goal, and
the horizontal displacement of the box during the close phase (median, share above 5 mm).

  PYTHONPATH=. python scripts/test/close_pose_check.py --scenes 100 --workers 8 --out outputs/servo/close-pose.json
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

START = 670000          # scenes used only by this check
LIMIT = 900             # control steps


def run(job):
    seed, box, setting = job
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.servo_agent import closure_direction
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=LIMIT, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    script = ScriptedStackPolicy(sim, 'nominal', seed, recovery=False, order_rule='slot', full_grip=True)
    script.order = [box]
    script.profiles.order = script.order.copy()
    if setting != 'script':
        if setting == 'closed50':
            open_, direction = closure_direction()
            closed = open_+direction
        else:
            from assignment.training.data.scripted import box_grasps
            grasps = box_grasps(sim, seed, full_grip=True)
            size = {'closed55': .055, 'closed60': .060}[setting]
            same = [b for b in grasps if abs(sim.config.objects[b].size[0]-size) < 1e-4]
            closed = grasps[same[0]][2]
        select = script.select

        def select_closed(e):
            select(e)
            if not script.done:
                script.closed = closed.copy()
        script.select = select_closed
    width = float(sim.config.objects[box].size[0])
    close_start = close_end = None
    phases = []
    for step in range(LIMIT):
        action, label = script.action(sim, sim.elapsed_steps)
        if action is None:
            break
        phase = label.rsplit('/', 1)[-1]
        if not phases or phases[-1] != phase:
            phases.append(phase)
        pose = sim.privileged()['object_pose'][box, :2].copy()
        if phase == 'close' and close_start is None:
            close_start = pose
        if phase == 'lift' and close_end is None:
            close_end = pose
        if phase in ('lower', 'failed_grasp'):
            break
        env.step(action)
    env.close()
    moved = (None if close_start is None or close_end is None
             else float(np.linalg.norm(close_end-close_start)*1000))
    return dict(seed=seed, box=box, setting=setting, width_mm=round(width*1000), lifted='transport' in phases,
                carried='lower' in phases, failed='failed_grasp' in phases, close_moved_mm=moved, phases=phases)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', required=True)
    p.add_argument('--settings', nargs='+', default=['script', 'closed50'], choices=('script', 'closed50', 'closed55', 'closed60'))
    args = p.parse_args()
    jobs = [(START+s, b, setting) for s in range(args.scenes) for b in range(4) for setting in args.settings]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    json.dump(rows, open(args.out, 'w'))
    print('| width (mm) | setting | boxes | lifted | carried to the goal | moved during close: median mm | > 5 mm |')
    print('|---|---|---|---|---|---|---|')
    for width in sorted({r['width_mm'] for r in rows}):
        for setting in args.settings:
            part = [r for r in rows if r['width_mm'] == width and r['setting'] == setting]
            moved = np.array([r['close_moved_mm'] for r in part if r['close_moved_mm'] is not None])
            print(f"| {width} | {setting} | {len(part)} | {np.mean([r['lifted'] for r in part]):.0%} | "
                  f"{np.mean([r['carried'] for r in part]):.0%} | {np.median(moved):.1f} | {np.mean(moved > 5):.0%} |")


if __name__ == '__main__':
    main()
