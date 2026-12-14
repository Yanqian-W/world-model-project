"""Does moving the hand sideways near a box make best.pt stop descending and close too high? (Plan A, 50 x 55 boxes)

In A0 (servo_truth) the attempts on 50 x 55 boxes that failed began with the hand aligned but about 20 mm above the
grasp height, after the grasp correction had moved the hand sideways by 10-20 mm while it was low. This check puts
the hand there on purpose and lets the policy go on.

For each box of the chosen size in scenes START.. (scenes used only by checks):
  1. the scripted controller (slot order, uniform grasp, no recovery) first stacks `tower` of the other boxes (in slot
     order; --towers), then clears, approaches and descends on this box until the wrist is `height` above its grasp
     pose of the box;
  2. the wrist target is moved sideways by `offset` (direction drawn per scene and box), at most 5 mm per control
     step, with height kept, and held for 10 more steps; the finger targets are kept (--fingers script) or moved to a
     pose of --poses (a JSON with {"poses": {name: 22 finger targets}}) at most 0.15 rad per step in the same steps;
  3. the agent takes over for up to LIMIT control steps: best.pt (ServoAlignAgent with both corrections off, i.e.
     best.pt itself) or best.pt with the grasp correction from the true offsets (ServoTruthAgent with
     place_correct off, as in A0). Its memory of its own commands is first replayed over the script's actions.

Per case it records the wrist height above the grasp pose when the fingers start to close (closure from the finger
targets on the 50 mm open -> closed direction crosses 0.3; nan if never), whether the box is lifted (signals.row_lifted)
within LIMIT steps, and how far the box moved horizontally before that.

  PYTHONPATH=.:scripts/test python scripts/test/lateral_grasp_check.py --scenes 40 --workers 6 --out outputs/servo/lateral.json
"""
import argparse
from itertools import product
import json
from multiprocessing import get_context

import numpy as np

START = 670000
LIMIT = 300
POLICY = 'outputs/train/best.pt'
_agents = {}


def agent_for(kind, extra):
    key = (kind, json.dumps(extra, sort_keys=True))
    if key not in _agents:
        cfg = dict(generate=16, execute=1, noise=0, place_correct=False, world_model='checkpoints/jepa/smwm-c3/model.pt',
                   **extra)
        if kind == 'policy':
            from assignment.training.planning.servo_agent import ServoAlignAgent
            _agents[key] = ServoAlignAgent(POLICY, 'cuda', grasp_correct=False, **cfg)
        else:
            from diagnosis_agents import ServoTruthAgent
            _agents[key] = ServoTruthAgent(POLICY, 'cuda', **cfg)
    return _agents[key]


def run(job):
    seed, box, tower, height, offset, kind, fingers, extra = job
    import torch
    torch.set_num_threads(1)
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.scripted import ScriptedStackPolicy, box_grasps
    from assignment.training.data.signals import row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.servo_agent import closure_direction
    open_, direction = closure_direction()
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=2000, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    sim.resolution = 128
    grasps = box_grasps(sim, seed, full_grip=True)
    script = ScriptedStackPolicy(sim, 'nominal', seed, recovery=False, order_rule='slot', full_grip=True)
    script.order = [i for i in range(len(sim.config.objects)) if i != box][:tower]+[box]
    script.profiles.order = script.order.copy()
    actions = []

    def act(a):
        actions.append(a)
        env.step(a)

    def grasp_pose():
        return sim.privileged()['object_pose'][box, :3]-grasps[box][0]
    reached = False
    for _ in range(600*(tower+1)):
        a, label = script.action(sim, sim.elapsed_steps)
        if script.index == box and label.endswith('/descend') and sim.data.qpos[sim.qids[2]]-grasp_pose()[2] <= height:
            reached = True
            break
        act(a)
    if not reached:
        raise RuntimeError(f'scene {seed} box {box}: the script did not reach the switch height')
    angle = np.random.default_rng(np.random.SeedSequence([seed, box, 1213])).uniform(0, 2*np.pi)
    goal = sim.targets[:2]+offset*np.array([np.cos(angle), np.sin(angle)])
    start_height = float(sim.data.qpos[sim.qids[2]]-grasp_pose()[2])
    hand = sim.targets[3:].copy() if fingers is None else np.asarray(fingers[1])
    for k in range(int(np.ceil(offset/.005))+10):
        a = np.zeros(len(sim.targets), np.float32)
        a[:2] = np.clip(goal-sim.targets[:2], -.005, .005)/sim.action_scale[:2]
        a[3:] = np.clip((hand-sim.targets[3:])/sim.action_scale[3:], -1, 1)
        act(a)
    agent = agent_for(kind, extra)
    agent.reset(seed)
    if hasattr(agent, 'begin'):
        agent.begin(env, seed)
    for a in actions:                                  # replay the script's commands into the agent's memory
        agent.memory.step(a)
    # pad to a decision boundary so the agent's blocks line up with the frames
    while sim.elapsed_steps % STRIDE:
        act(np.zeros(len(sim.targets), np.float32))
        agent.memory.step(actions[-1])
    start_xy = sim.privileged()['object_pose'][box, :2].copy()
    pose0 = grasp_pose()
    close_height, lifted, moved, block = None, False, 0., None
    for step in range(LIMIT):
        if step % STRIDE == 0:
            block = agent.step(np.concatenate(list(sim.render()), axis=1))
        env.step(block[step % STRIDE])
        closure = float((sim.targets[3:]-open_)@direction/(direction@direction))
        if close_height is None and closure >= .3:
            close_height = float(sim.data.qpos[sim.qids[2]]-pose0[2])
        row = sim.history[-1]
        if row_lifted(row)[box]:
            lifted = True
            break
        moved = max(moved, float(np.linalg.norm(row['object_pose'][box, :2]-start_xy)))
    env.close()
    return dict(seed=seed, box=box, tower=tower, height_mm=round(height*1000), start_height_mm=start_height*1000,
                fingers='script' if fingers is None else fingers[0], offset_mm=round(offset*1000), kind=kind,
                close_height_mm=None if close_height is None else close_height*1000, lifted=lifted,
                moved_mm=moved*1000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenes', type=int, default=40)
    p.add_argument('--size', default='50x55', help='box width x height in mm')
    p.add_argument('--heights', type=float, nargs='+', default=[.04, .08], help='switch heights above the grasp pose (m)')
    p.add_argument('--offsets', type=float, nargs='+', default=[0., .005, .01, .02], help='sideways offsets (m)')
    p.add_argument('--towers', type=int, nargs='+', default=[0], help='boxes the script stacks first')
    p.add_argument('--fingers', nargs='+', default=['script'], help="'script' or names in --poses")
    p.add_argument('--poses', help='JSON with {"poses": {name: finger targets}}')
    p.add_argument('--agent-config', default='{}', help='extra ServoAlignAgent arguments (JSON), e.g. {"open_fingers": true}')
    p.add_argument('--kinds', nargs='+', default=['policy', 'truth'], choices=['policy', 'truth'])
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from cube_pick.varied_boxes import varied_box_scene
    width, tall = (int(v) for v in args.size.split('x'))
    boxes = [(s, b) for s in range(START, START+args.scenes) for b, o in enumerate(varied_box_scene(s).objects)
             if round(o.size[0]*1000) == width and round(o.size[2]*1000) == tall]
    poses = json.load(open(args.poses))['poses'] if args.poses else {}
    hands = [None if f == 'script' else (f, poses[f]) for f in args.fingers]
    jobs = [(s, b, k, h, d, kind, f, extra) for s, b in boxes for k in args.towers for h in args.heights for d in args.offsets
            for kind in args.kinds for f in hands for extra in [json.loads(args.agent_config)]]
    with get_context('spawn').Pool(args.workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    json.dump(rows, open(args.out, 'w'))
    print(f'{len(boxes)} boxes of {args.size} mm')
    print('| fingers | boxes in tower | switch height (mm) | start height, median (mm) | offset (mm) | agent | cases | lifted | closing starts: height above grasp, median (mm) | above 15 mm | box moved > 5 mm |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for f, k, h, d, kind in product(args.fingers, args.towers, args.heights, args.offsets, args.kinds):
        part = [r for r in rows if r['fingers'] == f and r['tower'] == k and r['height_mm'] == round(h*1000)
                and r['offset_mm'] == round(d*1000) and r['kind'] == kind]
        ch = np.array([r['close_height_mm'] for r in part if r['close_height_mm'] is not None])
        print(f"| {f} | {k} | {round(h*1000)} | {np.median([r['start_height_mm'] for r in part]):.0f} | {round(d*1000)} | {kind} | {len(part)} | {np.mean([r['lifted'] for r in part]):.0%} | "
              f"{np.median(ch) if len(ch) else float('nan'):.1f} | {np.mean(ch > 15) if len(ch) else float('nan'):.0%} | "
              f"{np.mean([r['moved_mm'] > 5 for r in part]):.0%} |")


if __name__ == '__main__':
    main()
