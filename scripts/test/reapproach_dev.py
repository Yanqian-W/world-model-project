"""Develop the re-approach primitive (plan 3.10) on the states where a recorded system stopped trying.

From the rollouts of collect_rollouts.py (--rollouts), every episode below 4 that ended 'stopped trying'
(failure_modes.unfinished) with the hand free in its last IDLE steps is replayed in the simulator up to its branch
point: STRIDE-aligned, BRANCH_GAP control steps after the episode's last event (signals.events; nothing happens after
it). From there the servo agent (evaluate.py --kind servo) of every --configs runs to the end of the episode's
horizon. The agent is warm-started from the replayed actions: its command memory, the stuck rule's wrist history and
last use, and the count of steps without closing the fingers are those the recorded actions give; its policy needs
only the current frame (context 1).

--oracle (diagnosis only, an upper bound): at every decision the re-approach gets the true offset of the wrist from the
scripted grasp pose of the nearest upright box (tilted under 20 degrees) outside the structure and off the ground,
instead of the estimated offset of the nearest box, which is often a fallen box.

Reported per configuration: the share of states in which, after the branch point, the agent started a grasp attempt
(>= 2 hand parts press a box outside the structure), lifted a box (signals.row_lifted outside the structure) and
raised the placed count above its value at the branch point (info['placed'], as max_placed); the median control
steps from the branch point to the first lift; the re-approaches the agent started and how they ended. Per state:
--out/<config tag>.json.

  PYTHONPATH=.:scripts/test python scripts/test/reapproach_dev.py --rollouts dataset/self-rollouts-self-collected/r1-servo-stuck \\
      --configs '{"generate":16,"execute":1,"noise":0,"open_fingers":true,"grasp_correct":false,"place_correct":false,"stuck_window":200,"stuck_radius":0.01,"stuck_execute":8}' \\
      --out outputs/reapproach/dev
"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from failure_modes import IDLE, unfinished

BRANCH_GAP = 20
AFTER = 150          # control steps after the branch point at which placed_after is read
POLICY = 'outputs/train/best.pt'
WORLD_MODEL = 'checkpoints/jepa/smwm-c3/model.pt'


PRESS_GAP = 50


def press_states(root, limit):
    """(seed, branch step) of the episodes below 4 with a grasp attempt that neither lifted nor failed before the
    end and the hand still on that box at the end: branch PRESS_GAP control steps (STRIDE-aligned) after the attempt
    started (--states-of press; primitive A of plan 3.10)."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import attempts
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        if r['max_placed'] >= 4:
            continue
        with np.load(f.with_suffix('.npz')) as d:
            hand = d['truth_object_hand_contacts']
        lifted = {e['object'] for e in r['events'] if e['event'] in ('lift', 'regrasp')}
        for step, box, outcome in attempts(r):
            later = [e for e in r['events'] if e['object'] == box and e['step'] > step]
            if outcome == 'none' and not later and hand[-1, box] > 0:
                branch = -(-(step+PRESS_GAP)//STRIDE)*STRIDE
                if branch < r['steps']-100:
                    out.append((r['scene_seed'], branch))
                break
    return out[:limit] if limit else out


PLACE_GAP_M, PLACE_OVER_M = .02, .04


def place_states(root, limit, per_level=None):
    """(seed, branch step) of tower drops (failure_kinds.py: lifted, released over the goal zone onto a stable tower of
    >= 1 box, then dropped): branch at the last STRIDE-aligned step before the held box, within PLACE_OVER_M horizontally of the
    highest stable tower box, first has its bottom 0 to PLACE_GAP_M above that box's top (--states-of place; primitive B of plan 3.10). With
    per_level, at most that many per tower size, in seed order."""
    from collections import Counter
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import attempts, stable_members
    out, level = [], Counter()
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        stable = stable_members(r, truth)
        bounds, pose, hand = truth['object_bounds'], truth['object_pose'], truth['object_hand_contacts']
        goal, half = np.array(r['goal_xy']), r['goal_half_width']
        for step, box, outcome in attempts(r):
            k = int(stable[step].sum())
            if outcome != 'dropped' or k < 1 or (per_level and level[k] >= per_level):
                continue
            lift = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= step
                        and e['event'] in ('lift', 'regrasp'))
            end = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= lift
                       and e['event'] in ('drop', 'placement'))
            touch = hand[lift+1:end+2, box] > 0
            release = lift+1+np.flatnonzero(touch)[-1] if touch.any() else end
            if not (np.abs(pose[release, box, :2]-goal) <= half).all():
                continue
            members = np.flatnonzero(stable[step])
            span = np.arange(lift, release+1)
            top = members[np.argmax(bounds[span][:, members, 1, 2], axis=1)]
            gap = bounds[span, box, 0, 2]-bounds[span, top, 1, 2]
            over = np.linalg.norm(pose[span, box, :2]-pose[span, top, :2], axis=1) < PLACE_OVER_M
            near = np.flatnonzero(over & (gap >= 0) & (gap <= PLACE_GAP_M))
            if not len(near):
                continue
            branch = (lift+near[0])//STRIDE*STRIDE
            if branch < r['steps']-100:
                out.append((r['scene_seed'], int(branch)))
                level[k] += 1
                break
    return out[:limit] if limit else out


def drop_states(root, limit, closed=.9):
    """(seed, branch step) of boxes lifted with the fingers closed less than `closed` (closure of the commanded finger
    targets, servo_agent) and dropped in transit (released outside the goal zone): branch at the STRIDE-aligned step
    before the grasp attempt started (--states-of drop: close_before_lift); one per episode."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import attempts
    from assignment.training.planning.servo_agent import closure_direction
    open_, direction = closure_direction()
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            pose, hand, proprio = d['truth_object_pose'], d['truth_object_hand_contacts'], d['proprio']
        goal, half = np.array(r['goal_xy']), r['goal_half_width']
        for step, box, outcome in attempts(r):
            if outcome != 'dropped':
                continue
            lift = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= step
                        and e['event'] in ('lift', 'regrasp'))
            end = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= lift
                       and e['event'] in ('drop', 'placement'))
            closure = float((proprio[lift, 53:75]-open_)@direction/(direction@direction))
            if closure < closed and not (np.abs(pose[end, box, :2]-goal) <= half).all() and step > STRIDE:
                out.append((r['scene_seed'], int(step//STRIDE*STRIDE)))
                break
    return out[:limit] if limit else out


AIR_GAP_M, AIR_LEAD = .005, 10


def air_states(root, limit):
    """(seed, branch step) of tower drops whose hand started opening (the executed actions' finger closure fell by more
    than .02 over a block, servo_agent.OPEN_CLOSURE) with the box more than AIR_GAP_M above the top of the stable tower:
    branch AIR_LEAD control steps (STRIDE-aligned) before that block; one per episode (--states-of air: lower_release)."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import attempts, stable_members
    from assignment.training.planning.servo_agent import OPEN_CLOSURE, closure_direction
    _, direction = closure_direction()
    scale = .15
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
            actions = d['actions']
        stable = stable_members(r, truth)
        bounds, pose = truth['object_bounds'], truth['object_pose']
        goal, half = np.array(r['goal_xy']), r['goal_half_width']
        for step, box, outcome in attempts(r):
            if outcome != 'dropped' or stable[step].sum() < 1:
                continue
            lift = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= step
                        and e['event'] in ('lift', 'regrasp'))
            end = next(e['step'] for e in r['events'] if e['object'] == box and e['step'] >= lift
                       and e['event'] in ('drop', 'placement'))
            if not (np.abs(pose[end, box, :2]-goal) <= half).all():
                continue
            members = np.flatnonzero(stable[step])
            first = None
            for t in range((lift+20)//STRIDE*STRIDE, end, STRIDE):
                block = actions[t:t+STRIDE]
                if len(block) == STRIDE and float((block[:, 3:]*scale).sum(0)@direction/(direction@direction)) < -OPEN_CLOSURE:
                    first = t
                    break
            if first is None or bounds[first, box, 0, 2]-bounds[first, members, 1, 2].max() <= AIR_GAP_M:
                continue
            out.append((r['scene_seed'], int(first-AIR_LEAD)))
            break
    return out[:limit] if limit else out


NEXT_GAP = 20


def next_states(root, limit):
    """(seed, branch step) NEXT_GAP control steps after the first placement onto a tower of >= 1 box that a later grasp
    attempt follows: the agent has just placed a box and should set off for the next (--states-of next: whether a rule
    holds up normal progress); one per episode."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import stable_members
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        stable = stable_members(r, truth)
        for e in r['events']:
            if e['event'] == 'placement' and stable[e['step']].sum() >= 2 and any(
                    x['event'] == 'grasp_attempt' and x['step'] > e['step'] for x in r['events']):
                branch = -(-(e['step']+NEXT_GAP)//STRIDE)*STRIDE
                if branch < r['steps']-300:
                    out.append((r['scene_seed'], int(branch)))
                break
    return out[:limit] if limit else out


KNOCK_LEAD = 100


def knock_states(root, limit):
    """(seed, branch step) of tower departures that stayed gone (outcomes.departures, not in the withdrawal): branch
    KNOCK_LEAD control steps (STRIDE-aligned) before the box left; one per episode (--states-of knock: the safety check)."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.outcomes import departures, stable_members
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        with np.load(f.with_suffix('.npz')) as d:
            truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
        gone = [x['step'] for x in departures(r, truth, stable_members(r, truth)) if not x['withdrawal'] and not x['came_back']]
        if gone and gone[0] > KNOCK_LEAD+STRIDE:
            out.append((r['scene_seed'], int((gone[0]-KNOCK_LEAD)//STRIDE*STRIDE)))
    return out[:limit] if limit else out


def states(root, limit):
    """(seed, branch step) of the stopped-trying episodes with the hand free (module docstring)."""
    from assignment.training.data.cache import STRIDE
    out = []
    for f in sorted((root/'episodes').glob('*.json')):
        r = json.loads(f.read_text())
        if r['max_placed'] >= 4 or unfinished(r) != 'stopped trying':
            continue
        with np.load(f.with_suffix('.npz')) as d:
            hand = d['truth_object_hand_contacts']
        s0 = r['steps']-IDLE
        if any(hand[s0:, b].mean() > .5 for b in range(hand.shape[1])):
            continue
        last = max(e['step'] for e in r['events']) if r['events'] else 0
        branch = -(-(last+BRANCH_GAP)//STRIDE)*STRIDE
        if branch < r['steps']-100:
            out.append((r['scene_seed'], branch))
    return out[:limit] if limit else out


def upright_offset(env, grasps):
    """Wrist minus the scripted grasp pose of the nearest upright box outside the structure and off the ground,
    horizontal (None: no such box)."""
    sim = env.env
    row = sim.history[-1]
    wrist = sim.data.qpos[sim.qids[:2]]
    best = None
    for b in range(len(grasps)):
        w, x, y, z = row['object_pose'][b, 3:]
        if env.members[b] or row['object_ground_contacts'][b] or np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1))) > 20:
            continue
        off = wrist-(row['object_pose'][b, :2]-grasps[b][0][:2])
        if best is None or np.linalg.norm(off) < np.linalg.norm(best):
            best = off
    return best


def lean_shift(env, size):
    """The held box's up axis, horizontal, scaled to size (m); None: no held box (diagnosis only)."""
    from assignment.training.data.signals import row_lifted
    row = env.env.history[-1]
    held = np.flatnonzero(row_lifted(row) & ~env.members)
    if not len(held):
        return None
    w, x, y, z = row['object_pose'][held[0], 3:]
    lean = np.array([2*(x*z+w*y), 2*(y*z-w*x)])
    return lean/max(np.linalg.norm(lean), 1e-9)*size


def warm_start(agent, actions, stuck_steps, held_blocks=()):
    """Bring a reset servo agent to where it would be after executing actions (module docstring). held_blocks: the
    blocks at whose decision the recorded run saw a held box; a LossSafetyAgent gets its last release point from the
    last of them (its commanded wrist then)."""
    from assignment.training.data.cache import STRIDE
    held_blocks = set(held_blocks)
    for b in range(len(actions)//STRIDE):
        if b in held_blocks and hasattr(agent, 'release_xy'):
            agent.release_xy = agent.memory.change[:2].copy()
        if b in held_blocks and hasattr(agent, 'tz_xy'):
            agent.tz_xy = agent.memory.change[:2].copy()
        block = actions[b*STRIDE:(b+1)*STRIDE]
        for a in block:
            agent.memory.step(a)
            agent.stuck_memory.step(a)
        agent.wrist.append(agent.stuck_memory.change[:2])
        agent.open_steps = 0 if agent._closure() >= agent.closure_max else agent.open_steps+len(block)
    done = [s//STRIDE for s in stuck_steps if s < len(actions)]
    agent.last_stuck = done[-1] if done else None
    agent.prev_closure = agent._closure()
    agent.executed, agent.pending = None, None


def run(job):
    root, seed, branch, config, sample_seed, oracle, oracle_shift, record, kind = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.evaluate import make_agent
    start = time.time()
    with np.load(Path(root)/'episodes'/f'{seed}.npz') as f:
        actions, stuck = f['actions'], f['stuck_steps']
        truth = {k[6:]: f[k] for k in f.files if k.startswith('truth_')}
        proprio0, placed_rec = f['proprio'], f['placed']
        recorded = {k: f[k] for k in ('servo_variables',) if k in f.files}
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    info = {}
    for step in range(branch):
        _, _, _, _, info = env.step(actions[step])
        if any(not np.array_equal(env.env.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{seed}: the replay leaves the recorded object rows at control step {step+1}')
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.state_variables import nearest_box
    agent = make_agent(kind, POLICY, WORLD_MODEL, config)
    grasps = box_grasps(env.env, seed, full_grip=True)
    start_xy = truth['object_pose'][0, :, :2]

    def describe(b):
        """Box b now: tilted over 20 degrees, moved more than 1 cm since the reset, inside the goal zone."""
        row = env.env.history[-1]
        w, x, y, z = row['object_pose'][b, 3:]
        xy = row['object_pose'][b, :2]
        return dict(box=int(b), tilted=bool(np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1))) > 20),
                    moved=bool(np.linalg.norm(xy-start_xy[b]) > .01),
                    in_goal=bool((np.abs(xy-np.array([env.env.config.goal_x, env.env.config.goal_y])) <= env.half).all()))
    targets, was_approaching = [], False
    at_branch = [describe(b) for b in range(len(grasps))]
    agent.reset(seed+1_000_000*sample_seed)
    held_blocks = ()
    if 'servo_variables' in recorded:
        fresh = np.ones((len(actions)+STRIDE-1)//STRIDE, bool)
        for s in stuck:
            fresh[s//STRIDE+1:s//STRIDE+8] = False
        dec = np.flatnonzero(fresh)[:len(recorded['servo_variables'])]
        held_blocks = dec[recorded['servo_variables'][:, 6] > 0]
    warm_start(agent, actions[:branch], stuck, held_blocks)
    placed0 = int(info['placed'])
    members0 = env.members.copy()
    keys = list(truth)
    rows, proprio, placed = {k: list(truth[k][:branch+1]) for k in keys}, list(proprio0[:branch+1]), list(placed_rec[:branch])
    max_placed, first, placed_after = placed0, dict(attempt=None, lift=None, placed=None), None
    for step in range(branch, task.horizon):
        if step % STRIDE == 0:
            if oracle:
                agent.re_offset = upright_offset(env, grasps)
            if oracle_shift:
                agent.shift_override = lean_shift(env, np.linalg.norm(config['place_shift']))
            block = agent.step(np.concatenate(list(env.env.render()), axis=1))
            if agent.approach is not None and not was_approaching:
                b = nearest_box(env.env, grasps)
                targets.append(None if b is None else dict(step=step-branch, **describe(b)))
            was_approaching = agent.approach is not None
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        row = env.env.history[-1]
        if record:
            for k in keys:
                rows[k].append(row[k])
            proprio.append(env.env.proprio())
            placed.append(info['placed'])
        outside = ~env.members
        pressed = (row_hand_parts(row)[0] >= 2) & outside
        if first['attempt'] is None and pressed.any():
            first['attempt'] = step+1-branch
            first['attempt_box'] = describe(int(np.flatnonzero(pressed)[0]))
        held = row_lifted(row) & outside
        if first['lift'] is None and held.any():
            first['lift'] = step+1-branch
            first['lift_box'] = describe(int(np.flatnonzero(held)[0]))
        if info['placed'] > max_placed and first['placed'] is None:
            first['placed'] = step+1-branch
        max_placed = max(max_placed, int(info['placed']))
        if step+1-branch == AFTER:
            placed_after = int(info['placed'])
        if terminated or truncated:
            break
    end = agent.end()
    if record:
        from assignment.training.data.signals import events as label_events
        full = {k: np.stack(v) for k, v in rows.items()}
        found = label_events(full, env.goal, env.half)
        out = Path(record)/'episodes'
        out.mkdir(parents=True, exist_ok=True)
        placed = np.asarray(placed)
        np.savez_compressed(out/f'{seed}.npz', proprio=np.stack(proprio), placed=placed.astype(np.int8),
                            **{f'truth_{k}': v for k, v in full.items()}, **end)
        (out/f'{seed}.json').write_text(json.dumps(dict(
            scene_seed=seed, branch=branch, steps=len(placed), max_placed=int(placed.max()), final_count=int(placed[-1]),
            goal_xy=[float(v) for v in env.goal], goal_half_width=float(env.half),
            events=[{k: (int(v) if k != 'event' and not isinstance(v, bool) else v) for k, v in e.items()} for e in found])))
    env.close()
    return dict(seed=seed, branch=branch, steps=step+1-branch, placed_at_branch=placed0, max_placed=max_placed,
                placed_after=placed_after,
                final=int(info.get('count', 0)), first=first, targets=targets, boxes_at_branch=at_branch,
                members_at_branch=np.flatnonzero(members0).tolist(), approaches=int(len(end['servo_approaches'])),
                approach_ends=end['servo_approach_ends'].tolist(), seconds=round(time.time()-start, 1))


def tag(config):
    value = lambda v: Path(v).parent.name if isinstance(v, str) and '/' in v else v     # a path: its directory name
    return '_'.join(f'{k}{value(v)}' for k, v in sorted(config.items())
                    if k.startswith(('reapproach', 'place_', 'upright'))) or 'policy'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--configs', nargs='+', required=True, help='Servo agent keyword arguments as JSON')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--states', type=int, help='Only the first this many states')
    p.add_argument('--states-of', choices=('stall', 'press', 'place', 'drop', 'knock', 'air', 'next'), default='stall',
                   help='stall: stopped trying with the hand free; press: a grasp attempt pressing a box to the end')
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--kind', choices=('servo', 'safety', 'safety_loss', 'release_timing'), default='servo', help='As evaluate.py --kind')
    p.add_argument('--record', type=Path, help='Also save every episode (recorded prefix + branch) as diagnose_failures.py '
                   'does: truth rows, proprio, placed counts, events, the agent\'s end() arrays (one --configs only)')
    p.add_argument('--oracle-shift', action='store_true',
                   help='place_shift along the held box\'s true lean, with the size of place_shift (diagnosis only)')
    p.add_argument('--oracle', action='store_true', help='Re-approach with the true offset of the nearest upright box')
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    from assignment.training.planning.evaluate import init_worker
    # With --states, place takes at most 3 per tower size (the typical cases shown to the user).
    place = lambda root, n: place_states(root, n, per_level=3 if n else None)
    todo = dict(stall=states, press=press_states, place=place, drop=drop_states,
                knock=knock_states, air=air_states, next=next_states)[args.states_of](args.rollouts, args.states)
    if not todo:
        raise SystemExit(f'no stopped-trying states in {args.rollouts}')
    args.out.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in args.gpus.split(',')]
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(ctx.Value('i', 0), gpus)) as pool:
        for text in args.configs:
            config = json.loads(text)
            jobs = [(str(args.rollouts), s, b, config, args.sample_seed, args.oracle, args.oracle_shift,
                     None if args.record is None else str(args.record), args.kind) for s, b in todo]
            res = pool.map(run, jobs, chunksize=1)
            n = len(res)
            share = lambda key: sum(r['first'][key] is not None for r in res)/n
            lifts = [r['first']['lift'] for r in res if r['first']['lift'] is not None]
            summary = dict(config=config, states=n, attempt=share('attempt'), lift=share('lift'),
                           more_placed=sum(r['max_placed'] > r['placed_at_branch'] for r in res)/n,
                           more_placed_after=sum((r['placed_after'] or 0) > r['placed_at_branch'] for r in res)/n,
                           median_steps_to_lift=float(np.median(lifts)) if lifts else None,
                           median_steps_left=float(np.median([r['steps'] for r in res])),
                           approaches=sum(r['approaches'] > 0 for r in res)/n,
                           approach_ends=dict(Counter(e for r in res for e in r['approach_ends'])))
            (args.out/f'{tag(config)}{"-oracle" if args.oracle else ""}{"-oracleshift" if args.oracle_shift else ""}.json').write_text(json.dumps(dict(summary=summary, states=res), indent=1))
            print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
