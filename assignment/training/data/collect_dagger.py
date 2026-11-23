"""Collect DAgger data: the student policy runs closed-loop and the scripted controller labels the states it reaches.

The student is the one-sample policy without planning (LatentPolicyAgent with its defaults: 16 blocks generated,
1 executed; with --proprio the ProprioPolicyAgent, for a policy that also takes the proprioception of the frame),
seeded per scene as in the no-planning evaluation. The expert is the scripted controller started
from the current state (scripted.resume_script). Every episode gives two kinds of labelled frames:

  takeover  When the placed count has not risen above its previous peak for --stall control steps, the expert
            really takes control. It hands control back at the first block boundary after it has verified one
            more placement, after --takeover control steps, or when it stops by itself (nothing left that it can
            pick up, or its retries are used up; it may then have produced no action at all). The frames of the
            takeover are labelled with the actions the expert executed from there on; blocks after the hand-back
            are masked.
  branch    At a random fraction --label-fraction of the frames at which the student is in control, the simulator
            state is saved. After the episode each saved state is restored, a freshly started expert runs HORIZON
            blocks from it, and its actions are the label of that frame. The episode itself is not affected.

Frames inside a grasp attempt get no label. An attempt is the one of signals.events: from grasp_attempt until the
box has left the hand (grasp_failure, or the placement/drop of a box that was lifted). A freshly started expert
does not continue a grasp in progress: its close and release phases are timed from their start, and it opens the
hand first unless the box is already in the air. So branch frames inside any attempt are skipped, and takeover
frames inside an attempt that began under student control are skipped. The saved states of skipped branch frames
are kept in the file, so they can be labelled later without running the student again.

Expert options. By default a freshly started expert rises to its clear height and goes to the next box of its
plan, whatever the hand was doing; labelled that way the student stopped grasping (Experiment, DAgger round 1).
With --commit-radius R the expert continues a descent on the box the hand is over (scripted.resume_script: the
wrist below its reset height and within R of the box's grasp pose). Higher up it still follows its plan, as in
its demonstrations, so a frame at which the wrist is within R of a remaining box that the expert is not going to
gets no label of either kind: no label takes the hand away from a box it is over. --settle leaves out the branch
frames right after a grasp attempt, when the controller would wait for the released box to settle and a freshly
started one does not. relabel_dagger.py applies the same rules to the saved states of an existing data set.

One file per episode, <out>/episodes/<scene seed>.npz (F frames, T control steps, N labelled frames, S saved states):
  latents (F, dim) float16, proprio (F, 75)      as in collect_script.py
  executed (T, 25), source (T,) int8             action sent to the simulator; 0 student, 1 expert, 2 expert stopped
                                                 (zero action until the next block boundary)
  placed (T,) int8                               placed count after every control step
  sample_frame (N,), sample_kind (N,) int8       labelled frame and its kind: 0 branch, 1 takeover
  sample_labels (N, HORIZON, STRIDE*25)          expert actions of the blocks that follow the frame
  sample_mask (N, HORIZON) bool                  blocks that carry a label
  snap_frame (S,), snap_state (S, n), snap_targets (S, 25)
                                                 every saved state (simulator integration state, actuator targets)
  truth_<key> (T+1, ...)                         simulator rows of every control step; rows t-30..t are the score
                                                 history of the state saved at control step t
  meta                                           JSON string: scene seed, takeovers, events, counts

An episode can have no labelled frame (N = 0) or no saved state (S = 0); its arrays are then empty.

Episodes that already exist are skipped, so an interrupted run can be restarted with the same command.

  python -m assignment.training.data.collect_dagger --policy outputs/train/ft-script/policy.pt \
      --out dataset/dagger-self-collected/round1/train --split train --start-seed 610000 --scenes 300
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

STUDENT, EXPERT, STOPPED = 0, 1, 2
BRANCH, TAKEOVER = 0, 1
_agent = {}


def init_worker():
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


def snapshot(sim):
    """Simulator integration state and actuator targets (the step counter is the frame's control step)."""
    import mujoco
    from assignment.training.data.task import STATE_SPEC
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC), np.float64)
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return dict(state=state, targets=sim.targets.copy())


def restore(sim, state, targets, step, rows):
    """Put `sim` at a saved state of control step `step`; rows are the simulator rows of control steps 0..step."""
    import mujoco
    from assignment.training.data.task import STATE_SPEC
    mujoco.mj_setState(sim.model, sim.data, state, STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    sim.targets = targets.copy()
    sim.data.ctrl[:] = sim.targets
    sim.elapsed_steps = step
    sim.status, sim.stop_reason, sim.finalization_steps = 'running', None, 0
    sim.data.warning.number[:] = 0
    sim.history.clear()
    sim.history.extend(rows[max(0, step+1-sim.history.maxlen):step+1])


def expert_blocks(sim, seed, blocks, commit_radius=None, grasps=None):
    """Actions of a freshly started expert over the next `blocks` blocks from the current state of `sim`, and
    the mask of the blocks it completed (it can stop early; with nothing to do no block is complete).
    With commit_radius (and grasps = scripted.box_grasps of the scene) the result is None, and the simulator is
    not stepped, when the expert would go to another box than the one the wrist is over (over_other_box)."""
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.scripted import resume_script
    script = resume_script(sim, seed, commit_radius=commit_radius, grasps=grasps)
    if commit_radius is not None:
        if script.phase == 'select':
            script.select(sim)
        if not script.done and over_other_box(sim, script, grasps, commit_radius):
            return None
    actions = np.zeros((blocks*STRIDE, RAW_ACTION_DIM), np.float32)
    done = 0
    for t in range(blocks*STRIDE):
        action = script.action(sim, sim.elapsed_steps)[0]
        if action is None:
            break
        sim.step(action)
        actions[t] = action
        done = t+1
    return actions.reshape(blocks, -1), np.arange(blocks) < done//STRIDE


def over_other_box(sim, script, grasps, radius):
    """The wrist is horizontally within `radius` of the grasp pose of a remaining box that is not the box `script`
    (after its select()) is handling. grasps: scripted.box_grasps of the scene."""
    wrist, pose = sim.data.qpos[sim.qids[:2]], sim.history[-1]['object_pose']
    near = {b: float(np.linalg.norm(wrist-(pose[b, :3]-grasps[b][0])[:2])) for b in script.order[script.cursor:]}
    box = min(near, key=near.get)
    return near[box] < radius and box != script.index


def recorded_expert(meta):
    """commit_radius of the expert that executed the takeovers of an episode. Episodes written before the expert
    options existed used the default expert (None); a relabelled episode keeps it in takeover_commit_radius."""
    return meta.get('takeover_commit_radius', meta.get('commit_radius'))


def attempt_spans(found, source):
    """[(start, end, by_student)] in control steps for every grasp attempt of signals.events: from the
    grasp_attempt until the box has left the hand, or to the end of the episode. A new attempt on a box whose
    earlier attempt has no end event (it was grasped again before the release settled) extends that attempt.
    by_student: the control step that led to the first contact was not the expert's."""
    spans, start = [], {}
    for e in found:
        if e['event'] == 'grasp_attempt':
            start.setdefault(e['object'], e['step'])
        elif e['event'] in ('grasp_failure', 'placement', 'drop') and e['object'] in start:
            spans.append((start.pop(e['object']), e['step']))
    spans += [(s, len(source)+1) for s in start.values()]
    return [(s, e, bool(source[max(s-1, 0)] != EXPERT)) for s, e in spans]


def record(job):
    seed, out, policy, model, opts, horizon = job
    path = Path(out)/'episodes'/f'{seed}.npz'
    if path.exists():
        with np.load(path) as f:
            return json.loads(str(f['meta']))
    import torch
    torch.set_num_threads(1)
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.data.recording import derived_seed
    from assignment.training.data.scripted import box_grasps, resume_script
    from assignment.training.data.signals import events, scene_split
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.agent import LatentPolicyAgent
    from assignment.training.planning.proprio_agent import ProprioPolicyAgent
    start = time.time()
    if (policy, model) not in _agent:
        _agent.clear()
        _agent[policy, model] = (ProprioPolicyAgent if opts['proprio'] else LatentPolicyAgent)(policy, 'cuda', world_model=model)
    agent = _agent[policy, model]
    blocks = agent.policy.cfg.horizon
    agent.reset(seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    if opts['proprio']:
        agent.begin(env, seed)
    sim = env.env
    sim.resolution = 128
    rng = np.random.default_rng(derived_seed('dagger', seed, 'label-frames'))
    grasps, radius, leaving = box_grasps(sim, seed), opts['commit_radius'], set()
    rows, latents, proprio, executed, source, placed, snaps, takeovers = [sim.history[-1]], [], [], [], [], [], [], []
    script, peak, progress, info = None, 0, 0, dict(placed=0)
    for step in range(horizon):
        if step % STRIDE == 0:
            block = agent.step(np.concatenate(list(sim.render()), axis=1))
            latents.append((agent.history[-1]*agent.z_std+agent.z_mean).cpu().numpy())
            proprio.append(sim.proprio())
            if info['placed'] > peak:
                peak, progress = info['placed'], step
            if script is not None and (script.done or script.cursor > takeovers[-1]['cursor']
                                       or step-takeovers[-1]['start'] >= opts['takeover']):
                takeovers[-1].update(end=step, placed_end=int(info['placed']), stopped=bool(script.done))
                script, progress = None, step
            elif script is None and step-progress >= opts['stall']:
                script = resume_script(sim, seed, commit_radius=radius, grasps=grasps)
                takeovers.append(dict(start=step, cursor=int(script.cursor), placed_start=int(info['placed'])))
            if script is None and rng.random() < opts['label_fraction']:
                snaps.append(dict(frame=step//STRIDE, **snapshot(sim)))
            if script is not None and radius is not None:
                if script.phase == 'select':
                    script.select(sim)
                if not script.done and over_other_box(sim, script, grasps, radius):
                    leaving.add(step//STRIDE)
        if script is None:
            action, who = block[step % STRIDE], STUDENT
        else:
            action, who = script.action(sim, sim.elapsed_steps)[0], EXPERT
            if action is None:
                action, who = np.zeros(RAW_ACTION_DIM, np.float32), STOPPED
        _, _, terminated, truncated, info = env.step(action)
        rows.append(sim.history[-1])
        executed.append(action)
        source.append(who)
        placed.append(info['placed'])
        if terminated or truncated:
            break
    steps = len(executed)
    if script is not None:
        takeovers[-1].update(end=steps, placed_end=int(info['placed']), stopped=bool(script.done))
    executed, source, placed = np.asarray(executed, np.float32), np.asarray(source, np.int8), np.asarray(placed)
    truth = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    found = events(truth, env.goal, env.half)
    spans = attempt_spans(found, source)
    inside = lambda step, student_only: any(s <= step < e and (by_student or not student_only)
                                            for s, e, by_student in spans)
    frame, kind, labels, mask = [], [], [], []
    # takeover frames: the expert's own actions from the frame on, up to the hand-back
    expert = np.zeros(steps+blocks*STRIDE, bool)
    expert[:steps] = source == EXPERT
    padded = np.concatenate([executed, np.zeros((blocks*STRIDE, RAW_ACTION_DIM), np.float32)])
    for f in range(len(latents)):
        s = f*STRIDE
        valid = np.cumprod(expert[s:s+blocks*STRIDE].reshape(blocks, STRIDE).all(1)).astype(bool)
        if valid[0] and not inside(s, True) and f not in leaving:
            frame.append(f)
            kind.append(TAKEOVER)
            labels.append(padded[s:s+blocks*STRIDE].reshape(blocks, -1)*valid[:, None])
            mask.append(valid)
    # branch frames: a fresh expert from every saved student state outside the grasp attempts
    sim.max_steps = 10**9           # a branch near the end of the episode must not trigger the time-limit stop
    skipped = empty = other = 0
    for snap in snaps:
        s = snap['frame']*STRIDE
        if inside(s, False) or any(e <= s < e+opts['settle'] for _, e, _ in spans):
            skipped += 1
            continue
        restore(sim, snap['state'], snap['targets'], s, rows)
        label = expert_blocks(sim, seed, blocks, radius, grasps)
        if label is None:
            other += 1
            continue
        label, valid = label
        if not valid[0]:
            empty += 1
            continue
        frame.append(snap['frame'])
        kind.append(BRANCH)
        labels.append(label*valid[:, None])
        mask.append(valid)
    state_size = len(snapshot(sim)['state'])
    env.close()
    kind = np.asarray(kind, np.int8)
    peak = int(placed.max())
    meta = dict(scene_seed=int(seed), split=scene_split(seed), policy=policy, control_steps=steps, frames=len(latents),
                max_placed=peak, stage_steps=[int(np.argmax(placed >= k))+1 for k in range(1, peak+1)],
                takeovers=takeovers, expert_steps=int((source != STUDENT).sum()),
                samples=dict(branch=int((kind == BRANCH).sum()), takeover=int((kind == TAKEOVER).sum())),
                saved_states=len(snaps), saved_in_attempt=skipped, saved_without_expert_action=empty,
                saved_over_other_box=other, takeover_frames_over_other_box=len(leaving),
                attempts=[dict(start=int(s), end=int(e), by_student=b) for s, e, b in spans],
                events=[{k: (int(v) if k != 'event' and not isinstance(v, bool) else v) for k, v in e.items()}
                        for e in found], **opts, seconds=round(time.time()-start, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp, latents=np.stack(latents).astype(np.float16), proprio=np.stack(proprio), executed=executed, source=source,
        placed=placed.astype(np.int8), sample_frame=np.asarray(frame, np.int32), sample_kind=kind,
        sample_labels=np.asarray(labels, np.float32).reshape(len(frame), blocks, STRIDE*RAW_ACTION_DIM),
        sample_mask=np.asarray(mask, bool).reshape(len(frame), blocks),
        snap_frame=np.asarray([s['frame'] for s in snaps], np.int32),
        snap_state=np.asarray([s['state'] for s in snaps]).reshape(len(snaps), state_size),
        snap_targets=np.asarray([s['targets'] for s in snaps]).reshape(len(snaps), RAW_ACTION_DIM),
        **{f'truth_{k}': v for k, v in truth.items()}, meta=np.array(json.dumps(meta)))
    tmp.replace(path)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True, help='Student policy checkpoint')
    p.add_argument('--proprio', action='store_true', help='The policy also takes the proprioception of the frame')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default='checkpoints/jepa/smwm-c3/model.pt', help='World model whose encoder gives the latents')
    p.add_argument('--split', default='train', choices=('train', 'val', 'test'))
    p.add_argument('--start-seed', type=int, required=True,
                   help='Scenes of the split are counted from here; use a range no other data set was collected in')
    p.add_argument('--scenes', type=int, default=300)
    p.add_argument('--stall', type=int, default=500,
                   help='The expert takes over when the placed count has not risen above its peak for this many control steps')
    p.add_argument('--takeover', type=int, default=500, help='Longest takeover in control steps')
    p.add_argument('--label-fraction', type=float, default=.5,
                   help='Fraction of the frames under student control whose state is saved for a branch label')
    p.add_argument('--commit-radius', type=float, default=None,
                   help='Expert option (scripted.resume_script): continue with the remaining box whose grasp pose is '
                        'within this horizontal distance (m) of the wrist. Default: the next box of its plan')
    p.add_argument('--settle', type=int, default=0,
                   help='No branch label for this many control steps after the end of a grasp attempt')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    args.out.mkdir(parents=True, exist_ok=True)
    opts = dict(stall=args.stall, takeover=args.takeover, label_fraction=args.label_fraction,
                commit_radius=args.commit_radius, settle=args.settle, proprio=args.proprio)
    jobs = [(s, str(args.out), args.policy, args.model, opts, args.horizon) for s in seeds]
    t0, metas = time.time(), []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_worker) as pool:
        for m in pool.map(record, jobs):
            metas.append(m)
            if len(metas) % 10 == 0 or len(metas) == len(jobs):
                print(json.dumps(dict(done=len(metas), of=len(jobs), elapsed=round(time.time()-t0))), flush=True)
    peak = np.array([m['max_placed'] for m in metas])
    total = lambda key: int(sum(m[key] for m in metas))
    summary = dict(episodes=len(metas), split=args.split, seeds=[seeds[0], seeds[-1]], policy=args.policy, model=args.model,
                   **opts, frames=total('frames'),
                   samples={k: int(sum(m['samples'][k] for m in metas)) for k in ('branch', 'takeover')},
                   saved_states=total('saved_states'), saved_in_attempt=total('saved_in_attempt'),
                   saved_without_expert_action=total('saved_without_expert_action'),
                   takeovers_per_episode=float(np.mean([len(m['takeovers']) for m in metas])),
                   episodes_with_takeover=float(np.mean([len(m['takeovers']) > 0 for m in metas])),
                   expert_step_share=total('expert_steps')/total('control_steps'),
                   # with the expert's help: not a measure of the student
                   mean_max_placed_with_takeovers=float(peak.mean()),
                   reached_with_takeovers={f'>={k}': float((peak >= k).mean()) for k in range(1, 5)},
                   mean_seconds=float(np.mean([m['seconds'] for m in metas])), wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
