"""Expert labels and candidate variables on the states of closed-loop rollouts (Experiment 3.6, step 1).

Every episode of --rollouts (collect_rollouts.py) is replayed from its scene seed and executed actions; the object
rows must come out as recorded. At every --every-th frame f (control step 5 f) the expert of the slot-order
demonstrations (ScriptedStackPolicy with recovery, order_rule='slot', full_grip=True) is started in that state with
scripted.resume_script (--commit-radius: it continues a descent under way on the box the wrist is over;
--lower-radius: it continues a placement under way) and run
for one block (5 control steps) on the side; the simulator is then put back and the replay goes on.

Per episode, --out/episodes/<seed>.npz:
  frame (n,)           frames with a label
  label (n, 5, 25)     the expert's actions
  phase (n,)           the expert's phase when it starts (after select)
  box (n,)             the box it handles (-1: none)
  variables (n, 7)     state_variables.from_env with that box as the target
  stable (n,)          boxes in the stable structure
  nearest (n,), nearest_m (n,)   the remaining box whose grasp pose is horizontally nearest the wrist, and how far
  meta                 JSON: scene seed, frames tried, frames without a label by reason
A frame gets no label when the expert has nothing left to do (done), stops within the block (stopped), or with
the wrist within --commit-radius of the grasp pose of a box other than its own (other_box,
collect_dagger.over_other_box), as relabel_dagger.py does.

--check N instead checks the labels on the expert's own states: the expert runs N training scenes from the
reset (no noise, as the noise-free demonstrations), and at every --every-th frame a freshly started expert
(resume_script, as above) gives its block, which is compared with the block the running expert then executes.
Written to --out/check.json: per phase of the running expert, frames, frames where the blocks differ (any action
by more than 1e-6), mean absolute difference, and how often the fresh expert starts in another phase. by_group adds,
per phase of the running expert (by_phase) and per kind of state as finetune_student.py names the student's states
(by_kind, and by_kind_phase per kind and phase of the running expert: the fresh expert's phase, with 'clear' split into 'rise' and 'high' and 'descend' into 'descend' and
'descend_high' by whether the wrist is low, i.e. below its reset height less 3 mm), the mean absolute difference and
the frames that differ for the wrist's horizontal actions, its height and the fingers separately.

  PYTHONPATH=. python scripts/test/variable_labels.py --rollouts dataset/self-rollouts-self-collected/t1-stuck \\
      --out dataset/variable-labels-self-collected/t1-stuck --every 18 --workers 8
  PYTHONPATH=. python scripts/test/variable_labels.py --check 50 --start-seed 650000 \\
      --out dataset/variable-labels-self-collected/check --every 6 --workers 8
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

SCRIPT = dict(order_rule='slot', full_grip=True)
TOL = 1e-6
GROUPS = dict(wrist_xy=[0, 1], wrist_z=[2], fingers=list(range(3, 25)))
LOW_MARGIN_M = .003        # as finetune_student.py


def scene(seed):
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.max_steps = 10**9
    return env, box_grasps(env.env, seed, full_grip=True)


def fresh_block(sim, seed, grasps, radius, lower):
    """(reason, None) or (None, dict) for the expert started in the current state; steps `sim` (restore after)."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import over_other_box
    from assignment.training.data.scripted import resume_script
    from assignment.training.data.state_variables import from_env
    script = resume_script(sim, seed, commit_radius=radius, grasps=grasps, lower_radius=lower, **SCRIPT)
    if script.phase == 'select':
        script.select(sim)
    if script.done:
        return 'done', None
    if over_other_box(sim, script, grasps, radius):
        return 'other_box', None
    wrist, pose = sim.data.qpos[sim.qids[:2]], sim.history[-1]['object_pose']
    near = {b: float(np.linalg.norm(wrist-(pose[b, :3]-grasps[b][0])[:2])) for b in script.order[script.cursor:]}
    nearest = min(near, key=near.get)
    out = dict(phase=script.phase, box=int(script.index), variables=from_env(sim, int(script.index), grasps),
               stable=len(sim.score()['object_indices']), nearest=int(nearest), nearest_m=near[nearest])
    actions = []
    for _ in range(STRIDE):
        action = script.action(sim, sim.elapsed_steps)[0]
        if action is None:
            return 'stopped', None
        sim.step(action)
        actions.append(action)
    out['label'] = np.asarray(actions, np.float32)
    return None, out


def label_episode(job):
    src, dst, every, radius, lower = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import restore, snapshot
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(Path(src).with_suffix('.json').read_text())
    seed, steps = meta['scene_seed'], meta['steps']
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    env, grasps = scene(seed)
    sim = env.env
    rows, kept, skipped = [dict(sim.history[-1])], defaultdict(list), Counter()
    for step in range(steps):
        if step % (STRIDE*every) == 0:
            saved = snapshot(sim)
            reason, out = fresh_block(sim, seed, grasps, radius, lower)
            restore(sim, saved['state'], saved['targets'], step, rows)
            if reason:
                skipped[reason] += 1
            else:
                kept['frame'].append(step//STRIDE)
                for k, v in out.items():
                    kept[k].append(v)
        env.step(d['actions'][step])
        rows.append(dict(sim.history[-1]))
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{src}: the replay leaves the recorded object rows at control step {step+1}')
    env.close()
    if not kept:
        raise RuntimeError(f'{src}: no frame got a label')
    tried = len(range(0, steps, STRIDE*every))
    info = dict(scene_seed=seed, tried=tried, labelled=len(kept['frame']), skipped=dict(skipped), every=every,
                commit_radius=radius, lower_radius=lower, script=SCRIPT, rollout=src)
    arrays = {k: np.asarray(v) for k, v in kept.items()}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **arrays, meta=np.array(json.dumps(info)))
    return info


def check_episode(job):
    seed, every, radius, lower = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import restore, snapshot
    from assignment.training.data.scripted import ScriptedStackPolicy, reset_height
    env, grasps = scene(seed)
    sim = env.env
    script = ScriptedStackPolicy(sim, 'nominal', seed, recovery=True, **SCRIPT)
    rows, pending, out = [dict(sim.history[-1])], None, []
    for step in range(1795):
        if step % (STRIDE*every) == 0:
            phase = script.phase
            low = bool(sim.data.qpos[sim.qids[2]] < reset_height(sim)-LOW_MARGIN_M)
            saved = snapshot(sim)
            reason, fresh = fresh_block(sim, seed, grasps, radius, lower)
            restore(sim, saved['state'], saved['targets'], step, rows)
            pending = (phase, low, reason, fresh, [])
        action, _ = script.action(sim, sim.elapsed_steps)
        if action is None:
            break
        if pending is not None:
            pending[4].append(np.asarray(action, np.float32))
            if len(pending[4]) == STRIDE:
                phase, low, reason, fresh, running = pending
                gap = None if fresh is None else np.abs(fresh['label']-np.asarray(running))
                out.append(dict(phase=phase, low=low, reason=reason,
                                fresh_phase=None if fresh is None else fresh['phase'],
                                diff=None if gap is None else float(gap.max()),
                                mean_abs=None if gap is None else float(gap.mean()),
                                groups=None if gap is None else {g: (float(gap[:, c].mean()), float(gap[:, c].max()))
                                                                 for g, c in GROUPS.items()}))
                pending = None
        _, _, terminated, truncated, _ = env.step(action)
        rows.append(dict(sim.history[-1]))
        if terminated or truncated:
            break
    env.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rollouts', type=Path, help='Directory of collect_rollouts.py')
    p.add_argument('--check', type=int, help='Check the labels on the expert\'s own states in this many scenes')
    p.add_argument('--start-seed', type=int, default=650000, help='--check: first scene (training split)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--every', type=int, default=18, help='Label every this many frames')
    p.add_argument('--commit-radius', type=float, default=.03)
    p.add_argument('--lower-radius', type=float, help='resume_script lower_radius (m); default: never')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    if (args.rollouts is None) == (args.check is None):
        raise ValueError('give exactly one of --rollouts and --check')
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    if args.check:
        from assignment.training.data.signals import scene_split
        seeds, seed = [], args.start_seed
        while len(seeds) < args.check:
            if scene_split(seed) == 'train':
                seeds.append(seed)
            seed += 1
        rows = []
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            for r in pool.map(check_episode, [(s, args.every, args.commit_radius, args.lower_radius) for s in seeds]):
                rows += r
        table = {}
        for phase in sorted({r['phase'] for r in rows}):
            sub = [r for r in rows if r['phase'] == phase]
            lab = [r for r in sub if r['diff'] is not None]
            table[phase] = dict(frames=len(sub), labelled=len(lab),
                                no_label=dict(Counter(r['reason'] for r in sub if r['reason'])),
                                differ=sum(r['diff'] > TOL for r in lab),
                                mean_abs=float(np.mean([r['mean_abs'] for r in lab])) if lab else None,
                                other_phase=dict(Counter(r['fresh_phase'] for r in lab if r['fresh_phase'] != phase)))
        def by_group(sub):
            return {g: dict(mean_abs=float(np.mean([r['groups'][g][0] for r in sub])),
                            differ=sum(r['groups'][g][1] > TOL for r in sub)) for g in GROUPS}

        def kind(r):
            split = dict(clear=('rise', 'high'), descend=('descend', 'descend_high'))
            return split[r['fresh_phase']][0 if r['low'] else 1] if r['fresh_phase'] in split else r['fresh_phase']

        lab = [r for r in rows if r['diff'] is not None]
        groups = dict(by_phase={ph: dict(frames=len(sub), **by_group(sub)) for ph in sorted({r['phase'] for r in lab})
                                for sub in [[r for r in lab if r['phase'] == ph]]},
                      by_kind={k: dict(frames=len(sub), running_phase=dict(Counter(r['phase'] for r in sub)),
                                       **by_group(sub)) for k in sorted({kind(r) for r in lab})
                               for sub in [[r for r in lab if kind(r) == k]]},
                      by_kind_phase={f'{k}/{ph}': dict(frames=len(sub), **by_group(sub))
                                     for k, ph in sorted({(kind(r), r['phase']) for r in lab})
                                     for sub in [[r for r in lab if kind(r) == k and r['phase'] == ph]]})
        report = dict(scenes=len(seeds), seeds=[seeds[0], seeds[-1]], every=args.every,
                      commit_radius=args.commit_radius, lower_radius=args.lower_radius, script=SCRIPT, by_phase=table,
                      by_group=groups)
        (args.out/'check.json').write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return
    files = sorted(args.rollouts.glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {args.rollouts}')
    jobs = [(str(f), str(args.out/'episodes'/f.name), args.every, args.commit_radius, args.lower_radius) for f in files
            if not (args.out/'episodes'/f.name).exists()]
    total, skipped = Counter(), Counter()
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        for i, r in enumerate(pool.map(label_episode, jobs)):
            total.update(dict(tried=r['tried'], labelled=r['labelled']))
            skipped.update(r['skipped'])
            if (i+1) % 20 == 0 or i+1 == len(jobs):
                print(json.dumps(dict(done=i+1, of=len(jobs), **total, skipped=skipped)), flush=True)
    summary = dict(rollouts=str(args.rollouts), episodes=len(files), labelled_now=len(jobs), every=args.every,
                   commit_radius=args.commit_radius, lower_radius=args.lower_radius, script=SCRIPT, **total,
                   skipped=skipped)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
