"""Stage 5. Closed-loop evaluation of the latent policy and goal-conditioned planner.

Every STRIDE=5 control steps, the front and side wrist cameras are rendered at 128 px
with EGL, tiled horizontally into a (128, 256, 3) frame, and passed to the agent, which
returns the next 5 raw actions. Each --configs entry is a JSON object of agent keyword
arguments; every (checkpoint, config, sample_seed) tuple writes its own JSON report.

--record (off by default; it changes neither the episodes nor the report) also saves every episode for offline
analysis, as scripts/test/diagnose_failures.py does: <out-dir>/record/<report name>/episodes/<scene seed>.npz with the
simulator's object rows of every control step (truth_*, row 0 the reset), proprio, the executed actions, the placed
count after every step and the agent's end() arrays, and <scene seed>.json with the episode's result, goal zone and events
(signals.events). The agent reads none of it.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time

import numpy as np

_worker = {}
_goals = {}


def summarize(results, target):
    n = len(results)
    hist = Counter(min(r['max_placed'], target) for r in results)
    return dict(episodes=n, success=sum(r['success'] for r in results)/n,
                reached={f'placed>={k}': sum(r['max_placed'] >= k for r in results)/n for k in range(1, target+1)},
                max_placed_hist={str(k): hist[k] for k in sorted(hist)},
                grasped=sum(r['grasp_steps'] > 0 for r in results)/n,
                lifted=sum(r['lifted_steps'] >= 5 for r in results)/n,
                mean_steps_success=(float(np.mean([r['steps'] for r in results if r['success']]))
                                    if any(r['success'] for r in results) else None),
                ground_fall_episodes=sum(r['ground_falls'] > 0 for r in results)/n)


def code_version():
    """Git commit of this checkout, with a -dirty suffix if tracked files are modified."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ('-dirty' if dirty else '')


def init_worker(counter, gpus):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)


def make_agent(kind, checkpoint, world_model, config):
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in _worker:
        _worker.clear()
        from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if kind == 'df':
            _worker[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'goal':
            _worker[key] = GoalPlanningAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'command':
            from assignment.training.planning.command_agent import CommandPolicyAgent
            _worker[key] = CommandPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'subgoal':
            from assignment.training.planning.subgoal_agent import SubgoalPolicyAgent
            _worker[key] = SubgoalPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'align':
            from assignment.training.planning.align_agent import AlignPolicyAgent
            _worker[key] = AlignPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'servo':
            from assignment.training.planning.servo_agent import ServoAlignAgent
            _worker[key] = ServoAlignAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'safety':
            from assignment.training.planning.safety_agent import SafetyAgent
            _worker[key] = SafetyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'safety_loss':
            from assignment.training.planning.safety_agent import LossSafetyAgent
            _worker[key] = LossSafetyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'release_timing':
            from assignment.training.planning.safety_agent import ReleaseTimingAgent
            _worker[key] = ReleaseTimingAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'wmselect':
            from assignment.training.planning.wm_select_agent import WMSelectAgent
            _worker[key] = WMSelectAgent(checkpoint, 'cuda', **kwargs)
        else:
            raise ValueError(kind)
    return _worker[key]


def scene_goal_frames(path, seed):
    """The scene's subgoal sequence and its initial frame."""
    if _goals.get('path') != path:
        with np.load(path) as f:
            _goals.clear()
            _goals.update(path=path, data={k: f[k] for k in f.files})
            _goals['row'] = {s: i for i, s in enumerate(_goals['data']['seeds'].tolist())}
    d, i = _goals['data'], _goals['row'][seed]
    if 'sub_frames' not in d:
        raise ValueError(f"{path} has no dense subgoals; regenerate it with goals.py --every N")
    return d['sub_frames'][i, :d['sub_count'][i]], d['init_frames'][i]


def run_episode(job):
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed, record = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    agent = make_agent(kind, checkpoint, world_model, config)
    episode_seed = seed + 1_000_000*sample_seed
    goal_frames = None
    if kind == 'goal':
        goal_frames, init_frame = scene_goal_frames(goals, seed)
        agent.reset(goal_frames, init_frame, episode_seed)
    else:
        agent.reset(episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    max_placed, first_placement, ground, info, success = 0, None, 0, {}, False
    touched = lifted = 0
    stage_steps = []
    frames, start, agent_s = [], time.time(), 0.
    if record:
        keys = [k for k in env.env.history[-1] if k.startswith('object_')]
        rows, proprio, placed, actions = [{k: env.env.history[-1][k] for k in keys}], [env.env.proprio()], [], []
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            if video:
                frames.append(frame if goal_frames is None else
                              np.concatenate([frame, goal_frames[min(agent.index, len(goal_frames)-1)]], axis=0))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        ground += info['ground']
        row = env.env.history[-1]
        if record:
            actions.append(block[step % STRIDE])
            rows.append({k: row[k] for k in keys})
            proprio.append(env.env.proprio())
            placed.append(info['placed'])
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step+1
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    goal_xy, half = env.goal, env.half
    env.close()
    if video:
        from assignment.training.data.recording import write_video
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(video), [f[None] for f in frames], STRIDE)
    goal_info = dict(goal_index=agent.index, goals=len(goal_frames)) if kind == 'goal' else {}
    result = dict(scene_seed=seed, success=success, steps=step+1, max_placed=int(max_placed), **goal_info,
                final_count=int(info.get('count', 0)), first_placement_step=first_placement, ground_falls=int(ground),
                grasp_steps=int(touched), lifted_steps=int(lifted), stage_steps=stage_steps, agent_s=round(agent_s, 1),
                seconds=round(time.time()-start, 1))
    if record:
        from assignment.training.data.signals import events
        truth = {k: np.stack([r[k] for r in rows]) for k in keys}
        found = events(truth, goal_xy, half)
        out = Path(record)/'episodes'
        out.mkdir(parents=True, exist_ok=True)
        end = agent.end() if hasattr(agent, 'end') else {}
        np.savez_compressed(out/f'{seed}.npz', proprio=np.stack(proprio), placed=np.asarray(placed, np.int8),
                            actions=np.asarray(actions, np.float32), **end,
                            **{f'truth_{k}': v for k, v in truth.items()})
        (out/f'{seed}.json').write_text(json.dumps(dict(
            result, sample_seed=sample_seed, goal_xy=[float(v) for v in goal_xy], goal_half_width=float(half),
            events=[{k: (int(v) if k != 'event' and not isinstance(v, bool) else v) for k, v in e.items()} for e in found])))
    return result


def tag(config):
    # Path values (e.g. an estimator) keep their last two parts, with '-' for '/', so the tag stays one file name.
    # A tag longer than 150 characters (the file name would pass the 255-byte limit) becomes a hash of the config;
    # the report keeps the config itself.
    value = lambda v: '-'.join(Path(v).parts[-2:]) if isinstance(v, str) and '/' in v else v
    out = '_'.join(f'{k}{value(v)}' for k, v in sorted(config.items())) or 'default'
    return out if len(out) <= 150 else 'config-'+hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoints', nargs='+', type=Path)
    p.add_argument('--world-model', type=Path, default=None,
                   help="Optional world-model checkpoint path (overrides info['encoder'] in the policy checkpoint)")
    p.add_argument('--kind', choices=('df', 'goal', 'command', 'subgoal', 'align', 'servo', 'wmselect', 'safety', 'safety_loss', 'release_timing'), default='df',
                   help='df: one-sample policy; goal: planner with subgoals; command: one-sample policy that also '
                        'reads its memory of its own commands (finetune_dagger.py --command); subgoal: one-sample '
                        'policy conditioned on subgoals it generates from the first frame (finetune_goal.py); '
                        'align: one-sample policy with the estimated alignment offset (finetune_align.py); servo: '
                        'align plus the horizontal wrist correction from the estimated offsets (servo_agent.py); '
                        'wmselect: servo plus world-model candidate selection in the grasp and place phases '
                        '(wm_select_agent.py); safety: servo plus the world-model safety check (safety_agent.py); safety_loss: the same with the tower-loss head, near the tower only; release_timing: when to let go on the tower, by the world model (safety_agent.py)')
    p.add_argument('--goals', type=Path, default=None, help='goals.npz from assignment.training.planning.goals (--kind goal)')
    p.add_argument('--configs', nargs='+', default=['{}'], help='JSON agent kwargs, e.g. {"generate": 16, "execute": 1}')
    p.add_argument('--split', default='val')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--videos', type=int, default=0, help='Write preview videos for the first N scenes')
    p.add_argument('--sample-seeds', type=int, nargs='+', default=[0],
                   help='Policy sampler seeds; each episode is seeded with scene_seed + 1e6 * sample_seed, '
                        'and every sample seed gets its own report')
    p.add_argument('--gpus', default='0',
                   help='Comma-separated physical GPU ids; each worker sets CUDA_VISIBLE_DEVICES to one of them')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out-dir', type=Path, default=None, help='Defaults to <checkpoint dir>/eval')
    p.add_argument('--record', action='store_true', help='Also save every episode for offline analysis (module docstring)')
    args = p.parse_args()
    if args.kind == 'goal' and args.goals is None:
        p.error('--kind goal requires --goals')
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    task = dict(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    wm = str(args.world_model) if args.world_model else None
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        for checkpoint in args.checkpoints:
            for config in map(json.loads, args.configs):
                for sample_seed in args.sample_seeds:
                    out_dir = args.out_dir or checkpoint.parent/'eval'
                    name = f'{checkpoint.parent.name}.{checkpoint.stem}.{args.kind}.{tag(config)}.{args.split}-t{args.target_count}'
                    if args.world_model:
                        name += f'.wm-{args.world_model.parent.name}-{args.world_model.stem}'
                    if args.goals:
                        name += f'.{args.goals.parent.name}'
                    name += f'.seed{args.start_seed}-n{args.scenes}-h{args.horizon}'
                    if sample_seed:
                        name += f'.sample{sample_seed}'
                    t0 = time.time()
                    jobs = [(args.kind, str(checkpoint), wm, config, s, task, args.resolution,
                             str(out_dir/'videos'/f'{name}.s{s}.mp4') if i < args.videos else None,
                             args.goals and str(args.goals), sample_seed,
                             str(out_dir/'record'/name) if args.record else None)
                            for i, s in enumerate(seeds)]
                    results = list(pool.map(run_episode, jobs))
                    summary = summarize(results, args.target_count)
                    summary['mean_max_placed'] = float(np.mean([r['max_placed'] for r in results]))
                    report = dict(code=code_version(), kind=args.kind, policy=str(checkpoint), world_model=wm, config=config, split=args.split,
                                  goals=args.goals and str(args.goals), sample_seed=sample_seed,
                                  seeds=[seeds[0], seeds[-1]], task=task, summary=summary,
                                  wall_s=round(time.time()-t0, 1), episodes=results)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir/f'{name}.json').write_text(json.dumps(report, indent=1))
                    print(json.dumps(dict(policy=str(checkpoint), config=config, sample_seed=sample_seed,
                                          **summary, wall_s=report['wall_s'])), flush=True)


if __name__ == '__main__':
    main()
