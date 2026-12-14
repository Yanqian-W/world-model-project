"""Run the baseline planner on validation scenes and record the simulator-labelled events of each episode.

Each episode follows the same loop and seeding as assignment.training.planning.evaluate
(episode seed = scene_seed + 1e6 * sample_seed). In addition it records the privileged
simulator row of every control step, labels object-level events with
assignment.training.data.signals.events, and after the horizon runs the simulator's own
hand withdrawal and 3 s hands-off check to get the verified final count.

Outputs in --out:
  episodes/<seed>.json   per-episode metrics and events
  episodes/<seed>.npz    per-frame latents and per-step tower count, and the simulator's object_* rows of every
                         control step including the withdrawal, prefixed truth_ (for later offline analysis such as
                         scripts/test/tower_departures.py), and the proprioception (sim.proprio(): joint positions,
                         velocities and command targets) at the same rows up to the horizon, as proprio. Both are
                         written for offline analysis only; the agent never reads them
  videos/s<seed>.mp4     annotated video of every episode
  summary.json           aggregated tables

Works on Windows (default GL backend) and Linux (set MUJOCO_GL=egl before running).
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

_agent = {}


def annotate(frames, goal_frames, goal_index, placed, events, seed):
    """Upscale 2x, stack the active subgoal below, and draw a status bar.
    goal_frames is None for agents that do not plan: they never see a subgoal, so none is drawn."""
    from PIL import Image, ImageDraw
    from assignment.training.data.cache import STRIDE
    by_frame = defaultdict(list)
    for e in events:
        by_frame[e['step']//STRIDE].append(f"{e['event']}(obj{e['object']})")
    out, recent, recent_until = [], '', -1
    for i, frame in enumerate(frames):
        if by_frame.get(i):
            recent, recent_until = ' '.join(by_frame[i]), i+12
        body = frame if goal_frames is None else np.concatenate([frame, goal_frames[goal_index[i]]], axis=0)
        body = body.repeat(2, axis=0).repeat(2, axis=1)
        canvas = Image.new('RGB', (body.shape[1], body.shape[0]+32), (0, 0, 0))
        canvas.paste(Image.fromarray(body), (0, 32))
        draw = ImageDraw.Draw(canvas)
        step = i*STRIDE
        goal = 'no subgoal (no planning)' if goal_frames is None else f'subgoal {goal_index[i]+1}/{len(goal_frames)}'
        draw.text((4, 2), f'scene {seed}  step {step}/{len(placed)}  stacked {int(placed[step])}  {goal}',
                  fill=(255, 255, 255))
        if i <= recent_until:
            draw.text((4, 17), recent, fill=(255, 220, 80))
        out.append(np.asarray(canvas))
    return out


def run_episode(job):
    policy, world_model, goals, config, seed, sample_seed, horizon, out, precision, variant = job
    import torch
    torch.set_num_threads(1)
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import events as label_events, row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
    out = Path(out)
    result_path = out/'episodes'/f'{seed}.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    key = (policy, world_model, json.dumps(config, sort_keys=True), variant)
    if key not in _agent:
        _agent.clear()
        cls = GoalPlanningAgent if 'candidates' in config else LatentPolicyAgent
        if variant != 'baseline':
            from diagnosis_agents import VARIANTS
            cls = VARIANTS[variant]
        agent = cls(policy, 'cuda', world_model=world_model, **config)
        if precision == 'fp32':
            agent._amp_dtype = torch.float32
        _agent[key] = agent
    agent = _agent[key]
    planning = hasattr(agent, 'goal_index')
    with np.load(goals) as f:
        i = f['seeds'].tolist().index(seed)
        goal_frames = f['sub_frames'][i, :int(f['sub_count'][i])].copy()
        init_frame = f['init_frames'][i].copy()
    episode_seed = seed + 1_000_000*sample_seed
    if planning:
        agent.reset(goal_frames, init_frame, episode_seed)
    else:
        agent.reset(episode_seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    sim = env.env
    if hasattr(agent, 'begin'):
        agent.begin(env, seed)
    keys = [k for k in sim.history[-1] if k.startswith('object_')]
    rows = [{k: sim.history[-1][k] for k in keys}]
    proprio = [sim.proprio()]
    frames, goal_index, latents, placed = [], [], [], []
    touched = lifted = 0
    success, info, start = False, {}, time.time()
    for step in range(horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(sim.render()), axis=1)
            block = agent.step(frame)
            frames.append(frame)
            goal_index.append(int(agent.index) if planning else 0)
            latents.append((agent.history[-1]*agent.z_std+agent.z_mean).cpu().numpy())
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        row = sim.history[-1]
        rows.append({k: row[k] for k in keys})
        proprio.append(sim.proprio())
        placed.append(info['placed'])
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if terminated or truncated:
            success = bool(info['success'])
            break
    control_steps = len(placed)
    selection = agent.end() if hasattr(agent, 'end') else {}
    # Simulator's own ending: withdraw the hand, then a 3 s hands-off check gives the verified count.
    if sim.status == 'running':
        sim.stop('agent_stop')
    while sim.status == 'finalizing':
        sim.finalize_step()
        rows.append({k: sim.history[-1][k] for k in keys})
    verified = int(sim.outcome()['scored_object_count'])
    truth = {k: np.stack([r[k] for r in rows]) for k in keys}
    found = label_events(truth, env.goal, env.half)
    env.close()
    placed = np.asarray(placed)
    peak = int(placed.max())
    peak_step = int(np.argmax(placed >= peak))+1 if peak else 0
    stage_steps = [int(np.argmax(placed >= k))+1 for k in range(1, peak+1)]
    result = dict(scene_seed=seed, sample_seed=sample_seed, success=success, steps=control_steps, max_placed=peak,
                  final_count=int(placed[-1]), verified_count=verified, peak_step=peak_step, stage_steps=stage_steps,
                  grasp_steps=int(touched), lifted_steps=int(lifted), goal_index=goal_index[-1], goals=len(goal_frames),
                  goal_xy=[float(v) for v in env.goal], goal_half_width=float(env.half),
                  event_counts=dict(Counter(e['event'] for e in found if e['step'] <= control_steps)),
                  collapse_in_withdrawal=sum(e['event'] == 'collapse' and e['step'] > control_steps for e in found),
                  events=[{k: (int(v) if k != 'event' and not isinstance(v, bool) else v) for k, v in e.items()}
                          for e in found],
                  seconds=round(time.time()-start, 1))
    (out/'episodes').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'episodes'/f'{seed}.npz', latents=np.stack(latents).astype(np.float16),
                        placed=placed.astype(np.int8), proprio=np.stack(proprio), goal_index=np.asarray(goal_index, np.int16), **selection,
                        **{f'truth_{k}': v for k, v in truth.items()})
    import imageio.v2 as imageio
    (out/'videos').mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out/'videos'/f's{seed}.mp4', annotate(frames, goal_frames if planning else None, goal_index, placed, found, seed),
                     fps=10, macro_block_size=None, quality=7)
    result_path.write_text(json.dumps(result))
    return result


def summarize(results):
    n = len(results)
    peak = np.array([r['max_placed'] for r in results])
    final = np.array([r['final_count'] for r in results])
    verified = np.array([r['verified_count'] for r in results])
    lost = [r for r in results if r['verified_count'] < r['max_placed']]
    return dict(
        episodes=n, mean_max_placed=float(peak.mean()), mean_final_count=float(final.mean()),
        mean_verified_count=float(verified.mean()),
        reached={f'>={k}': float((peak >= k).mean()) for k in range(1, 5)},
        events_per_episode={e: round(float(np.mean([r['event_counts'].get(e, 0) for r in results])), 2)
                            for e in ('grasp_attempt', 'lift', 'regrasp', 'grasp_failure', 'drop', 'placement',
                                      'collapse', 'ground_fall')},
        final_below_peak=float((final < peak).mean()),
        verified_below_peak=float((verified < peak).mean()),
        verified_below_peak_with_collapse=(float(np.mean([r['event_counts'].get('collapse', 0) > 0 or
                                                           r['collapse_in_withdrawal'] > 0 for r in lost]))
                                           if lost else None),
        mean_seconds=float(np.mean([r['seconds'] for r in results])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', default='checkpoints/policy/df-smwm-c1-sigma04/policy.pt')
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--goals', default='dataset/goals/scripted-val300-every80/goals.npz')
    p.add_argument('--config', default='{"candidates":16,"generate":16,"execute":1,"tau":0.25}',
                   help='Agent kwargs as JSON; without "candidates" the one-sample LatentPolicyAgent is used')
    p.add_argument('--variant', choices=('baseline', 'switch', 'sim', 'reloc', 'takeover', 'takeover_planner',
                                         'takeover_script', 'proprio', 'align_oracle', 'command', 'subgoal',
                                         'align', 'align_truth', 'servo', 'servo_truth', 'wmselect', 'wmbranch'),
                   default='baseline',
                   help='Planner variant from diagnosis_agents.py; its extra arguments go into --config '
                        '(switch: "switch_steps": {"<scene seed>": <control step>}; sim: "sim_workers": N; '
                        'reloc: "window": [back, ahead] or null, "timeout": steps or null, "path_score": bool, '
                        '"gate": steps or null; '
                        'takeover / takeover_planner / takeover_script: "stall": steps or "takeover_step": step; '
                        'takeover_script also "max_retries", "max_object_retries"; '
                        'align_oracle: "radius": m, "error_m": m; '
                        'servo / servo_truth: ServoAlignAgent kwargs, correction from the estimate / the truth; '
                        'wmselect: WMSelectAgent kwargs, "heads" the heads.pt of wm_readout.py; '
                        'wmbranch: wmselect plus "branch_every", "sim_workers": the candidates also run in the '
                        'simulator, their true outcomes recorded)')
    p.add_argument('--scenes', type=int, default=15, help='Number of episodes: the first N validation scenes of the goals file')
    p.add_argument('--seeds', type=int, nargs='+', default=None, help='Run these scene seeds instead of the first --scenes')
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--precision', choices=('auto', 'fp32'), default='auto',
                   help='fp32 disables half precision (needed on GPUs whose float16 returns NaN)')
    p.add_argument('--summarize-only', action='store_true', help='Print the summary of the episodes already in --out')
    p.add_argument('--out', type=Path, default=Path('outputs/diagnosis/goal-c16'))
    args = p.parse_args()
    with np.load(args.goals) as f:
        seeds = args.seeds or f['seeds'][:args.scenes].tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.policy, args.world_model, args.goals, json.loads(args.config), s, args.sample_seed, args.horizon,
             str(args.out), args.precision, args.variant) for s in seeds]
    t0, results = time.time(), []
    if args.summarize_only:
        results = [json.loads(f.read_text()) for f in sorted((args.out/'episodes').glob('*.json'))]
        print(json.dumps(summarize(results), indent=1))
        return
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run_episode, jobs):
            results.append(r)
            print(json.dumps(dict(done=len(results), scene=r['scene_seed'], max_placed=r['max_placed'],
                                  verified=r['verified_count'], seconds=r['seconds'],
                                  elapsed=round(time.time()-t0))), flush=True)
    summary = summarize(results)
    summary.update(config=json.loads(args.config), variant=args.variant, sample_seed=args.sample_seed, seeds=seeds,
                   wall_s=round(time.time()-t0))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
