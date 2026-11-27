"""The residual expert from the student's pre-grasp states: does it lift the box, and does it move the wrist onto it?

Every episode starts at a held-out start state (student_starts.py) and is run by the expert of
assignment/training/data/residual_expert.py (GraspEnv: up to a stable lift): once by the teacher alone (zero
residual) and once for every --residual checkpoint, with the mean action of the residual (no sampling noise). The
same start states are used for all of them, so the rows of a table are paired.

Tables (Markdown):
  by the number of boxes in the tower at the start           success rate
  by the alignment error at the start                        success rate, and the median alignment error that is
                                                             left at the last control step before two hand parts
                                                             press a box (episodes in which that happens)
  start states with an alignment error of FAR or more, by    success rate and the median number of control steps
  the height of the wrist above the centre of the box        until two hand parts press a box: with the hand already
  (thirds of those states)                                   low there is no time to move the wrist onto the box
  the residual's wrist step at the start state               mm per control step toward the grasp position, and its
                                                             length (mean over the states)

With --per-stage N the start states are the ones train_residual.py evaluates on with --eval-episodes N; by default
every held-out state is used.

--stage place runs PlaceEnv (up to the box standing in the tower; success is that) and adds a table of how the
episodes go: a stable lift at some time (the first stage's success), a box on the ground, a box still lifted when
the episode is cut off, and the mean length in control steps.

  python scripts/test/evaluate_expert.py --starts dataset/student-starts-self-collected/bl-dagger-proprio-10k/val \\
      --residual 里程碑=outputs/train/residual-teacher/milestone-stage1-lift/policy.pt --per-stage 120
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

OFFSETS_MM = (0, 10, 20, 30, 50)
FAR = .030
_env = {}


def init_worker():
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')


def run(job):
    """One dict per (start state, policy): the outcome of the episode and what the residual does at the start."""
    starts, teacher, policies, part, stage = job
    import torch
    from assignment.training.data.residual_expert import ENVS, load_residual
    from assignment.training.data.signals import row_hand_parts
    if (starts, teacher, stage) not in _env:
        _env.clear()
        _env[starts, teacher, stage] = ENVS[stage](starts, teacher, 0)
    env = _env[starts, teacher, stage]
    nets = {name: load_residual(path)[0] if path else None for name, path in policies}
    out = []
    for start in part:
        for name, net in nets.items():
            obs = env.reset(start)
            sim = env.env.env
            row = sim.history[-1]
            wrist = sim.data.qpos[sim.qids[:3]]
            box = int(np.linalg.norm(row['object_pose'][:, :2]-env.data['offsets']-wrist[:2]-env.error, axis=1).argmin())
            first = dict(height=float(wrist[2]-row['object_pose'][box, 2]))
            if net is not None:
                with torch.no_grad():
                    step = np.clip(net.actor(torch.from_numpy(obs)[None])[0, :2].numpy(), -1, 1)*env.scale[:2]*sim.action_scale[:2]
                first.update(toward=float(step@env.error/np.linalg.norm(env.error)), length=float(np.linalg.norm(step)))
            done, contact = False, None
            while not done:
                with torch.no_grad():
                    action = np.zeros(25, np.float32) if net is None else net.actor(torch.from_numpy(obs)[None])[0].numpy()
                obs, _, terminated, truncated, info = env.step(action)
                if contact is None and (row_hand_parts(sim.history[-1])[0] >= 2).any():
                    contact = env.t
                done = terminated or truncated
            out.append(dict(policy=name, success=info['success'], placed=info['placed'], offset=info['offset'],
                            grasp_offset=info['grasp_offset'], contact=contact, steps=env.t, ground=info['ground'],
                            carrying=info['lifted'], lift=info['lift'] if stage == 'place' else info['success'], **first))
    return out


def rate(rows):
    return f"{np.mean([r['success'] for r in rows]):.0%}" if rows else '—'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--starts', type=Path, required=True, help='Held-out start states (student_starts.py)')
    p.add_argument('--residual', nargs='*', default=[], help='name=checkpoint of a residual (train_residual.py)')
    p.add_argument('--teacher', default='checkpoints/bc/step-050000.pt')
    p.add_argument('--stage', choices=('lift', 'place'), default='lift')
    p.add_argument('--per-stage', type=int, help='Use the start states of train_residual.py --eval-episodes N instead of all')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, help='Also write every episode to this JSON file')
    args = p.parse_args()
    from assignment.training.data.residual_expert import HORIZONS, list_starts
    states = [(f, int(i), int(k)) for f, (_, keep, placed) in enumerate(list_starts(args.starts, HORIZONS[args.stage]))
              for i, k in zip(keep, placed)]
    chosen = [(f, i) for f, i, _ in states]
    if args.per_stage:
        chosen = []
        for stage in sorted({k for _, _, k in states}):
            part = [(f, i) for f, i, k in states if k == stage]
            chosen += [part[i] for i in np.unique(np.linspace(0, len(part)-1, args.per_stage).astype(int))]
    policies = [('teacher 单独', None)]+[tuple(item.split('=')) for item in args.residual]
    jobs = [(str(args.starts), args.teacher, policies, chosen[w::args.workers], args.stage) for w in range(args.workers)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_worker) as pool:
        rows = [r for part in pool.map(run, jobs) for r in part]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows))
    names = [name for name, _ in policies]
    of = {name: [r for r in rows if r['policy'] == name] for name in names}
    stages = sorted({r['placed'] for r in rows})
    print(f'{len(chosen)} 个开局状态\n')
    print('| | 合计 | ' + ' | '.join(f'塔里已有 {k} 个' for k in stages) + ' |')
    print('|---|---|' + '---|'*len(stages))
    print('| 状态数 | ' + f'{len(chosen)} | ' + ' | '.join(str(sum(r['placed'] == k for r in of[names[0]])) for k in stages) + ' |')
    for name in names:
        print(f'| {name} | {rate(of[name])} | ' + ' | '.join(rate([r for r in of[name] if r['placed'] == k]) for k in stages) + ' |')
    if args.stage == 'place':
        share = lambda part, key: f"{np.mean([r[key] for r in part]):.0%}"
        print('\n| | 放好 | 抬稳过 | 有箱子掉到地上 | 结束时还举着箱子 | 平均步数 |')
        print('|---|---|---|---|---|---|')
        for name in names:
            part = of[name]
            print(f"| {name} | {rate(part)} | {share(part, 'lift')} | {share(part, 'ground')} | {share(part, 'carrying')} | "
                  f"{np.mean([r['steps'] for r in part]):.0f} |")
        for name in names:
            print(f'\n{name}：抬稳过的 episode 里放好的比例，按塔里已有的箱子数：'
                  + '，'.join(f"{k} 个 {rate([r for r in of[name] if r['placed'] == k and r['lift']])}" for k in stages))
    bins = list(zip(OFFSETS_MM[:-1], OFFSETS_MM[1:]))
    inside = lambda r, a, b: a <= r['offset']*1e3 < b
    left = lambda part: [r['grasp_offset']*1e3 for r in part if not np.isnan(r['grasp_offset'])]
    print('\n每格：成功率（开始抓时剩下的偏差，中位数，mm）\n')
    print('| 开局偏差 | ' + ' | '.join(f'{a}–{b} mm' for a, b in bins) + ' |')
    print('|---|' + '---|'*len(bins))
    print('| 状态数 | ' + ' | '.join(str(sum(inside(r, a, b) for r in of[names[0]])) for a, b in bins) + ' |')
    for name in names:
        cells = []
        for a, b in bins:
            part = [r for r in of[name] if inside(r, a, b)]
            cells.append(f'{rate(part)}（{np.median(left(part)):.1f}）' if left(part) else rate(part))
        print(f'| {name} | ' + ' | '.join(cells) + ' |')
    far = [r for r in of[names[0]] if r['offset'] >= FAR]
    edges = np.percentile([r['height'] for r in far], [0, 100/3, 200/3, 100])
    thirds = list(zip(edges[:-1], edges[1:]))
    print(f'\n开局偏差不小于 {FAR*1e3:.0f} mm 的状态，按腕部高出箱子中心多少分成三份。每格：成功率（多少步后有两个手部部位压到箱子，中位数）\n')
    print('| 开局时腕部的高度 | ' + ' | '.join(f'{a*1e3:.0f}–{b*1e3:.0f} mm' for a, b in thirds) + ' |')
    print('|---|---|---|---|')
    print('| 状态数 | ' + ' | '.join(str(sum(a <= r['height'] <= b for r in far)) for a, b in thirds) + ' |')
    for name in names:
        cells = []
        for a, b in thirds:
            part = [r for r in of[name] if r['offset'] >= FAR and a <= r['height'] <= b]
            steps = [r['contact'] for r in part if r['contact'] is not None]
            cells.append(f'{rate(part)}（{np.median(steps):.0f}）' if steps else rate(part))
        print(f'| {name} | ' + ' | '.join(cells) + ' |')
    if len(names) > 1:
        print('\n残差在开局状态上的腕部水平步长，每个控制步的毫米数。每格：朝抓取位置的分量 / 步长\n')
        print('| 开局偏差 | ' + ' | '.join(f'{a}–{b} mm' for a, b in bins) + ' |')
        print('|---|' + '---|'*len(bins))
        for name in names[1:]:
            cells = []
            for a, b in bins:
                part = [r for r in of[name] if inside(r, a, b)]
                cells.append(f"{np.mean([r['toward'] for r in part])*1e3:.1f} / {np.mean([r['length'] for r in part])*1e3:.1f}")
            print(f'| {name} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
