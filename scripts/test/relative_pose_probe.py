"""Probe: does the hand-to-box input make the teacher's action on the student's states predictable?

teacher_label_probe.py found that the latent of the current frame leaves about half of the spread
of the teacher's labels unexplained and that earlier frames add little. Here the same MLP gets the latent of the
current frame together with inputs read from the simulator:

  latent                              the student's present input, the reference
  latent + relative pose              plus relative_pose.relative_pose (24 values): per box the scripted grasp pose
                                      relative to the wrist, the box size and whether the box is placed
  latent + proprio                    plus the 75-D proprioception of the frame: the hand's own state, no boxes
  latent + relative pose + proprio
  latent + joint positions / joint velocities / actuator targets
                                      plus one of the three 25-D parts of the proprioception
  proprio                             the proprioception without the latent
  teacher features                    the 190 privileged features the teacher computes its action from, normalized
                                      as the teacher does: what this probe reaches when no input is missing

The data (episodes labelled by label_teacher.py), the labels (the teacher's next action block, in the policy's
normalized action units), the split into fit, selection and report episodes, the MLP and its training are those
of teacher_label_probe.py; every teacher-labelled frame is used. Relative pose and proprioception are z-scored
with the statistics of the fit frames. The error is the mean squared difference per action dim, on all report
frames and on those with the wrist below its reset height (where the hand is on its way to a grasp or holds a
box, as in latent_state_probe.py).

The teacher's features need the fingertip positions, which the episodes do not store, so every episode is
replayed from its scene seed and executed actions; the simulator rows must come out as recorded. The per-frame
inputs are cached next to --out (--cache names the cache of another run, e.g. to repeat the probe with --width 0,
a linear probe, on the same inputs).

  python scripts/test/relative_pose_probe.py --data dataset/dagger-self-collected/round1-teacher-only/train \
      --val-data dataset/dagger-self-collected/round1-teacher-only/val --policy outputs/train/ft-script/policy.pt \
      --out outputs/diagnosis/pod/relative-pose-probe/round1.json
"""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.label_teacher import TEACHER
from assignment.training.data.teacher import load_bc
from latent_state_probe import build
from teacher_label_probe import GROUPS, fit

PROPRIO = dict(position=slice(0, 25), velocity=slice(25, 50), target=slice(50, 75))      # as the simulator's proprio()
ARMS = {'latent': ('z',), 'latent + relative pose': ('z', 'rel'), 'latent + proprio': ('z', 'proprio'),
        'latent + relative pose + proprio': ('z', 'rel', 'proprio'), 'latent + joint positions': ('z', 'position'),
        'latent + joint velocities': ('z', 'velocity'), 'latent + actuator targets': ('z', 'target'),
        'proprio': ('proprio',), 'teacher features': ('teacher',)}
NAMES = {'mean label': '训练集的平均标签', 'latent': '只有 latent', 'latent + relative pose': 'latent + 相对位姿',
         'latent + proprio': 'latent + proprio', 'latent + relative pose + proprio': 'latent + 相对位姿 + proprio',
         'latent + joint positions': 'latent + 关节实际位置', 'latent + joint velocities': 'latent + 关节速度',
         'latent + actuator targets': 'latent + 指令目标', 'proprio': '只有 proprio', 'teacher features': 'teacher 的特权特征'}


def targets(path, checkpoint):
    """Per teacher-labelled frame of one episode: latent, proprio, relative pose, teacher features, label, low."""
    from assignment.training.data.relative_pose import box_constants, relative_pose
    from assignment.training.data.scripted import reset_height
    from assignment.training.data.signals import structure
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.data.teacher import BCPolicy
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    meta = json.loads(str(d['meta']))
    seed = meta['scene_seed']
    truth = {k[6:]: v for k, v in d.items() if k.startswith('truth_')}
    sel = d['sample_kind'] == TEACHER
    frames = d['sample_frame'][sel]
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    sim = env.env
    offsets, sizes = box_constants(sim, seed)
    low_below = reset_height(sim)-.003
    teacher = BCPolicy(sim, dict(checkpoint=checkpoint, execute=STRIDE))
    wanted, rel, feats = set((frames*STRIDE).tolist()), {}, {}
    for step in range(meta['control_steps']):
        if step in wanted:
            row = sim.history[-1]
            members = structure(row, env.goal, env.half)[0]
            rel[step//STRIDE] = relative_pose(row['object_pose'][:, :3], sim.proprio()[:3], members, offsets, sizes)
            feats[step//STRIDE] = teacher.observe(sim)
        env.step(d['executed'][step])
        if any(not np.array_equal(sim.history[-1][k], truth[k][step+1]) for k in truth):
            raise RuntimeError(f'{path}: the replay leaves the recorded simulator rows at control step {step+1}')
    env.close()
    return dict(z=d['latents'][frames], proprio=d['proprio'][frames], rel=np.stack([rel[f] for f in frames]),
                teacher=np.stack([feats[f] for f in frames]), label=d['sample_labels'][sel][:, 0],
                low=d['proprio'][frames, 2] < low_below)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Teacher-labelled episodes to fit on')
    p.add_argument('--val-data', type=Path, required=True, help='Teacher-labelled episodes of other scenes to report on')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent and action statistics are used')
    p.add_argument('--teacher', default='checkpoints/bc/step-050000.pt', help='The teacher that labelled the episodes')
    p.add_argument('--select-episodes', type=int, default=30, help='Training episodes held back to select the model')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe; 0 for a linear probe')
    p.add_argument('--cache', type=Path, default=None, help='Prefix of the cached inputs; default: --out without its suffix')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    teacher = load_bc(args.teacher)[0]
    per_episode = partial(targets, checkpoint=args.teacher)
    cache = args.out.with_suffix('') if args.cache is None else args.cache
    train = build(args.data, cache.with_name(cache.name+'-fit.npz'), args.workers, per_episode)
    test = build(args.val_data, cache.with_name(cache.name+'-report.npz'), args.workers, per_episode)
    parts = dict(fit=train[:-args.select_episodes], select=train[-args.select_episodes:], report=test)
    raw = {part: {k: np.concatenate([e[k] for e in episodes]).astype(np.float32) for k in ('z', 'proprio', 'rel', 'teacher', 'label')}
           for part, episodes in parts.items()}
    for values in raw.values():
        values.update({k: values['proprio'][:, dims] for k, dims in PROPRIO.items()})
    stats = dict(z=(info['z_mean'], info['z_std']), label=(info['action_mean'], info['action_std']),
                 teacher=(teacher.obs_mean.numpy(), teacher.obs_std.numpy()),
                 **{k: (raw['fit'][k].mean(0), np.maximum(raw['fit'][k].std(0), 1e-3)) for k in ('rel', 'proprio', *PROPRIO)})
    data = {part: {k: torch.from_numpy((v-np.asarray(stats[k][0], np.float32))/np.asarray(stats[k][1], np.float32)).cuda()
                   for k, v in values.items()} for part, values in raw.items()}
    for values in data.values():
        values['teacher'].clamp_(-10, 10)                           # as ChunkMLP.forward does
    low = torch.from_numpy(np.concatenate([e['low'] for e in test])).cuda()
    y, ys, yt = (data[part]['label'] for part in ('fit', 'select', 'report'))

    def errors(err):
        per_dim = err.reshape(len(err), STRIDE, 25)
        return {f'{g}{suffix}': float(per_dim[rows][..., dims].mean()) for g, dims in GROUPS.items()
                for suffix, rows in (('', slice(None)), ('_low', low))}

    rows = [dict(inputs='mean label', dim=0, **errors((yt-y.mean(0)).square()))]
    for name, keys in ARMS.items():
        x, xs, xt = (torch.cat([data[part][k] for k in keys], 1) for part in ('fit', 'select', 'report'))
        errs = []
        for seed in range(args.seeds):
            model = fit(x, y, xs, ys, seed, args.steps, args.width)
            with torch.no_grad():
                errs.append(errors((model(xt)-yt).square()))
        rows.append(dict(inputs=name, dim=x.shape[1], **{k: float(np.mean([e[k] for e in errs])) for k in errs[0]},
                         spread=float(np.max([e['all'] for e in errs])-np.min([e['all'] for e in errs]))))
    args.out.write_text(json.dumps(dict(data=str(args.data), val_data=str(args.val_data), fit_frames=len(y),
                                        select_frames=len(ys), report_frames=len(yt), report_low_frames=int(low.sum()),
                                        seeds=args.seeds, steps=args.steps, width=args.width, rows=rows), indent=1))
    print(f'fit on {len(y)} frames, selected on {len(ys)}, reported on {len(yt)} frames of other scenes '
          f'({int(low.sum())} with the wrist below its reset height); {args.seeds} seeds\n')
    for suffix, title in (('', '全部帧'), ('_low', '手低于复位高度的帧')):
        print(f'| 输入（{title}） | 输入维数 | 全部动作维 | 腕部 | 手指 |')
        print('|---|---|---|---|---|')
        for r in rows:
            print(f"| {NAMES[r['inputs']]} | {r['dim'] or '—'} | {r['all'+suffix]:.3f} | {r['wrist'+suffix]:.3f} | {r['fingers'+suffix]:.3f} |")
        print()
    print('各 seed 之间的极差（全部帧、全部动作维）：' + '，'.join(f"{NAMES[r['inputs']]} {r['spread']:.3f}" for r in rows[1:]))


if __name__ == '__main__':
    main()
