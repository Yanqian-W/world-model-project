"""Probe: what the frame latent says about the hand's own state, and what the proprioception adds to predicting
the expert's action, on the expert's own states and on the student's.

Two sets of states:
  demonstration   frames of the scripted demonstrations (collect_script.py); the expert action is the scripted
                  controller's clean next action block
  student         frames under student control of DAgger episodes labelled by label_teacher.py; the expert action
                  is the teacher's next action block
and two probes on z-scored inputs: a linear layer and the MLP of teacher_label_probe.py (three hidden layers).

  read-out   the fingers' state from the latent alone: the 22 finger joint positions and the 22 finger actuator
             targets (mean absolute error per joint, degrees). One probe predicts both; 'mean' predicts the mean of
             the fit frames. The wrist position is probed by latent_state_probe.py.
  action     the expert's next action block from the latent, from the proprioception, and from both: mean squared
             error per action dim in the policy's normalized action units; 'mean' predicts the mean label.

Per set, the probes are fitted on training episodes, the model is selected on --select-episodes of them held back
from the fit, and the errors are those on episodes of other scenes (--demo-val, --student-val). The latents are
z-scored with the policy's statistics, proprioception and read-out targets with those of the fit frames.

  python scripts/test/proprio_probe.py --demos dataset/script-demos-self-collected/train \
      --demo-val dataset/script-demos-self-collected/val --student dataset/dagger-self-collected/round1-teacher-only/train \
      --student-val dataset/dagger-self-collected/round1-teacher-only/val --policy outputs/train/ft-script/policy.pt \
      --out outputs/diagnosis/pod/proprio-probe/round1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.label_teacher import TEACHER
from teacher_label_probe import fit

READOUT = dict(finger_position=slice(3, 25), finger_target=slice(53, 75))    # of the proprioception
INPUTS = {'latent': ('z',), 'proprio': ('proprio',), 'latent + proprio': ('z', 'proprio')}


def episodes(root, limit=None):
    files = sorted(Path(root).glob('episodes/*.npz'))[:limit]
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    return files


def demonstration(path):
    with np.load(path) as d:
        return dict(z=d['latents'], proprio=d['proprio'], label=d['clean'].reshape(len(d['clean']), -1))


def student(path):
    with np.load(path) as d:
        sel = d['sample_kind'] == TEACHER
        frames = d['sample_frame'][sel]
        return dict(z=d['latents'][frames], proprio=d['proprio'][frames], label=d['sample_labels'][sel][:, 0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--demos', type=Path, required=True, help='Scripted demonstrations to fit on')
    p.add_argument('--demo-val', type=Path, required=True, help='Scripted demonstrations of other scenes to report on')
    p.add_argument('--demo-episodes', type=int, default=300, help='Training demonstrations used (as many as --student has)')
    p.add_argument('--student', type=Path, required=True, help='Teacher-labelled DAgger episodes to fit on')
    p.add_argument('--student-val', type=Path, required=True, help='Teacher-labelled DAgger episodes of other scenes to report on')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent and action statistics are used')
    p.add_argument('--select-episodes', type=int, default=30, help='Training episodes held back to select the model')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    stats = {k: (np.asarray(info[a], np.float32), np.asarray(info[b], np.float32))
             for k, a, b in (('z', 'z_mean', 'z_std'), ('label', 'action_mean', 'action_std'))}
    sets = {'demonstration': (demonstration, episodes(args.demos, args.demo_episodes), episodes(args.demo_val)),
            'student': (student, episodes(args.student), episodes(args.student_val))}
    probes = {'linear': 0, 'mlp': args.width}
    res = {}
    for name, (load, train, test) in sets.items():
        parts = dict(fit=train[:-args.select_episodes], select=train[-args.select_episodes:], report=test)
        raw = {part: {k: np.concatenate([load(f)[k] for f in files]).astype(np.float32) for k in ('z', 'proprio', 'label')}
               for part, files in parts.items()}
        norm = dict(stats, proprio=(raw['fit']['proprio'].mean(0), np.maximum(raw['fit']['proprio'].std(0), 1e-3)))
        data = {part: {k: torch.from_numpy((v-norm[k][0])/norm[k][1]).cuda() for k, v in values.items()}
                for part, values in raw.items()}
        fingers = np.r_[tuple(np.arange(75)[dims] for dims in READOUT.values())]      # the proprioception dims read out
        true, mean, scale = raw['report']['proprio'], raw['fit']['proprio'].mean(0), norm['proprio'][1]
        target = {part: values['proprio'][:, torch.from_numpy(fingers).cuda()] for part, values in data.items()}
        deg = lambda err: {k+'_deg': float(np.degrees(np.abs(err[:, dims])).mean()) for k, dims in READOUT.items()}
        read = dict(mean=deg(mean-true))
        y, ys, yt = (data[part]['label'] for part in ('fit', 'select', 'report'))
        action = dict(mean={'label': float((yt-y.mean(0)).square().mean())})
        for probe, width in probes.items():
            preds = []
            for seed in range(args.seeds):
                model = fit(data['fit']['z'], target['fit'], data['select']['z'], target['select'], seed, args.steps, width)
                with torch.no_grad():
                    preds.append(model(data['report']['z']).cpu().numpy())
            err = np.zeros_like(true)
            err[:, fingers] = np.mean(preds, 0)*scale[fingers]+mean[fingers]-true[:, fingers]
            read[probe] = deg(err)
            action[probe] = {}
            for inputs, keys in INPUTS.items():
                x, xs, xt = (torch.cat([data[part][k] for k in keys], 1) for part in ('fit', 'select', 'report'))
                errs = []
                for seed in range(args.seeds):
                    model = fit(x, y, xs, ys, seed, args.steps, width)
                    with torch.no_grad():
                        errs.append(float((model(xt)-yt).square().mean()))
                action[probe][inputs] = float(np.mean(errs))
        res[name] = dict(fit_frames=len(y), select_frames=len(ys), report_frames=len(yt), readout=read, action=action)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(demos=str(args.demos), student_data=str(args.student), seeds=args.seeds,
                                        steps=args.steps, width=args.width, **res), indent=1))
    title = dict(demonstration='示范的状态', student='学生的状态')
    for name, r in res.items():
        print(f"{title[name]}：拟合 {r['fit_frames']} 帧，报告 {r['report_frames']} 帧")
    print('\n| 从 latent 读出手指的状态（每个关节的平均误差，度） | 状态 | 只猜平均 | 线性探针 | MLP 探针 |')
    print('|---|---|---|---|---|')
    for key, text in (('finger_position_deg', '手指关节实际位置'), ('finger_target_deg', '手指指令目标')):
        for name, r in res.items():
            print(f"| {text} | {title[name]} | " + ' | '.join(f"{r['readout'][c][key]:.2f}" for c in ('mean', 'linear', 'mlp')) + ' |')
    print('\n| 预测专家的下一个动作块 | 输入 | 线性探针 | MLP 探针 |')
    print('|---|---|---|---|')
    for name, r in res.items():
        print(f"| {title[name]} | 训练集的平均标签 | {r['action']['mean']['label']:.3f} | {r['action']['mean']['label']:.3f} |")
        for inputs, text in (('latent', '只有 latent'), ('proprio', '只有 proprio'), ('latent + proprio', 'latent + proprio')):
            print(f"| {title[name]} | {text} | {r['action']['linear'][inputs]:.3f} | {r['action']['mlp'][inputs]:.3f} |")


if __name__ == '__main__':
    main()
