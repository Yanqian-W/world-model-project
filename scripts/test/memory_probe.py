"""Probe: which memory an image-only agent should keep, now that it may not read the proprioception at test time.

On the student's states, the MLP of teacher_label_probe.py (and a linear layer) predicts the expert's next action
block from the frame latent plus one of these inputs:

  absolute target       the commanded targets, proprio[:, 50:75]; not allowed at test time, as the wrist start
                        sits above the first box (the leakage this probe measures)
  change                the change of the commanded targets since the start, as the agent tracks it from its own
                        executed actions (command_memory.command_change); allowed
  change + k earlier    plus the latents of the k frames before (0.5 s, 1 s); before frame 0 the first frame repeats
  change + first frame  plus the latent of the episode's first frame
  change + joint pos    plus the actual joint positions, proprio[:, 0:25]: not allowed, it shows what the agent loses
  proprio               all 75 dims, as in Experiment 5 and 7 (not allowed)

Two sets of frames:
  teacher   frames under student control of teacher-labelled DAgger episodes (label_teacher.py), every phase
  expert    the frames of a grasp labelled by the residual expert (label_expert.py: sample_kind EXPERT)

Errors are the mean squared error per action dim in the policy's normalized units on episodes of other scenes,
overall and per group of action dims (wrist xy, wrist height, fingers), averaged over --seeds. The fit is on the
training episodes less the last --select-episodes, which select the model.

  PYTHONPATH=.:scripts/test python scripts/test/memory_probe.py \
      --teacher dataset/dagger-self-collected/round1-baseline-teacher-only \
      --expert dataset/dagger-self-collected/round2-expert \
      --policy checkpoints/policy/df-smwm-c1-sigma04/policy.pt --out outputs/diagnosis/gcp/memory/probe.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.command_memory import command_change, from_env
from assignment.training.data.label_expert import EXPERT
from assignment.training.data.label_teacher import TEACHER
from cube_pick.varied_boxes import VariedBoxEnv
from teacher_label_probe import fit

INPUTS = {
    'latent': ('z',),
    'latent + absolute target': ('z', 'target'),
    'latent + change': ('z', 'change'),
    'latent + change + 1 earlier': ('z', 'change', 'z1'),
    'latent + change + 2 earlier': ('z', 'change', 'z1', 'z2'),
    'latent + change + first frame': ('z', 'change', 'z0'),
    'latent + change + joint pos': ('z', 'change', 'position'),
    'latent + proprio': ('z', 'proprio'),
}
GROUPS = dict(wrist_xy=[0, 1], wrist_z=[2], fingers=list(range(3, 25)))     # action dims within a control step


def episodes(root, limit=None):
    files = sorted(Path(root).glob('episodes/*.npz'))[:limit]
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    return files


def load(path, kind, memory):
    with np.load(path) as d:
        sel = d['sample_kind'] == kind
        f = d['sample_frame'][sel]
        z, proprio = d['latents'].astype(np.float32), d['proprio']
        change = command_change(memory, d['executed'], len(z))
        return dict(z=z[f], z1=z[np.maximum(f-1, 0)], z2=z[np.maximum(f-2, 0)], z0=np.repeat(z[:1], len(f), 0),
                    target=proprio[f, 50:75], change=change[f], position=proprio[f, 0:25], proprio=proprio[f],
                    label=d['sample_labels'][sel][:, 0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--teacher', type=Path, required=True, help='Teacher-labelled DAgger data with train/ and val/')
    p.add_argument('--expert', type=Path, required=True, help='Expert-labelled data (label_expert.py) with train/ and val/')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent and action statistics are used')
    p.add_argument('--select-episodes', type=int, default=30)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    stats = {k: (np.asarray(info[a], np.float32), np.asarray(info[b], np.float32))
             for k, a, b in (('z', 'z_mean', 'z_std'), ('label', 'action_mean', 'action_std'))}
    for k in ('z0', 'z1', 'z2'):
        stats[k] = stats['z']
    env = VariedBoxEnv(seed=0)
    memory = from_env(env)
    env.close()
    sets = dict(teacher=(args.teacher, TEACHER), expert=(args.expert, EXPERT))
    res = {}
    for name, (root, kind) in sets.items():
        train = episodes(root/'train')
        parts = dict(fit=train[:-args.select_episodes], select=train[-args.select_episodes:], report=episodes(root/'val'))
        raw = {}
        for part, files in parts.items():
            rows = [load(f, kind, memory) for f in files]
            raw[part] = {k: np.concatenate([r[k] for r in rows]).astype(np.float32) for k in rows[0]}
        norm = dict(stats)
        for k in ('target', 'change', 'position', 'proprio'):
            norm[k] = (raw['fit'][k].mean(0), np.maximum(raw['fit'][k].std(0), 1e-3))
        data = {part: {k: torch.from_numpy((v-norm[k][0])/norm[k][1]).cuda() for k, v in values.items()}
                for part, values in raw.items()}
        y, ys, yt = (data[part]['label'] for part in ('fit', 'select', 'report'))
        dims = {g: torch.tensor([s*25+i for s in range(yt.shape[1]//25) for i in idx], device='cuda')
                for g, idx in GROUPS.items()}
        errors = lambda pred: dict(all=float((pred-yt).square().mean()),
                                   **{g: float((pred-yt)[:, ix].square().mean()) for g, ix in dims.items()})
        r = dict(fit_frames=len(y), select_frames=len(ys), report_frames=len(yt),
                 mean=errors(y.mean(0, keepdim=True).expand_as(yt)))
        for probe, width in dict(linear=0, mlp=args.width).items():
            r[probe] = {}
            for inputs, keys in INPUTS.items():
                x, xs, xt = (torch.cat([data[part][k] for k in keys], 1) for part in ('fit', 'select', 'report'))
                runs = []
                for seed in range(args.seeds):
                    model = fit(x, y, xs, ys, seed, args.steps, width)
                    with torch.no_grad():
                        runs.append(errors(model(xt)))
                r[probe][inputs] = {k: float(np.mean([e[k] for e in runs])) for k in runs[0]}
                print(name, probe, inputs, r[probe][inputs], flush=True)
        res[name] = r
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(teacher_data=str(args.teacher), expert_data=str(args.expert), seeds=args.seeds,
                                        steps=args.steps, width=args.width, results=res), indent=1))
    for name, r in res.items():
        print(f"\n{name}：拟合 {r['fit_frames']} 帧，选模型 {r['select_frames']} 帧，报告 {r['report_frames']} 帧")
        print('| 输入 | 线性：全部 | MLP：全部 | MLP：腕部水平 | MLP：腕部高度 | MLP：手指 |')
        print('|---|---|---|---|---|---|')
        m = r['mean']
        print(f"| 训练集的平均标签 | {m['all']:.3f} | {m['all']:.3f} | {m['wrist_xy']:.3f} | {m['wrist_z']:.3f} | {m['fingers']:.3f} |")
        for inputs in INPUTS:
            l, e = r['linear'][inputs], r['mlp'][inputs]
            print(f"| {inputs} | {l['all']:.3f} | {e['all']:.3f} | {e['wrist_xy']:.3f} | {e['wrist_z']:.3f} | {e['fingers']:.3f} |")


if __name__ == '__main__':
    main()
