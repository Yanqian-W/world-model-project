"""Fine-tune a policy with the alignment-offset input on scripted demonstrations mixed with the scripted expert's
labels on the student's own states (Experiment 3.7; single GPU).

The student's states are the decision frames of collect_rollouts.py rollouts that scripts/test/variable_labels.py
labelled: the expert of the demonstrations (slot order, full grip), started in the state with resume_script, gives
its next block (5 control steps). Only that first block of the policy's chunk enters the loss (the others are
masked), and of that block only the wrist's horizontal actions (WRIST_XY of every control step): the labels of the
fingers and of the height are not the running expert's (the freshly started expert first moves its finger and height
targets to its own; Experiment 9.1), so those come from the demonstrations alone, which keep the loss on all actions.
The latent is the one the policy computed in the rollout; the alignment offset is the true one with the
estimator's definition (state_variables.nearest_box), from render_student_frames.py's frames of the same scene, with
estimation noise drawn as in finetune_align.py. The scenes with seed % 5 == 0 are only evaluated (eval_student).

States where the freshly started expert's labels are unreliable (Experiment 9.1: closing and releasing, where it opens
the hand again or rises) are left out: a box pressed by two or more hand parts (signals.row_hand_parts) while no box
is lifted (signals.row_lifted), at the frame's control step.

With --rise-rules, for the states where the freshly started expert's first block is its rise phase ('clear': it
first goes up, then moves to the box): those with the wrist not low and within the labels' commit radius of the
nearest box's grasp pose are left out (the expert only rises there, while the running expert would come down; the
horizontal label is about zero), and those with the wrist low also put the wrist's height in the loss (rise, then
retry: the horizontal label alone would only teach to stay put). Low is below the wrist's reset height (the rollout's
first proprio row) less 3 mm, as student_starts.pregrasp_constants.

--student-height puts the wrist's height in the loss of every student state (Experiment 10.3: on the expert's own
states, the fresh expert's height actions match the running expert's in the phases these states stand for).
--drop-tower-contact leaves out the two kinds of state where they do not (the running expert is releasing or
retreating there): with the wrist low and the expert continuing a descent, those whose box (the expert's) rests on
another box (object_contacts); with the expert in its rise phase and the wrist not low, those where the hand touches
a box (object_hand_contacts).

--drop-rise-touch leaves out the rise states (wrist low, expert in its rise phase) where the hand touches a box:
they teach rising when touching a box (Experiment 10.5). --keep-init-pressed puts the states left out for being
pressed back in, labelled with the --init policy's own first block (sampled from zero noise, given the true offset;
all actions in the loss): where the expert's labels are unreliable (it opens the hand again and rises), the policy
keeps what it did before (Experiment 10.5). --keep-init-near does the same for the rise-phase states that
--rise-rules leaves out (wrist not low, within the commit radius of a box: the hand over a box, about to come down,
where the fresh expert first rises; Experiment 10.6), and --high-xy-only keeps the height of the other rise-phase
states with the wrist not low (the hand moving to a box) out of the loss. --keep-init-others labels every kept student
state with the --init policy's block (all actions) except the low-wrist rise and descent states (kinds 'rise',
'descend_off', 'descend_on'): only the behaviour meant to change gets the expert's labels (Experiment 10.6).

--descend-weight w draws the states where the freshly started expert continues a descent with the wrist low (its
descend phase: within the commit radius of a box's grasp pose, it corrects the horizontal offset on the way down) w
times as often as the other student states (1: uniform). Every evaluation also reports, per kind of student
validation state (KINDS), the first block's error on the wrist's horizontal actions and on its height, and the
horizontal movement and height change of the predicted block (sampled from zero noise, as evaluated with noise 0)
against those of the label, in eval_student_kinds.

Every batch draws --student-fraction from the student's states and the rest from the demonstrations (as
finetune_align.py). --init is either an image-only policy, which gets the alignment input (starting at zero, as
finetune_align.py, with --estimator), or a finetune_align.py policy, whose input is kept (and its estimator, unless --estimator replaces it). With
--no-align an image-only --init stays image-only (the control without the alignment input; evaluated with --kind df):
the same data and losses, and the offsets are loaded but not used.

  python -m assignment.training.training.finetune_student --init outputs/train/align-vit128-10k/policy.pt \\
      --out outputs/train/student-align-10k --data dataset/script-demos-slot-self-collected/train \\
      --val-data dataset/script-demos-slot-self-collected/val --min-placed 4 \\
      --variables dataset/demo-variables-self-collected/slot-train --val-variables dataset/demo-variables-self-collected/slot-val \\
      --student t1-stuck b-stuck
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.signals import row_hand_parts, row_lifted
from assignment.training.training.finetune_align import (ALIGN, AlignData, AlignNoise, align_features, group_of,
                                                          use_variables)
from assignment.training.training.finetune_dagger import Mixture
from assignment.training.training.finetune_policy import EpisodeData, evaluate
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy

WRIST_XY = [0, 1]          # raw action columns of the wrist's horizontal target
WRIST_Z = 2
LOW_MARGIN_M = .003        # as student_starts.pregrasp_constants
VAL_MOD, VAL = 5, 0         # student scenes only evaluated: seed % 5 == 0 (as the probes and the estimators)
ALIGNED_MM = 10            # descend states split at this offset in the per-kind report
KINDS = ('rise', 'high', 'descend_off', 'descend_on', 'lift', 'lower', 'pressed', 'near')
RISING = .5                # the per-kind report's share of blocks raising the wrist by more than this (raw units)
TRUTH = ('object_hand_normal_force', 'object_table_contacts', 'object_contacts', 'object_hand_contacts', 'object_bounds')


def pressed_unlifted(truth, step):
    """Whether, at control step `step` of a rollout, a box is pressed by two or more hand parts and none is lifted."""
    row = {k: truth[k][step] for k in TRUTH}
    return bool((row_hand_parts(row)[0] >= 2).any() and not row_lifted(row).any())


def student_episode(labels, rollout, frames_dirs):
    """(latents, labels (n, 5, 25), true variables (n, 7), phases, kept mask, wrist low, commit radius, the expert's
    box resting on another box, the hand touching a box) of one labelled episode."""
    with np.load(labels) as d:
        f, label, phase, box = d['frame'], d['label'], d['phase'], d['box']
        commit = np.full(len(f), json.loads(str(d['meta']))['commit_radius'])
    seed = int(Path(labels).stem)
    frames = [Path(d)/'episodes'/f'{seed}.npz' for d in frames_dirs if (Path(d)/'episodes'/f'{seed}.npz').exists()]
    if len(frames) != 1:
        raise FileNotFoundError(f'scene {seed}: {len(frames)} rendered frame files in {frames_dirs}')
    with np.load(frames[0]) as d:
        index = {int(x): i for i, x in enumerate(d['frame'])}
        variables = d['variables'][[index[int(x)] for x in f]]
    with np.load(rollout) as d:
        z = d['latents'][f].astype(np.float32)
        truth = {k: d['truth_'+k] for k in TRUTH}
        wrist_z = d['proprio'][:, 2]
    keep = np.array([not pressed_unlifted(truth, STRIDE*int(x)) for x in f], bool)
    low = wrist_z[STRIDE*f] < wrist_z[0]-LOW_MARGIN_M
    on_box = np.array([b >= 0 and truth['object_contacts'][STRIDE*int(x)][b].sum() > 0 for x, b in zip(f, box)], bool)
    touch = truth['object_hand_contacts'][STRIDE*f].sum(1) > 0
    return z, label, variables, phase, keep, low, commit, on_box, touch


class StudentLabelData:
    """GPU-resident labelled student states; samples (latent, chunk with the label as its first block, mask of the
    first block, true alignment offset), like EpisodeData."""

    def __init__(self, names, split, info, horizon, device, labels_root, rollouts_root, frames_root, rise_rules=False,
                 descend_weight=1., height=False, drop_tower_contact=False, drop_rise_touch=False, init_policy=None,
                 init_pressed=False, init_near=False, high_xy_only=False, init_others=False):
        """init_policy: a function of (latents, true variables) giving the raw first blocks (n, 5, 25) that label
        the pressed states (init_pressed, --keep-init-pressed) and the states over a box the rise rules leave out
        (init_near, --keep-init-near)."""
        a_mean, a_std = np.asarray(info['action_mean'], np.float32), np.asarray(info['action_std'], np.float32)
        jobs = []
        for name in names:
            files = sorted((Path(labels_root)/name/'episodes').glob('*.npz'))
            if not files:
                raise FileNotFoundError(f'no labelled episodes in {labels_root}/{name}')
            frames_dirs = [Path(frames_root)/f'{name}-train', Path(frames_root)/f'{name}-val']
            jobs += [(f, Path(rollouts_root)/name/'episodes'/f.name, frames_dirs) for f in files
                     if (int(f.stem) % VAL_MOD == VAL) == (split == 'val')]
        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(lambda j: student_episode(*j), jobs))
        z, label, variables, phase, keep, low, commit, on_box, touch = [np.concatenate(x) for x in zip(*parts)]
        columns = np.zeros((len(keep), RAW_ACTION_DIM), np.float32)
        columns[:, WRIST_XY] = 1
        if height:
            columns[:, WRIST_Z] = 1
        pressed = ~keep
        rise_stats = {}
        if drop_rise_touch:
            rise_touch = keep & (phase == 'clear') & low & touch
            rise_stats.update(dropped_rise_touch=int(rise_touch.sum()))
            keep = keep & ~rise_touch
        if drop_tower_contact:
            tower = keep & (phase == 'descend') & low & on_box
            touching = keep & (phase == 'clear') & ~low & touch
            rise_stats.update(dropped_descend_on_box=int(tower.sum()), dropped_high_touch=int(touching.sum()))
            keep = keep & ~tower & ~touching
        if rise_rules:
            rising = phase == 'clear'
            near = (variables[:, 2] > 0) & (np.hypot(variables[:, 0], variables[:, 1]) < commit)
            drop = rising & ~low & near & keep
            lifting = rising & low & keep
            columns[lifting, WRIST_Z] = 1
            if high_xy_only:
                columns[rising & ~low, WRIST_Z] = 0
            rise_stats.update(dropped_rise_near=int(drop.sum()), height_in_loss=int(lifting.sum()))
            keep = keep & ~drop
        over_box = drop if rise_rules and init_near else np.zeros(len(keep), bool)
        if (init_near or high_xy_only) and not rise_rules:
            raise ValueError('init_near and high_xy_only need rise_rules')
        offset_mm = np.where(variables[:, 2] > 0, np.hypot(variables[:, 0], variables[:, 1])*1000, np.inf)
        descending = (phase == 'descend') & low & ~pressed
        kind = np.where(phase == 'clear', np.where(low, 'rise', 'high'),
                        np.where(descending, np.where(offset_mm >= ALIGNED_MM, 'descend_off', 'descend_on'), phase))
        if (init_pressed or init_near or init_others) and init_policy is None:
            raise ValueError('init_pressed, init_near and init_others need init_policy')
        others = keep & ~np.isin(kind, ['rise', 'descend_off', 'descend_on'])
        for flag, states, name in ((init_pressed, pressed, 'pressed'), (init_near, over_box, 'near'),
                                   (init_others, others, 'others')):
            if flag:
                label = label.copy()
                label[states] = init_policy(z[states], variables[states])
                columns[states] = 1
                if name != 'others':
                    kind[states] = name
                keep = keep | states
                rise_stats[f'init_labelled_{name}'] = int(states.sum())
                if name == 'near':
                    rise_stats['dropped_rise_near'] -= int(states.sum())
        if not set(kind[keep]) <= set(KINDS)|{'descend'}:
            raise ValueError(f'unexpected kinds of student states: {set(kind[keep])}')
        self.stats = dict(episodes=len(jobs), states=len(keep), **rise_stats,
                          dropped_pressed=int(len(keep)-keep.sum()-sum(v for k, v in rise_stats.items()
                                                                        if k.startswith('dropped'))),
                          height_columns=int(columns[keep][:, WRIST_Z].sum()),
                          kept_by_phase=dict(Counter(phase[keep].tolist())),
                          kept_align_groups=np.bincount(group_of(torch.from_numpy(variables[keep][:, ALIGN])).numpy(),
                                                        minlength=6).tolist(),
                          kept_by_kind=dict(Counter(kind[keep].tolist())))
        self.device, self.horizon = device, horizon
        self.z_mean = torch.tensor(info['z_mean'], dtype=torch.float32, device=device)
        self.z_std = torch.tensor(info['z_std'], dtype=torch.float32, device=device)
        self.z = torch.from_numpy(z[keep]).to(device)
        self.actions = torch.from_numpy((label[keep].reshape(int(keep.sum()), -1)-a_mean)/a_std).to(device)
        self.proprio = torch.from_numpy(variables[keep][:, ALIGN]).to(device)
        self.dims = torch.from_numpy(np.tile(columns[keep], STRIDE)).to(device)
        self.a_mean = torch.from_numpy(a_mean).to(device)
        self.a_std = torch.from_numpy(a_std).to(device)
        self.kinds = {k: torch.from_numpy(np.flatnonzero(kind[keep] == k)).to(device) for k in KINDS}
        self.weights = (None if descend_weight == 1 else
                        torch.from_numpy(np.where(descending[keep], descend_weight, 1.)).float().to(device))

    def sample(self, generator, batch):
        if self.weights is None:
            g = torch.randint(len(self.z), (batch,), device=self.device, generator=generator)
        else:
            g = torch.multinomial(self.weights, batch, replacement=True, generator=generator)
        z = (self.z[g]-self.z_mean)/self.z_std
        actions = torch.zeros(batch, self.horizon, self.actions.size(1), device=self.device)
        actions[:, 0] = self.actions[g]
        mask = torch.zeros(batch, self.horizon, dtype=torch.bool, device=self.device)
        mask[:, 0] = True
        return z[:, None], actions, mask, self.proprio[g], self.dims[g][:, None]


class WithDims:
    """A data source whose batches carry the action columns of their loss: (B, 1, block dim) weights 0/1."""

    def __init__(self, data, columns):
        self.data, self.noise_gen = data, data.noise_gen
        block = torch.zeros(STRIDE, RAW_ACTION_DIM)
        block[:, columns] = 1
        self.dims = block.view(1, 1, -1).to(data.data.device)

    def sample(self, generator, batch):
        return *self.data.sample(generator, batch), self.dims.expand(batch, -1, -1)


class First4:
    """A data source without the loss columns its batches carry (for evaluate())."""

    def __init__(self, data):
        self.data, self.noise_gen = data, data.noise_gen

    def sample(self, generator, batch):
        return self.data.sample(generator, batch)[:4]


def masked_loss(model, z, actions, mask, dims, generator, proprio):
    """DFPolicy.loss with the per-token error averaged over the action columns `dims` marks instead of all."""
    t = torch.rand(actions.shape[:2], device=actions.device, generator=generator)
    eps = torch.randn(actions.shape, device=actions.device, generator=generator)
    x = (1-t[..., None])*actions+t[..., None]*eps
    err = (model(z, x, t, proprio).float()-(eps-actions)).square()
    err = (err*dims).sum(-1)/dims.sum(-1)
    return (err*mask).sum()/mask.sum().clamp(min=1)


@torch.no_grad()
def evaluate_columns(model, data, generator, columns, batch=4096):
    """Mean squared error of the first predicted block on the given raw action columns (every control step)."""
    z, actions, mask, proprio = data.sample(generator, batch)
    with autocast(amp_dtype(training=True)):
        pred = model.sample(z, 1, generator=generator, proprio=proprio)[:, 0].float()
    err = (pred-actions[:, 0]).square().view(batch, STRIDE, RAW_ACTION_DIM)[:, :, columns]
    return float(err[mask[:, 0]].mean())


@torch.no_grad()
def evaluate_kinds(model, data, noise, noise_gen):
    """Per kind of state of a StudentLabelData: the first block's mean squared error (normalized actions) on the
    wrist's horizontal columns and on its height column, the mean horizontal movement and the mean height change over
    the block (raw action units) of the prediction, sampled from zero noise, and of the label. noise: AlignNoise or
    None."""
    out = {}
    for name, idx in data.kinds.items():
        if not len(idx):
            continue
        v = data.proprio[idx]
        z = ((data.z[idx]-data.z_mean)/data.z_std)[:, None]
        with autocast(amp_dtype(training=True)):
            pred = model.sample(z, 1, proprio=align_features(v if noise is None else noise(v, noise_gen)),
                               noise=0)[:, 0].float()
        label = data.actions[idx]
        err = (pred-label).square().view(len(idx), STRIDE, RAW_ACTION_DIM)
        raw = lambda a: (a*data.a_std+data.a_mean).view(len(idx), STRIDE, RAW_ACTION_DIM).sum(1)
        p, l = raw(pred), raw(label)
        out[name] = dict(states=len(idx), mse_wrist_xy=float(err[:, :, WRIST_XY].mean()),
                         mse_wrist_z=float(err[:, :, WRIST_Z].mean()),
                         move_pred=float(p[:, WRIST_XY].norm(dim=1).mean()),
                         move_label=float(l[:, WRIST_XY].norm(dim=1).mean()),
                         height_pred=float(p[:, WRIST_Z].mean()), height_label=float(l[:, WRIST_Z].mean()),
                         rising_pred=float((p[:, WRIST_Z] > RISING).float().mean()),
                         rising_label=float((l[:, WRIST_Z] > RISING).float().mean()))
    return out


def init_blocks(ckpt, info, device, batch=2048):
    """A function of (latents, true variables) giving the checkpoint's raw first blocks (n, 5, 25), sampled from
    zero noise with the true alignment offset as input."""
    model = DFPolicy(PolicyConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    z_mean = torch.tensor(info['z_mean'], dtype=torch.float32, device=device)
    z_std = torch.tensor(info['z_std'], dtype=torch.float32, device=device)
    a_mean = torch.tensor(info['action_mean'], dtype=torch.float32, device=device)
    a_std = torch.tensor(info['action_std'], dtype=torch.float32, device=device)

    @torch.no_grad()
    def blocks(z, variables):
        out = []
        for s in range(0, len(z), batch):
            zt = (torch.from_numpy(z[s:s+batch]).to(device)-z_mean)/z_std
            prop = align_features(torch.from_numpy(variables[s:s+batch][:, ALIGN]).to(device))
            with autocast(amp_dtype(training=True)):
                out.append(model.sample(zt[:, None], 1, proprio=prop, noise=0)[:, 0].float()*a_std+a_mean)
        return torch.cat(out).view(len(z), STRIDE, RAW_ACTION_DIM).cpu().numpy()
    return blocks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', type=Path, required=True, help='Image-only or finetune_align.py policy to start from')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='Scripted demonstrations (train)')
    p.add_argument('--val-data', type=Path, required=True, help='Scripted demonstrations (validation)')
    p.add_argument('--variables', type=Path, required=True, help='demo_variables.py output of --data')
    p.add_argument('--val-variables', type=Path, required=True, help='demo_variables.py output of --val-data')
    p.add_argument('--min-placed', type=int, default=0)
    p.add_argument('--student', nargs='+', required=True, help='Rollout names (e.g. t1-stuck b-stuck)')
    p.add_argument('--student-fraction', type=float, default=.2)
    p.add_argument('--labels-root', type=Path, default=Path('dataset/variable-labels-self-collected'))
    p.add_argument('--rollouts-root', type=Path, default=Path('dataset/self-rollouts-self-collected'))
    p.add_argument('--frames-root', type=Path, default=Path('dataset/student-frames-self-collected'))
    p.add_argument('--estimator', type=Path,
                   help='estimator.pt: needed for an image-only --init; for a finetune_align.py --init it replaces the '
                        "init's estimator (the noise is drawn from its errors, and it is the test-time estimator)")
    p.add_argument('--no-align', action='store_true', help='Keep an image-only --init image-only (no alignment input)')
    p.add_argument('--rise-rules', action='store_true',
                   help='Drop rise-phase states near a box with the wrist high; learn the height of those with it low')
    p.add_argument('--student-height', action='store_true', help="Put the wrist's height in every student state's loss")
    p.add_argument('--drop-tower-contact', action='store_true',
                   help='Drop descents over a box resting on another box and rise states with the hand on a box')
    p.add_argument('--drop-rise-touch', action='store_true', help='Drop rise states with the hand touching a box')
    p.add_argument('--keep-init-pressed', action='store_true',
                   help="Put the pressed states back in, labelled with --init's own first block (all actions)")
    p.add_argument('--keep-init-near', action='store_true',
                   help="Put the rise-phase states over a box back in (with --rise-rules), labelled with --init's block")
    p.add_argument('--keep-init-others', action='store_true',
                   help="Label every student state but the low rise and descent ones with --init's block")
    p.add_argument('--high-xy-only', action='store_true',
                   help='Keep the height of the rise-phase states with the wrist not low out of the loss')
    p.add_argument('--descend-weight', type=float, default=1.,
                   help='Sampling weight of the student states continuing a descent with the wrist low (others: 1)')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    base = dict(ckpt['info'])
    cfg = PolicyConfig(**ckpt['config'])
    if args.no_align:
        if cfg.proprio_dim or args.estimator is not None:
            raise SystemExit('--no-align needs an image-only --init and no --estimator')
        estimator = None
    elif cfg.proprio_dim:
        if base.get('extra_input') != 'align':
            raise SystemExit(f'{args.init} must be image-only or a finetune_align.py policy')
        estimator = Path(base['estimator']) if args.estimator is None else args.estimator
    else:
        if args.estimator is None:
            raise SystemExit('an image-only --init needs --estimator')
        estimator = args.estimator
    train = use_variables(EpisodeData(args.data, base, cfg.horizon, device, min_placed=args.min_placed), args.variables)
    val = use_variables(EpisodeData(args.val_data, base, cfg.horizon, device, proprio_stats=train.proprio_stats,
                                    min_placed=args.min_placed), args.val_variables)
    roots = (args.labels_root, args.rollouts_root, args.frames_root)
    init = args.keep_init_pressed or args.keep_init_near or args.keep_init_others
    if init and not cfg.proprio_dim:
        raise SystemExit('--keep-init-pressed and --keep-init-near need an --init with the alignment input')
    rules = dict(rise_rules=args.rise_rules, height=args.student_height, drop_tower_contact=args.drop_tower_contact,
                 drop_rise_touch=args.drop_rise_touch, init_policy=init_blocks(ckpt, base, device) if init else None,
                 init_pressed=args.keep_init_pressed, init_near=args.keep_init_near, high_xy_only=args.high_xy_only,
                 init_others=args.keep_init_others)
    student = StudentLabelData(args.student, 'train', base, cfg.horizon, device, *roots, **rules,
                               descend_weight=args.descend_weight)
    student_val = StudentLabelData(args.student, 'val', base, cfg.horizon, device, *roots, **rules)
    noise = None if args.no_align else AlignNoise(estimator.parent, device)
    batches = Mixture(WithDims(AlignData(train, noise, args.seed), list(range(RAW_ACTION_DIM))),
                      [AlignData(student, noise, args.seed+1)], [args.student_fraction])
    evals = dict(eval=AlignData(val, noise), **({} if args.no_align else dict(eval_truth=AlignData(val, None))),
                 eval_student=First4(AlignData(student_val, noise)), eval_student_train=First4(AlignData(student, noise)))
    sizes = dict(train_episodes=train.episodes, train_anchors=len(train.anchors), val_episodes=val.episodes,
                 student=student.stats, student_val=student_val.stats, noise=None if noise is None else noise.summary)
    if not args.no_align:
        base.update(extra_input='align', estimator=str(estimator))
        if not cfg.proprio_dim:
            cfg.proprio_dim = len(ALIGN)
    model = DFPolicy(cfg).to(device)
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    if unexpected or any(not k.startswith('prop_in.') for k in missing) or (missing and ckpt['config']['proprio_dim']):
        raise SystemExit(f'checkpoint does not match the model: missing {missing}, unexpected {unexpected}')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(base, args=json.loads(json.dumps(vars(args), default=str)), init=str(args.init),
                init_step=base.get('step'), parameters=sum(prm.numel() for prm in model.parameters()), **sizes)
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    kind_gen = torch.Generator(device)

    def evaluate_all():
        out = {}
        for name, data in evals.items():
            val_gen.manual_seed(1234)
            data.noise_gen.manual_seed(1234)
            out[name] = evaluate(ema, data, val_gen, True)
            val_gen.manual_seed(1234)
            data.noise_gen.manual_seed(1234)
            out[name]['mse_first_wrist_xy'] = evaluate_columns(ema, data, val_gen, WRIST_XY)
        kind_gen.manual_seed(1234)
        out['eval_student_kinds'] = evaluate_kinds(ema, student_val, noise, kind_gen)
        return out

    start = dict(step=0, **evaluate_all())
    print(json.dumps(dict(stage='start', **sizes, parameters=info['parameters'], **start)), flush=True)
    log = open(args.out/'train-log.jsonl', 'a')
    log.write(json.dumps(start)+'\n')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, actions, mask, extra, dims = batches.sample(gen, args.batch)
        with autocast(dtype):
            loss = masked_loss(model, z, actions, mask, dims, gen, extra)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-args.ema)
        running.append((loss.item(), grad))
        if step % 100 == 0 or step == args.steps:
            loss_avg, grad_avg = [sum(v)/len(v) for v in zip(*running)]
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                row.update(evaluate_all())
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
