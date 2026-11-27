"""The residual expert: the privileged teacher plus a learned residual, and the episodes it is trained on.

The expert is the teacher (teacher.ChunkMLP on task.features, frozen) plus a residual policy. At every control
step the simulator receives, for all 25 action values,

    clip(teacher action + scale * clip(residual, -1, 1), -1, 1)

with one scale for the three wrist values and one for the 22 finger values. The default wrist scale is 2/3 of
the action range, 10 mm per control step: the step of the scripted controller when it moves the wrist onto a box.
The teacher acts as in its own runs: one chunk at every block boundary, of which STRIDE actions are executed. The
residual is computed at every control step from the privileged observation of GraspEnv.observation(): the
teacher's features, the teacher's action of this step, the normal force of every hand part on every box, and the
alignment error (below). The contact forces are simulator ground truth; only the expert reads them.

The expert is trained on the student's state distribution. Every episode of GraspEnv starts at a state that a
closed-loop run of the student went through while its hand came down on a box (student_starts.py); from there the
expert acts. The student only provides the start states: the training data is what the expert does from them.
The student reaches states with two or three boxes in the tower much less often than states with none, and the
expert has to grasp all four boxes, so a sampled start first draws the number of boxes in the tower uniformly.

The alignment error is the horizontal vector from the wrist to the position at which the scripted controller
grasps the nearest box that is neither in the structure nor on the ground (the distance of the alignment upper
bound and of student_starts.py). The teacher does not reduce it, and its lifts fail when it is large.

GraspEnv is the first stage, up to a stable lift. An episode ends with
  success     a box has been lifted (signals.row_lifted) for `hold` consecutive control steps
  failure     a box falls to the ground
  truncation  after `horizon` control steps
The reward is StackTaskEnv's (task progress, potential-based shaping, a penalty for a box on the ground, an action
cost) plus one more potential-based term:
  grasp level   counts up to `grasp_parts` hand parts
  `shaping`     weights of the reach, grasp, lift and carry levels. The carry level is left out in this stage: it
                is the negative distance of a lifted box to the tower, so it drops at the moment of the lift, and
                these episodes end before the box is carried there.
  alignment     `align_weight` times the negative length of the alignment error, at most ALIGN_CAP; zero while a
                box is lifted or when no box is left. StackTaskEnv's reach level measures the fingertips' distance
                to the centre of a box, which does not say whether the hand is where a grasp succeeds.
The info of a step carries `placed`, the number of boxes in the tower at the start state of the episode, `offset`,
the length of the alignment error at the start state, and `grasp_offset`, its length at the last control step
before two or more hand parts press a box for the first time (nan while that has not happened).

PlaceEnv is the second stage, up to the box standing in the tower. It starts at the same states. An episode ends with
  success     the tower (signals.tower) has one box more than at the start and no hand part touches a box, for
              `hold` consecutive control steps
  failure     a box falls to the ground
  truncation  after `horizon` control steps (default 400; the scripted controller places a box in 370 on average)
The reward has the carry level back. The hand is `carrying` from the moment a box has been lifted for `hold`
consecutive control steps until fewer than two hand parts press a box (the definition of label_expert.py). While
it is carrying,
  the two alignment values of the observation hold the placement error: the horizontal vector from the box in the
    hand to where it goes (the centre of the highest box of the structure, or the goal while the structure is
    empty: the target of the carry level in signals.shaping_levels). This goes on while the box already stands on
    the tower with the hand still on it; the alignment error would there point at the box in the hand and look
    like a box to be grasped. In the first stage the values were zero while a box was lifted and an episode ended
    with the `hold` steps, so a residual of the first stage sees nothing new before that and can be continued.
    Both vectors say how far the thing that is being positioned is from where it has to be, which is the one
    input a student gets for it.
The alignment term of the reward counts until the first stable lift of the episode and is zero afterwards: after
the release the nearest box left is far away, and the term would take back more than the placement gives
(up to 20 * 0.1 against 20 * the height of a box).
A success adds `success_bonus` to the reward of its last step. Without it the release pays little: the task
progress of a box (20 * its height, 1.1 or 1.7) arrives when the hand lets go, and at that step the grasp and lift
levels fall to zero and the reach level to the distance of the next box, about 2 together; the episode ends there,
so what the reach level lost is not earned back.
The info also carries `lift`: whether a box was lifted for `hold` consecutive control steps (the first stage's success).
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.collect_dagger import restore
from assignment.training.data.signals import row_hand_parts, row_lifted
from assignment.training.data.student_starts import RADIUS
from assignment.training.data.task import FEATURES, StackTaskEnv, TaskConfig
from assignment.training.data.teacher import load_bc

FORCE_SCALE, FORCE_CLIP = .05, 5.
ALIGN_CAP = 2*RADIUS
OBS_DIM = FEATURES+RAW_ACTION_DIM+24+2
HORIZONS = dict(lift=150, place=400)                             # longest episode of the two stages, control steps
STUDENT_HORIZON = 1795
WRIST = 3


def list_starts(root, horizon):
    """[(file, state indices, boxes in the tower at those states)] of the start states under `root`
    (student_starts.py) that leave `horizon` control steps before the end of the student's episode; files without
    such a state are left out."""
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    out = []
    for f in files:
        with np.load(f) as d:
            keep = np.flatnonzero(d['step'] <= STUDENT_HORIZON-horizon)
            placed = d['placed'][keep]
        if len(keep):
            out.append((f, keep, placed))
    return out


def alignment_error(env, offsets):
    """The alignment error (m) at the state of the StackTaskEnv `env`, or None while a box is lifted or when no box
    is left. offsets: (boxes, 2) horizontal wrist offset of the scripted grasp of every box (student_starts.py)."""
    sim = env.env
    row = sim.history[-1]
    rest = ~env.members & (row['object_ground_contacts'] == 0)
    if not rest.any() or row_lifted(row).any():
        return None
    error = row['object_pose'][:, :2]-offsets-sim.data.qpos[sim.qids[:2]]
    return error[np.where(rest, np.linalg.norm(error, axis=1), np.inf).argmin()]


def placement_error(env):
    """The horizontal vector from the box in the hand (pressed by two or more hand parts, not in the structure) to
    where it goes: the centre of the highest box of the structure, or the goal while the structure is empty (the
    target of signals.shaping_levels' carry level). None when the hand presses no such box."""
    row = env.env.history[-1]
    held = (row_hand_parts(row)[0] >= 2) & ~env.members & (row['object_ground_contacts'] == 0)
    if not held.any():
        return None
    centres, top = row['object_pose'][:, :2], row['object_bounds'][:, 1, 2]
    target = centres[env.members][np.argmax(top[env.members])] if env.members.any() else np.asarray(env.goal)
    error = target-centres[held]
    return error[np.linalg.norm(error, axis=1).argmin()]


def expert_observation(model, features, base, row, error):
    """The residual's input: the teacher's features (task.features, normalized as the teacher `model` does), the
    teacher's action of this control step, the normal force of every hand part on every box, the alignment error."""
    force = row['object_hand_normal_force'].ravel()*FORCE_SCALE
    error = np.zeros(2) if error is None else np.clip(error/RADIUS, -ALIGN_CAP/RADIUS, ALIGN_CAP/RADIUS)
    return np.concatenate([np.clip((features-model.obs_mean.numpy())/model.obs_std.numpy(), -10, 10), base,
                           np.minimum(force, FORCE_CLIP), error]).astype(np.float32)


def teacher_block(model, features):
    """The STRIDE actions the teacher executes from a state with these features before it looks again."""
    with torch.no_grad():
        chunk = model(torch.from_numpy(features)[None])[0, :STRIDE].numpy()
    return np.clip(chunk, -1, 1).astype(np.float32)


def wrist_finger(scale):
    return np.r_[np.full(WRIST, scale[0]), np.full(RAW_ACTION_DIM-WRIST, scale[1])].astype(np.float32)


class Residual(nn.Module):
    """Gaussian policy over the 25 residual values with a state-independent standard deviation, and a value
    function. The last actor layer starts near zero, so the expert starts as the teacher.

    log_std: the initial log standard deviation of the two horizontal wrist values, of the wrist height and of the
    finger values. With the default scales of GraspEnv the defaults move the wrist target horizontally by about
    3 mm per control step, its height by 0.75 mm and a finger target by 0.4 degrees. The horizontal noise has to
    be that large: with 0.75 mm the hand strays only a few millimetres in an episode, the alignment term of the
    reward is lost in the difference between a lift and no lift, and the residual does not learn to move the wrist
    onto the box. The teacher holds the height by itself, not the horizontal position."""

    def __init__(self, width=256, log_std=(-1.2, -2.6, -1.4)):
        super().__init__()
        self.config = dict(width=width, log_std=tuple(log_std))
        body = lambda out: nn.Sequential(nn.Linear(OBS_DIM, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                         nn.Linear(width, out))
        self.actor, self.critic = body(RAW_ACTION_DIM), body(1)
        self.log_std = nn.Parameter(torch.tensor([log_std[0]]*2+[log_std[1]]+[log_std[2]]*(RAW_ACTION_DIM-WRIST), dtype=torch.float32))
        for net, gain in ((self.actor, .01), (self.critic, 1.)):
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, 2**.5)
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[-1].weight, gain)

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())


def save_residual(path, model, info):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(dict(state_dict=model.state_dict(), config=model.config, info=info), temp)
    temp.replace(path)


def load_residual(path, device='cpu'):
    blob = torch.load(path, map_location=device, weights_only=False)
    model = Residual(**blob['config']).to(device)
    model.load_state_dict(blob['state_dict'])
    return model.eval(), blob['info']


class GraspEnv:
    """One grasp of the residual expert from a start state of the student (see the module docstring).

    starts: directory written by student_starts.py; teacher: checkpoint of the teacher; scale: residual step of the
    wrist values and of the finger values, as fractions of the action range; gamma: the discount of the
    potential-based shaping, the one the learner uses. A sampled start draws the number of boxes in the tower
    uniformly from the numbers that occur, then a scene that has such states; it stays in the scene of the previous
    one for `scene_episodes` episodes, because building a new scene takes about as long as 50 control steps.
    """

    def __init__(self, starts, teacher, seed, horizon=HORIZONS['lift'], hold=20, grasp_parts=5, shaping=(2., 1., 5., 0.), align_weight=20.,
                 scale=(2/3, .2), gamma=.995, scene_episodes=4):
        torch.set_num_threads(1)
        self.starts = list_starts(starts, horizon)
        self.model, _ = load_bc(teacher)
        self.horizon, self.hold, self.scene_episodes = horizon, hold, scene_episodes
        self.align_weight, self.gamma = align_weight, gamma
        self.scale = wrist_finger(scale)
        self.env = StackTaskEnv(TaskConfig(target_count=4, horizon=10**9, terminate_on_ground=True,
                                           grasp_parts=grasp_parts, shaping=tuple(shaping), gamma=gamma), seed)
        self.rng = np.random.default_rng(seed)
        self.scenes = {k: [f for f, (_, _, placed) in enumerate(self.starts) if (placed == k).any()]
                       for k in np.unique(np.concatenate([placed for _, _, placed in self.starts]))}
        self.file, self.data, self.left, self.stage = None, None, 0, None

    def _load(self, file):
        if file != self.file:
            with np.load(self.starts[file][0]) as d:
                self.data = dict(seed=json.loads(str(d['meta']))['scene_seed'], step=d['step'], state=d['state'],
                                 placed=d['placed'], targets=d['targets'], offsets=d['offsets'],
                                 history={k[8:]: d[k] for k in d.files if k.startswith('history_')})
            self.file = file

    def reset(self, start=None):
        """start: (file index, state index) into list_starts, or None to sample one."""
        if start is None:
            if self.left == 0:
                self.stage = self.rng.choice(sorted(self.scenes))
                self._load(int(self.rng.choice(self.scenes[self.stage])))
                self.left = self.scene_episodes
            self.left -= 1
            _, keep, placed = self.starts[self.file]
            start = (self.file, int(self.rng.choice(keep[placed == self.stage])))
        self._load(start[0])
        data, i = self.data, start[1]
        self.env.reset(('init', data['seed']))
        sim = self.env.env
        rows = [{k: v[i, t] for k, v in data['history'].items()} for t in range(sim.history.maxlen)]
        restore(sim, data['state'][i], data['targets'][i], len(rows)-1, rows)   # rows: the 31 rows up to the state
        sim.elapsed_steps = int(data['step'][i])
        self.obs = self.env.begin()
        self.queue, self.t, self.held, self.placed = [], 0, 0, int(data['placed'][i])
        self.error = self._error()
        self.offset, self.grasp_offset = float(np.linalg.norm(self.error)), np.nan
        self.base = self._teacher()
        return self.observation()

    def _teacher(self):
        if not self.queue:
            self.queue = list(teacher_block(self.model, self.obs))
        return self.queue.pop(0)

    def _error(self):
        return alignment_error(self.env, self.data['offsets'])

    def _level(self):
        return 0. if self.error is None else -min(float(np.linalg.norm(self.error)), ALIGN_CAP)

    def _seen(self):
        return self.error

    def observation(self):
        return expert_observation(self.model, self.obs, self.base, self.env.env.history[-1], self._seen())

    def _done(self, row, info):
        """Whether the step that led to the simulator row `row` (StackTaskEnv info `info`) reached the goal of the episode."""
        self.held = self.held+1 if row_lifted(row).any() else 0
        return self.held >= self.hold

    def _info(self):
        return {}

    def step(self, residual):
        action = np.clip(self.base+self.scale*np.clip(residual, -1, 1), -1, 1).astype(np.float32)
        before, level = self.error, self._level()
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        self.t += 1
        row = self.env.env.history[-1]
        self.error = self._error()
        reward += self.align_weight*(self.gamma*self._level()-level)
        if np.isnan(self.grasp_offset) and before is not None and (row_hand_parts(row)[0] >= 2).any():
            self.grasp_offset = float(np.linalg.norm(before))
        lifted = bool(row_lifted(row).any())
        success = self._done(row, info)
        terminated = terminated or success
        truncated = not terminated and (truncated or self.t >= self.horizon)
        self.base = self._teacher()
        return self.observation(), float(reward), terminated, truncated, dict(
            success=success, lifted=lifted, ground=bool(info['ground']), grasp=float(self.env.levels[1]), placed=self.placed,
            offset=self.offset, grasp_offset=self.grasp_offset, **self._info())

    def close(self):
        self.env.close()


class PlaceEnv(GraspEnv):
    """One grasp and placement of the residual expert from a start state of the student (see the module docstring)."""

    def __init__(self, starts, teacher, seed, horizon=HORIZONS['place'], shaping=(2., 1., 5., 2.), success_bonus=2., **kwargs):
        super().__init__(starts, teacher, seed, horizon=horizon, shaping=shaping, **kwargs)
        self.success_bonus = success_bonus

    def reset(self, start=None):
        self.lift, self.carrying, self.rest = False, False, 0
        return super().reset(start)

    def _level(self):
        return 0. if self.lift else super()._level()

    def _seen(self):
        return placement_error(self.env) if self.carrying else self.error

    def _done(self, row, info):
        self.lift = super()._done(row, info) or self.lift
        self.carrying = bool((row_hand_parts(row)[0] >= 2).any()) and (self.carrying or self.held >= self.hold)
        self.rest = self.rest+1 if info['placed'] >= 1 and row['object_hand_contacts'].sum() == 0 else 0
        return self.rest >= self.hold

    def _info(self):
        return dict(lift=self.lift)

    def step(self, residual):
        obs, reward, terminated, truncated, info = super().step(residual)
        return obs, reward+self.success_bonus*info['success'], terminated, truncated, info


ENVS = dict(lift=GraspEnv, place=PlaceEnv)


class ResidualExpert:
    """The trained expert as a policy on any state of a scene: the teacher plus the mean action of a residual.

    teacher, residual: checkpoints; offsets: (boxes, 2) horizontal wrist offsets of the scripted grasps of the scene
    (student_starts.pregrasp_constants). A residual of the first stage was trained from the states in which a hand
    comes down on a box up to a stable lift, one of the second stage (train_residual.py --stage place) up to the
    box standing in the tower; it is only meaningful there, and the caller decides where to ask it.
    """

    def __init__(self, teacher, residual, offsets):
        torch.set_num_threads(1)
        self.model, _ = load_bc(teacher)
        self.net, info = load_residual(residual)
        self.scale, self.offsets = wrist_finger(info['scale']), offsets
        if info.get('stage', 'lift') != 'lift':                          # checkpoints of the first stage predate `stage`
            raise NotImplementedError('block() gives the observation of the first stage; a residual of the second stage '
                                      'needs the carrying state of PlaceEnv')

    def teacher_block(self, env):
        """The teacher's next STRIDE actions at the state of the StackTaskEnv `env`; the simulator is not stepped."""
        return teacher_block(self.model, env.observe(env.env.history[-1]))

    def block(self, env, rows):
        """(the expert's next STRIDE actions, its observation at the state): the expert really acts for STRIDE
        control steps, a new residual at every step, and the simulator is then put back.
        rows: the simulator rows of control steps 0..now (collect_dagger.restore)."""
        from assignment.training.data.collect_dagger import snapshot
        sim = env.env
        snap, step = snapshot(sim), sim.elapsed_steps
        kept = {k: getattr(env, k) for k in ('members', 'phi', 'levels', 'ground', 'steps', 'hold')}
        base, actions, first = self.teacher_block(env), [], None
        for k in range(STRIDE):
            row = sim.history[-1]
            obs = expert_observation(self.model, env.observe(row), base[k], row, alignment_error(env, self.offsets))
            first = obs if first is None else first
            with torch.no_grad():
                residual = self.net.actor(torch.from_numpy(obs)[None])[0].numpy()
            actions.append(np.clip(base[k]+self.scale*np.clip(residual, -1, 1), -1, 1).astype(np.float32))
            env.step(actions[-1])
        restore(sim, snap['state'], snap['targets'], step, rows)
        for k, v in kept.items():
            setattr(env, k, v)
        return np.stack(actions), first
