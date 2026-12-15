"""Alignment-input policy agent with the finger reset: the agent of the best system (evaluate.py --kind servo).

The policy (finetune_student.py, outputs/train/best.pt) reads the alignment offset the estimator finds in the current
frame (align_agent.py). Its finger actions do not bring the finger targets back to the open pose after a grasp and a
release: the targets drift over the episode, partly because some open or closed targets sit at a joint limit where the
change is clipped, and with the drifted pose the policy closes the hand about 20 mm above the box.

open_fingers: at each decision that starts a descent on a box (the estimator sees no held box and a target box, the
commanded wrist is below the start height by more than low_m and the finger closure is below closure_max; true now and
not at the previous decision), the finger targets of that block move to the hand model's open pose (the uniform
grasp's open pose of a 50 mm box) by at most one full finger action (0.15 rad) per control step, replacing the
policy's finger actions of that block.

grasp_correct / place_correct (off in the best system; Experiment.md, the correction's upper bound): at each decision
the horizontal wrist actions of the block are replaced with a move that cancels the offset the estimator reads,
  grasp: descending on a box as above and the alignment offset within grasp_radius: at most grasp_step per control step
         (the scripted descend limit);
  place: a box held, its bottom less than place_height above the tower top and its horizontal offset from the tower
         top within place_radius: at most place_step per control step (the scripted transport limit).
Everything else is the policy's.

The commanded wrist height and the finger closure come from the agent's memory of its own actions, counted from zero
(command_memory.py); the start height is exactly the reset height. Closure is the finger change projected on the
open -> closed direction of the uniform grasp of a 50 mm box (0 open, 1 closed), a constant of the hand model. The
agent reads only the frames, so it runs under the official evaluate.py; the estimator's time is part of the agent's.
end() adds the estimator's 7 variables at every decision (servo_variables, state_variables.py) and the decisions at
which the fingers were reset (servo_opened).
"""
import numpy as np
import torch

from assignment.training.planning.align_agent import AlignPolicyAgent


def grasp_poses():
    """{box width (m): (open, closed) finger poses of the uniform grasp} for 50, 55 and 60 mm boxes (scene 0 has all
    three; the poses depend only on the width)."""
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), 0)
    env.reset(('init', 0))
    grasps = box_grasps(env.env, 0, full_grip=True)
    out = {round(env.env.config.objects[b].size[0], 3): (g[1], g[2]) for b, g in grasps.items()}
    if np.abs(out[.05][0]-env.env.open_fingers).max() > 1e-9:
        raise ValueError('the 50 mm open pose is expected to be the hand model\'s open fingers')
    env.close()
    return out


class ServoAlignAgent(AlignPolicyAgent):
    def __init__(self, policy_path, device='cuda', open_fingers=False, low_m=.003, closure_max=.3, grasp_correct=False,
                 grasp_radius=.05, grasp_step=.01, place_correct=False, place_height=.08, place_radius=.06,
                 place_step=.005, **kwargs):
        from assignment.training.data.command_memory import from_env
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0)
        self.memory = from_env(env)
        env.close()
        open_, closed50 = grasp_poses()[.05]
        self.open_pose, self.closure_dir = open_, closed50-open_
        self.open_fingers, self.low_m, self.closure_max = open_fingers, low_m, closure_max
        self.grasp = dict(on=grasp_correct, radius=grasp_radius, step=grasp_step)
        self.place = dict(on=place_correct, height=place_height, radius=place_radius, step=place_step)
        super().__init__(policy_path, device, **kwargs)

    def reset(self, seed=None):
        super().reset(seed)
        self.memory.reset()
        self.executed, self.variables, self.opened = None, [], []
        self.was_descending = False

    def end(self):
        return dict(super().end(), servo_variables=np.asarray(self.variables, np.float32).reshape(-1, 7),
                    servo_opened=np.asarray(self.opened, np.int32))

    def _extra(self, z):
        from assignment.training.training.estimator import Estimator
        from assignment.training.training.finetune_align import ALIGN, align_features
        x = torch.from_numpy(np.ascontiguousarray(self.frame)).to(self.device)[None]
        with self._autocast():
            v = Estimator.variables(self.estimator(x))
        self.estimates.append(v[0, ALIGN].cpu().numpy())
        self.decision = v[0].cpu().numpy()
        return align_features(v[:, ALIGN])[0]

    def _closure(self):
        change = self.memory.change
        return float(change[3:]@self.closure_dir/(self.closure_dir@self.closure_dir))

    def _descending(self, v):
        return bool(v[2] > 0 and v[6] == 0 and self.memory.change[2] < -self.low_m and self._closure() < self.closure_max)

    def step(self, frame):
        if self.executed is not None:
            for a in self.executed:
                self.memory.step(a)
        fresh = not self.queue
        block = super().step(frame).copy()
        if fresh:
            v = self.decision
            self.variables.append(v)
            descending = self._descending(v)
            entering, self.was_descending = descending and not self.was_descending, descending
            if self.open_fingers and entering:
                self.opened.append(len(self.variables)-1)
                self._open(block)
            if self.grasp['on'] and descending and np.linalg.norm(v[0:2]) < self.grasp['radius']:
                self._shift(block, v[0:2], self.grasp['step'])
            elif self.place['on'] and self._placing(v):
                self._shift(block, v[3:5], self.place['step'])
        if self.stuck_memory is not None:
            self.pending = block
        self.executed = block
        return block

    def _open(self, block):
        """Replace the finger actions of block with a move to the open pose, one full action per step at most."""
        fingers = self.memory.targets[3:].copy()
        scale = self.memory.scale[3:]
        for k in range(len(block)):
            block[k, 3:] = np.clip((self.open_pose-fingers)/scale, -1, 1)
            fingers = np.clip(fingers+block[k, 3:]*scale, self.memory.low[3:], self.memory.high[3:])

    def _placing(self, v):
        return bool(v[6] > 0 and -.01 < v[5] < self.place['height'] and np.linalg.norm(v[3:5]) < self.place['radius'])

    def _shift(self, block, offset, step):
        """Replace the horizontal wrist actions of block with a move by -offset, at most step (m) per control step."""
        remaining = -np.asarray(offset, np.float64)
        for k in range(len(block)):
            d = np.clip(remaining, -step, step)
            block[k, :2] = d/self.memory.scale[:2]
            remaining = remaining-d
