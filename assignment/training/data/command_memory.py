"""The agent's memory of its own commands: the change of the commanded targets since the start of the episode.

At test time the agent reads only the two camera frames (Experiment 1.2). It may remember the actions it has
executed, and from them track how far its commanded targets have moved since the start, beginning from zero.

The environment moves the targets by targets <- clip(targets + clip(a, -1, 1) * action_scale, low, high)
(cube_pick/sharpa.py). The agent replays this rule on its own actions from a fixed start that is the same in every
scene: the open-hand finger pose (exactly the start of every episode) and the nominal wrist start NOMINAL_WRIST.
The true wrist start lies within 6 mm of it in x and y (it sits above box 0, whose position is jittered per scene)
and is exactly 0.205 m high. So the tracked change equals the true one except after the wrist has run into a
horizontal limit, where it can be off by at most that jitter. The value returned is the change, target - start,
not the target itself, so the scene's wrist start is never an input.
"""
import numpy as np

NOMINAL_WRIST = np.array([-.285, -.150, .205])   # middle of the wrist starts of 3000 scripted demonstration scenes
STRIDE = 5                                        # control steps per frame
DIM = 25


class CommandMemory:
    """Tracks the change of the commanded targets from the agent's executed actions.

    scale, low, high, fingers: the environment's action_scale, target limits and open-hand finger pose, which are
    constants of the hand model, the same in every scene."""
    def __init__(self, scale, low, high, fingers):
        self.scale = np.asarray(scale, np.float64)
        self.start = np.r_[NOMINAL_WRIST, np.asarray(fingers, np.float64)]
        self.low, self.high = np.asarray(low, np.float64), np.asarray(high, np.float64)
        self.reset()

    def reset(self):
        self.targets = self.start.copy()

    def step(self, action):
        self.targets = np.clip(self.targets+np.clip(action, -1, 1)*self.scale, self.low, self.high)

    @property
    def change(self):
        return (self.targets-self.start).astype(np.float32)


def command_change(memory, actions, frames):
    """The change at the start of each of `frames` frames, (frames, 25), replaying the executed control-step
    actions (steps, 25) of one episode; frame f comes before control step STRIDE*f."""
    memory.reset()
    out = np.zeros((frames, DIM), np.float32)
    for k, a in enumerate(actions[:STRIDE*(frames-1)]):
        memory.step(a)
        if (k+1) % STRIDE == 0:
            out[(k+1)//STRIDE] = memory.change
    return out


def from_env(env):
    """A CommandMemory with the constants of the hand model of `env` (a VariedBoxEnv)."""
    return CommandMemory(env.action_scale, env.low, env.high, env.open_fingers)
