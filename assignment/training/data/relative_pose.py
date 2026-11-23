"""Hand-to-box input: for every box, the scripted controller's grasp pose relative to the wrist.

Per box BOX_FEATURES values, 24 for the four boxes of the task:
  3  wrist position at which the scripted controller grasps the box, minus the wrist position now (m)
  2  edge length and height of the box (m)
  1  the box is part of the structure in the goal zone (signals.structure)

Everything is read from the simulator's state, so a policy that is given this input is a diagnostic upper bound.
"""
import numpy as np

from assignment.training.data.scripted import box_grasps

BOX_FEATURES = 6


def box_constants(env, seed):
    """Per box of the scene: (boxes, 3) wrist offset of the scripted grasp (scripted.box_grasps: the wrist grasps
    a box at box position - offset) and (boxes, 2) edge length and height."""
    grasps = box_grasps(env, seed)
    offsets = np.stack([grasps[box][0] for box in range(len(grasps))])
    sizes = np.array([spec.size[1:] for spec in env.config.objects])
    return offsets, sizes


def relative_pose(position, wrist, members, offsets, sizes):
    """(..., boxes*BOX_FEATURES) float32 from the box positions (..., boxes, 3), the wrist position (..., 3) and the
    structure membership (..., boxes) of one or more frames of a scene with the given box_constants."""
    grasp = position-offsets-wrist[..., None, :]
    static = np.broadcast_to(sizes, grasp.shape[:-1]+(2,))
    return np.concatenate([grasp, static, members[..., None]], -1).reshape(*grasp.shape[:-2], -1).astype(np.float32)
