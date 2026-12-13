"""Candidate variables the image-only student may lack (Experiment 3.6), computed from the simulator's truth.

They are inputs of probes and, with noise, of training; at test time they come from estimators that read only the
camera images. One state gives a vector of DIM floats, in metres:

  0:2  align        wrist minus the scripted grasp pose of the target box, horizontal (scripted.box_grasps: the
                    controller grasps box i with the wrist at box position - offset)
  2    align_valid  1 when no box is held and there is a target box, else 0 (and 0:2 are 0)
  3:5  place_xy     the held box minus the tower top, horizontal
  5    place_z      bottom of the held box minus top of the tower
  6    place_valid  1 when a box is held, else 0 (and 3:6 are 0)

The held box is a box lifted by the hand (signals.row_lifted; of two, the lower index). The tower top is the
highest box of the stable structure without the held box (the structure resume_script keeps), or with an empty
tower the goal centre at table height (z = 0). GROUPS gives the columns of each candidate with its valid bit.
"""
import numpy as np

from assignment.training.data.signals import row_lifted

DIM = 7
GROUPS = dict(align=[0, 1, 2], place_xy=[3, 4, 6], place_z=[5, 6])
METRES = dict(align=[0, 1], place_xy=[3, 4], place_z=[5])     # the columns that get estimation noise


def variables(wrist_xy, row, stable, target, offset_xy, goal_xy):
    """wrist_xy: the wrist's horizontal position; row: a simulator row (env.history entry); stable: box indices of
    the stable structure; target: the box the expert is handling (None: none); offset_xy: horizontal grasp offset
    of the target box (box_grasps(...)[target][0][:2]); goal_xy: the goal centre."""
    out = np.zeros(DIM, np.float32)
    pose, bounds = row['object_pose'], row['object_bounds']
    held = np.flatnonzero(row_lifted(row))
    if len(held):
        box = int(held[0])
        tower = [int(i) for i in stable if i != box]
        if tower:
            top = max(tower, key=lambda i: bounds[i, 1, 2])
            xy, z = pose[top, :2], bounds[top, 1, 2]
        else:
            xy, z = np.asarray(goal_xy), 0.
        out[3:5] = pose[box, :2]-xy
        out[5] = bounds[box, 0, 2]-z
        out[6] = 1
    elif target is not None:
        out[0:2] = np.asarray(wrist_xy)-(pose[target, :2]-np.asarray(offset_xy))
        out[2] = 1
    return out


def from_env(sim, target, grasps):
    """variables() of the current state of a VariedBoxEnv `sim`; grasps: scripted.box_grasps of the scene."""
    return variables(sim.data.qpos[sim.qids[:2]], sim.history[-1], sim.score()['object_indices'], target,
                     None if target is None else grasps[target][0][:2], (sim.config.goal_x, sim.config.goal_y))


def nearest_box(sim, grasps):
    """The box, among those neither in the stable structure nor on the ground, whose grasp pose is horizontally
    nearest the wrist (None: no such box). This is the target an estimator can read from an image; the probes'
    target is the scripted expert's box instead (the two agree while the hand comes down on a box)."""
    row, stable = sim.history[-1], set(sim.score()['object_indices'])
    wrist = sim.data.qpos[sim.qids[:2]]
    rest = [i for i in range(len(grasps)) if i not in stable and row['object_ground_contacts'][i] == 0]
    if not rest:
        return None
    return min(rest, key=lambda i: np.linalg.norm(wrist-(row['object_pose'][i, :2]-grasps[i][0][:2])))


def hand_pixels(sim, body='right_hand_C_MC'):
    """(cameras, 2): where the palm is in each camera image (env.CAMERAS order), as (column, row) in [0, 1] of
    the image's width and height. For training a hand locator only; at test time the location comes from the image."""
    import mujoco
    from cube_pick.env import CAMERAS
    point = sim.data.xpos[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, body)]
    out = []
    for name in CAMERAS:
        c = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        rel = sim.data.cam_xmat[c].reshape(3, 3).T@(point-sim.data.cam_xpos[c])
        f = .5/np.tan(np.deg2rad(sim.model.cam_fovy[c])/2)
        out.append([.5+f*rel[0]/-rel[2], .5-f*rel[1]/-rel[2]])
    return np.asarray(out, np.float32)
