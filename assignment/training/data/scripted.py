"""Scripted stacking policies with optional recovery and plan variation.

Extends VariedBoxController without changing it. Recovery continues after a
failed grasp, drop or collapse instead of stopping; plan variation perturbs
waypoints/grasp pose/speed of the plan and is distinct from action noise.
"""
from collections import Counter

import numpy as np

from assignment.training.data.signals import row_lifted
from cube_pick.varied_boxes import VariedBoxController

VARIATION = dict(speed=(.75, 1.25), grasp_offset_m=.004, extra_clearance_m=(0., .04), place_offset_m=.004)
ORDER_RULES = ('slot', 'height_slot')
FLEXION = ('PIP', 'DIP', 'IP', 'MCP_FE')
FULL_GRIP = .3      # closure margin of a 60 mm box over the calibrated grasp (cube_pick/varied_boxes.py)


class ScriptedStackPolicy(VariedBoxController):
    """order_rule (None: the controller's own order, shorter boxes first and, at equal height, heavier first; the
    mass depends on the box's width, which the camera barely resolves):
      'slot'          the boxes' index, which is their slot on the table (box_stacking.box_scene); box 0 is the one
                      the hand starts above
      'height_slot'   shorter boxes first, at equal height by index
    full_grip: close the fingers on every box as the controller does on a 60 mm box, instead of by width and colour.
    """
    def __init__(self, env, mode='nominal', seed=0, recovery=False, variation=None,
                 max_retries=3, max_object_retries=2, policy_seed=0, sweep=False, order_rule=None, full_grip=False):
        # Intervention parameters follow the scene seed (paired with nominal);
        # plan variation follows the per-episode policy seed.
        super().__init__(env, mode, seed)
        if order_rule is not None:
            if order_rule not in ORDER_RULES:
                raise ValueError(f'Unknown order_rule: {order_rule}')
            boxes = range(len(env.config.objects))
            self.order = (list(boxes) if order_rule == 'slot' else
                          sorted(boxes, key=lambda i: (env.config.objects[i].size[2], i)))
            self.profiles.order = self.order.copy()
        self.full_grip = full_grip
        self.recovery, self.max_retries, self.max_object_retries = recovery, max_retries, max_object_retries
        self.retries = 0
        self.object_retries = Counter()
        self.rank = {i: r for r, i in enumerate(self.order)}
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, policy_seed, 162028]))
        self.variation = None
        if variation:
            ranges = dict(VARIATION, **({} if variation is True else variation))
            self.variation = dict(ranges=ranges, speed=float(self.rng.uniform(*ranges['speed'])), placements=[])
        self.sweep = dict(depth_m=float(self.rng.uniform(.015, .04)), step=None) if sweep else None
        self.parameters.update(recovery=recovery, plan_variation=self.variation, sweep=self.sweep,
                               order_rule=order_rule, full_grip=full_grip)

    def transition(self, env, phase, **extra):
        if phase == 'stop' and self.recovery and self.recover(env):
            return
        super().transition(env, phase, **extra)

    def recover(self, env):
        if self.retries >= self.max_retries:
            return False
        truth = env.privileged()
        stable = sorted(env.score()['object_indices'], key=lambda i: truth['object_bounds'][i, 1, 2])
        self.object_retries[self.index] += 1
        candidates = sorted((i for i in range(len(self.order))
                             if i not in stable and truth['object_ground_contacts'][i] == 0
                             and self.object_retries[i] <= self.max_object_retries),
                            key=self.rank.get)
        if not candidates:
            return False
        self.retries += 1
        self.events.append(dict(step=env.elapsed_steps, phase='recovery', retry=self.retries,
                                failed_object=int(self.index), stable=[int(i) for i in stable],
                                candidates=[int(i) for i in candidates]))
        self.order = [int(i) for i in stable+candidates]
        self.profiles.order = self.order.copy()
        self.profiles.active_cycle = -1
        self.cursor = len(stable)
        self.done = False
        # Scripted interventions target one placement; retries use the nominal plan.
        self.mode = 'nominal'
        super().transition(env, 'select')
        return True

    def select(self, env):
        super().select(env)
        if not self.done and self.full_grip and self.spec.size[0] < .060:
            bias = .2 if self.spec.material == 'purple' else .1     # margin BoxStackController.select already added
            for j, name in enumerate(env.joint_names[3:]):
                if name.endswith(FLEXION):
                    self.closed[j] += FULL_GRIP-bias
            self.closed = np.clip(self.closed, env.low[3:], env.high[3:])
        if not self.done and self.sweep and self.sweep['step'] is None and self.cursor >= 2:
            # Path failure: carry the object below the tower top so it strikes the tower once.
            self.clearance = self.support_height-self.sweep['depth_m']
            self.sweep['step'] = env.elapsed_steps
            self.events.append(dict(step=env.elapsed_steps, phase='sweep_intervention', object_index=int(self.index),
                                    clearance_m=float(self.clearance)))
        if self.done or not self.variation:
            return
        ranges = self.variation['ranges']
        grasp = self.rng.uniform(-1, 1, 3)*ranges['grasp_offset_m']
        clearance = float(self.rng.uniform(*ranges['extra_clearance_m']))
        place = self.rng.uniform(-1, 1, 2)*ranges['place_offset_m']
        self.center = self.center+grasp
        self.clearance += clearance
        self.goal = self.goal+place
        self.variation['placements'].append(dict(step=env.elapsed_steps, object=int(self.index),
            grasp_offset_m=grasp.tolist(), extra_clearance_m=clearance, place_offset_m=place.tolist()))

    def action(self, env, t):
        action, label = super().action(env, t)
        if action is not None and self.variation:
            action[:3] = np.clip(action[:3]*self.variation['speed'], -1, 1)
        return action, label


def reset_height(env):
    """Height the wrist is reset to at the start of an episode (as in the env's reset())."""
    return float(env.wrist_for_cube([env.config.cube_x, env.config.cube_y, .17])[2])


def resume_script(env, seed, max_retries=3, max_object_retries=2, commit_radius=None, grasps=None, order_rule=None,
                  full_grip=False, lower_radius=None):
    """ScriptedStackPolicy (nominal plan with recovery) started from the current state of `env`.

    It is started the way its own recover() restarts it: boxes already in the stable structure are kept,
    boxes on the ground are left out, the remaining boxes follow in the nominal order. A box that is held
    in the air goes first and the controller enters at its lift phase with that box, instead of opening
    the hand. The stable structure is read from env.history (the last 31 control steps), so a restored
    state needs its history restored too. With nothing left to do, the first action() returns None.

    commit_radius (m), with grasps = box_grasps(env, seed): with no box held and the wrist below the height it
    is reset to (by more than the clear phase's 3 mm tolerance), the remaining box whose grasp pose is
    horizontally nearest to the wrist goes first when it is within this distance, and the controller enters at
    that box's descend phase. So it continues a descent that is under way instead of rising and going to the
    next box of its plan. At or above the reset height it follows its plan as it does in its own
    demonstrations, where every episode starts with the hand over a box that is usually not the first of the
    plan. None: never.

    lower_radius (m): a held box that is horizontally within this distance of the place it goes to (the top of the
    tower, or the goal centre) and below the carrying height enters the lower phase instead of the lift phase, so
    the controller continues a placement under way instead of first rising to its carrying height. None: never.

    order_rule, full_grip: as ScriptedStackPolicy (the remaining boxes follow that order; grasps should then come
    from box_grasps with the same full_grip).
    """
    script = ScriptedStackPolicy(env, 'nominal', seed, recovery=True, max_retries=max_retries,
                                 max_object_retries=max_object_retries, order_rule=order_rule, full_grip=full_grip)
    truth = env.privileged()
    stable = sorted(env.score()['object_indices'], key=lambda i: truth['object_bounds'][i, 1, 2])
    rest = sorted((i for i in range(len(script.order))
                   if i not in stable and truth['object_ground_contacts'][i] == 0), key=script.rank.get)
    held = [int(i) for i in np.flatnonzero(row_lifted(env.history[-1])) if i in rest]
    first, enter = (held[0], dict(phase='lift', reason='held_at_takeover')) if held else (None, None)
    wrist = env.data.qpos[env.qids[:3]]
    if not held and rest and commit_radius is not None and wrist[2] < reset_height(env)-.003:
        near = {i: float(np.linalg.norm(truth['object_pose'][i, :2]-grasps[i][0][:2]-wrist[:2])) for i in rest}
        box = min(near, key=near.get)
        if near[box] < commit_radius:
            first, enter = box, dict(phase='descend', reason='committed_at_takeover', distance_m=near[box])
    if first is not None:
        rest.remove(first)
        rest.insert(0, first)
    script.order = [int(i) for i in stable+rest]
    script.profiles.order = script.order.copy()
    script.profiles.active_cycle = -1
    script.cursor = len(stable)
    if first is not None:
        script.select(env)
        if not script.done:
            if held and lower_radius is not None:
                position = truth['object_pose'][first, :3]
                distance = float(np.linalg.norm(position[:2]-script.goal))
                if distance < lower_radius and position[2] < script.clearance-.003:
                    enter = dict(phase='lower', reason='lowering_at_takeover', distance_m=distance)
            script.transition(env, **enter)
    return script


def box_grasps(env, seed, full_grip=False):
    """Per box index: (wrist offset of the grasp centre, open finger pose, closed finger pose) of the scripted
    controller (full_grip as in ScriptedStackPolicy). The controller grasps box i with the wrist at
    (box position - offset)."""
    out = {}
    for box in range(len(env.config.objects)):
        script = ScriptedStackPolicy(env, 'nominal', seed, recovery=True, full_grip=full_grip)
        script.order = [box]+[i for i in script.order if i != box]
        script.profiles.order = script.order.copy()
        script.select(env)
        out[box] = (env.rotation@script.center, script.open.copy(), script.closed.copy())
    return out
