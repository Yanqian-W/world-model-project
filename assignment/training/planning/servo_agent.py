"""Alignment-input policy whose horizontal wrist action is corrected from the estimated offsets (plan A).

The policy with the alignment input (finetune_align.py) barely moves the wrist horizontally while it comes down on a
box, whatever the input says. This agent keeps the policy and, at each decision, replaces the horizontal wrist
actions of the block with a step that cancels the offset the estimator reads from the current frame:

  grasp: no box held, a target box (align_valid), the commanded wrist below the start height by more than low_m,
         fingers not yet closing (closure < closure_max) and the offset within grasp_radius: move the wrist by
         -grasp_gain * align offset, at most grasp_step per control step (the scripted descend limit, 10 mm);
  place: a box held (place_valid), its bottom less than place_height above the tower top and its horizontal offset
         from the tower top within place_radius: move by -place_gain * place offset, at most place_step per step
         (the scripted transport limit, 5 mm).

grasp_hold / place_hold (m, None: off): while the offset is larger, the wrist height action is not allowed to go
down (max(action, 0)), so the hand stops descending until it is aligned. grasp_correct / place_correct switch the
two corrections on and off.

finish_close: once the fingers start closing on a box (closure crosses closure_max upwards between two decisions
while the commanded wrist is low and the estimator sees no held box), the agent closes them the way the scripted
controller does: each finger target moves towards a fixed closed pose (the width is not visible) by at most
1/close_steps of the 50 mm open -> closed distance per control step (close_width picks the target: the closed pose of the uniform grasp of a box that wide; 60 mm, the loosest, lifts
boxes of all three widths in scripted grasps, while the 50 and 55 mm poses push 60 mm boxes away,
scripts/test/close_pose_check.py), for close_steps + close_hold control steps in all (counted from the decision that starts it); meanwhile the
wrist targets stay where they are. After that the policy acts again. The scripted controller closes over 15 steps and
lifts 10 steps later.

open_fingers: at each decision that starts a descent on a box (no box held, a target box, the commanded wrist below
the start height by more than low_m and closure < closure_max, i.e. the grasp-mode conditions without the radius and
whether the grasp correction is on; true now and not at the previous decision), the finger targets of that block move
to the hand model's open pose (the uniform grasp's open pose of a 50 mm box) by at
most one full finger action (0.15 rad) per control step, replacing the policy's finger actions of that block. The
policy's finger actions do not return the targets to the open pose after a grasp and release: the targets drift
over the episode, partly because some open or closed targets sit at a joint limit where the change is clipped, and
best.pt stops descending about 20 mm too high with the drifted pose (scripts/test/lateral_grasp_check.py --fingers).

release_hold: once the held box is on the tower top (place_valid, -0.01 < place_z < release_z and the horizontal
offset within place_radius), the horizontal wrist actions are 0 (overriding the place correction) until the commanded
wrist is release_rise above its height at that moment or release_max control steps have passed: the hand lets go
without moving the box sideways. In A0 the box was 0.3 mm from the tower top when it touched and 5.7 mm when the hand
let go.

grasp_wait (m, None: off): in grasp mode, while the estimated offset is larger than grasp_wait, the wrist may not go
down (max(height action, 0)) and the fingers may not close (the component of the finger actions along the
open -> closed direction is removed when it closes), for at most wait_max decisions per descent (counted from the
decision that starts it, as open_fingers): the hand waits above the box until the correction has aligned it. Unlike
grasp_hold, the fingers are held too, and the wait ends after wait_max decisions.

place_settle (m, None: off): once the held box is on the tower top (place_valid, -0.01 < place_z < place_settle and
the horizontal offset within place_radius), for settle_steps control steps the fingers may not open (the opening
component of the finger actions is removed), the wrist may not rise (min(height action, 0)) and the horizontal wrist
actions are 0; then the policy acts again, and it is not started again until the estimator sees no held box. Placed
boxes touch the tower tilted and are let go about 16 steps later lying flat; dropped ones are let go about 8 steps
after the touch, still tilted.

reapproach (control steps, None: off; plan 3.10, the rule version of the re-approach primitive): when the fingers
have not started closing (closure below closure_max) for reapproach control steps, and the estimator sees no held
box and a target box, the agent takes over the wrist: at every decision the horizontal wrist actions move the wrist
by -align offset (the estimate is read afresh each decision; it is accurate while the hand is far from the box), at
most reapproach_step per control step, and the finger actions 0; while the commanded wrist is below reapproach_height
above the start height it first only rises, at reapproach_rise per step, and moves sideways once it is there. Once the estimated offset
is within reapproach_end, with reapproach_descend (m, below the start height; None: off) the wrist then goes down at
reapproach_rise per step, without horizontal or finger actions, until the commanded wrist is reapproach_descend below
the start height (the scripted grasp of a 55 mm box is about 139 mm below it, of an 85 mm box about 111 mm). It hands
back to the policy after that (or, without the descent, once the offset is within reapproach_end), after
reapproach_max control steps, or when the estimator sees a held box or no target; the count of steps without closing
then starts again from 0. With reapproach_count (a count_model.py model, which reads the number of boxes in the tower
from the frame's latent), the height the wrist first rises to is at least the one that keeps the fingers
reapproach_clear above a tower of that many boxes of the tallest height reapproach_box_h: the commanded wrist height
is that of the centre of a held box (the reset puts it at reapproach_reset_z above the table), so the target is
count * box_h + clear - reset_z above the start height. With upright_estimator (an upright_estimator.py estimator.pt), the target is the nearest
upright box instead: the offset is that estimator's, read from the same frame at every decision while the rule checks
or runs, and the re-approach neither starts nor goes on when it sees no upright box left ('no upright'). With
reapproach_fallen (control steps, needs upright_estimator) it starts already after that many steps without closing
when the hand is over a box that is not the nearest upright one: the estimator's nearest box (align offset) and the
upright estimator's target are more than reapproach_diff apart, as when the hand hovers over a fallen box; otherwise
it waits for reapproach steps. upright_first (needs upright_estimator): upright boxes are taken before any other,
without waiting: whenever no box is held and the commanded wrist is more than upright_first_z below the start height
(the hand is going down on something) while the two targets are more than reapproach_diff apart, the re-approach
starts at once and brings the hand over the nearest upright box. upright_first_entry (needs upright_estimator): the
same, but judged only at the decision that starts a descent (the open_fingers condition: no box held, a target, the
commanded wrist just below the start height and the fingers not closing), while the hand is still high and both
estimators read well; works without the stall trigger (reapproach None). skip_fallen: when the upright estimator sees no
upright box left and no box is held, the fingers may not close and the wrist may not go down; below the start height
it rises back to it at reapproach_rise per step without moving sideways (the hand stops instead of grasping or
pressing fallen boxes, which rarely lift and knock the tower over). skip_high_z (m, None: off): skip_fallen goes by the
upright estimator's bit read at the last decision at which the commanded wrist was more than skip_high_z above the
start height; low over a box, the hand hides it and the bit often reads no upright box left when one is. reapproach_lock (control steps, None: off): after a
re-approach hands back over its box, the horizontal wrist actions stay 0 until the fingers start closing, a box is
held, the commanded wrist is back above the start height, or reapproach_lock steps have passed, so that the policy
goes down on that box instead of drifting to another one.

place_shift ([dx, dy] m, None: off; plan 3.10, the rule version of the place primitive): once per held box, when
the estimator sees it within place_shift_z above the tower top (-0.01 < place_z) and within place_radius horizontally,
the wrist moves by (dx, dy) in world axes at most place_shift_step per control step, height and fingers held (actions
0); then the policy acts again. place_wait (control steps, None: off): once per held box, when its estimated bottom is
within place_wait_z of the tower top, every action is 0 for place_wait control steps (the hand holds still), except
that with place_lower (m per control step) the wrist goes down that much each step (fingers still held); then the
policy acts again. Both restart when the estimator sees no held box. shift_override (diagnosis only,
reapproach_dev.py --oracle-shift): the shift to use instead of place_shift, set from the truth before each decision.

close_before_lift (closure, None: off): no box held (estimator), the commanded wrist below the start height by more
than low_m, the fingers closing (closure at least closure_max and below close_before_lift) and still closing (the
closure grew by more than close_grow since the previous decision): the wrist may not go up (min(height action, 0)),
for at most close_wait control steps per grasp; once the fingers stop closing (they rest on the box) or are closed
enough, the policy lifts as it would.

prealign (plan 3.10): at the decision that starts a descent (the open_fingers condition; the hand is still high, where
the estimator reads well), the wrist stops going down (height action 0) and moves sideways by -align offset, read
afresh at every decision, at most prealign_step per control step (the finger actions stay the policy's, the finger
reset included), until the estimated offset is within prealign_end, prealign_max control steps have passed, or the
estimator sees a held box or no target; then the policy goes down, and for at most reapproach_lock control steps
(None: no lock) its horizontal wrist actions are 0 until the fingers start closing, a box is held or the commanded
wrist is back above the start height.

release_settle (control steps, None: off; plan 3.10): once per held box, from the first decision at which the
estimator sees it less than settle_start above the tower top and within place_radius of it, the fingers may not open
and the wrist does not move sideways; the wrist goes down as the policy has it but not more than settle_floor below
where it was at the start; once the estimated height stops falling (the box rests on the tower) or the floor is
reached, every action is 0 for release_settle control steps (the box lies down while held); then the policy lets
go. The whole rule gives up after settle_max control steps of going down.

delay_release (blocks, None: off; plan 3.10): once per held box, while the estimator sees it less than delay_z above
the tower top and within place_radius of it, the first block of the policy whose finger actions open the hand (the
closure falls by more than OPEN_CLOSURE over the block) and the next delay_release-1 blocks are replaced by no action
at all; then the policy lets go as it would. Placed boxes are let go about 16 control steps after they touch the
tower, dropped ones about 8.

lower_release (m, None: off; plan 3.10): a box held over the tower (place_valid, within place_radius of the tower
top) whose estimated bottom is more than lower_release above the tower top when the policy's block would open the hand
(closure falls by more than OPEN_CLOSURE) is still in the air: the fingers may not open and the wrist does not move
sideways, and it goes down lower_step per control step, until the estimate is at most lower_stop or the wrist has gone
down lower_max for this box; then the policy lets go. The policy dropped boxes it let go 1-3 cm above the tower.

tower_zone (m, None: off; plan 3.10): the tower is where the hand last held a box (the commanded wrist at the last
decision at which the estimator saw a held box). With no box held and the commanded wrist within tower_zone of it
horizontally, the hand may not go down there: below zone_height (relative to the start height) the wrist goes
straight up at zone_rise per control step without moving sideways; above it, the height action may not be negative.
Grasps begun within 10 cm of the tower almost never placed a box and often knocked it over. zone_wait (decisions,
None: off; needs upright_estimator): after that many decisions in a row of no going down there, the re-approach
(reapproach_* settings) takes the hand to the nearest upright box, as the policy otherwise keeps hovering at the tower
(its wait after a placement) without setting off for the next box; the zone does not act while it runs.

Height, fingers and everything outside these conditions are the policy's. The commanded wrist height and finger
closure come from the agent's memory of its own actions, counted from zero (command_memory.py); the start height is
exactly the reset height. Closure is the finger change projected on the open -> closed direction of the uniform
grasp of a 50 mm box (0 open, 1 closed), a constant of the hand model. The agent reads only the frames, so it runs
under the official evaluate.py (--kind servo); the estimator's time is part of the agent's.
"""
import numpy as np
import torch

from assignment.training.planning.align_agent import AlignPolicyAgent

NONE, GRASP, PLACE, CLOSE = 0, 1, 2, 3
OPEN_CLOSURE = .02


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


def closure_direction():
    """(open fingers of the hand model, open -> closed direction of the uniform grasp of a 50 mm box)."""
    open_, closed = grasp_poses()[.05]
    return open_, closed-open_


class ServoAlignAgent(AlignPolicyAgent):
    def __init__(self, policy_path, device='cuda', grasp_radius=.05, grasp_gain=1., grasp_step=.01, low_m=.003,
                 closure_max=.3, place_radius=.06, place_height=.08, place_gain=1., place_step=.005,
                 grasp_hold=None, place_hold=None, grasp_correct=True, place_correct=True, finish_close=False,
                 close_steps=15, close_hold=10, close_width=.06, open_fingers=False, release_hold=False,
                 release_z=.015, release_rise=.02, release_max=50, grasp_wait=None, wait_max=12, place_settle=None,
                 settle_steps=15, reapproach=None, reapproach_end=.015, reapproach_step=.01, reapproach_max=150,
                 reapproach_height=0., reapproach_rise=.005, reapproach_descend=None, place_shift=None, place_shift_z=.03,
                 place_shift_step=.005, place_wait=None, place_wait_z=.005, place_lower=0., upright_estimator=None,
                 reapproach_count=None, reapproach_box_h=.085, reapproach_clear=.065, reapproach_reset_z=.17,
                 reapproach_fallen=None, reapproach_diff=.04, upright_first=False, upright_first_z=.03, skip_fallen=False,
                 reapproach_lock=None, skip_high_z=None, close_before_lift=None, close_grow=.01, close_wait=30,
                 upright_first_entry=False, prealign=False, prealign_end=.005, prealign_max=30, prealign_step=.01,
                 release_settle=None, settle_start=.02, settle_floor=.01, settle_max=30, delay_release=None, delay_z=.03,
                 lower_release=None, lower_stop=.01, lower_max=.02, lower_step=.003, tower_zone=None, zone_height=-.02,
                 zone_rise=.01, zone_wait=None, **kwargs):
        from assignment.training.data.command_memory import from_env
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0)
        self.memory = from_env(env)
        env.close()
        poses = grasp_poses()
        open_, closed50 = poses[.05]
        self.closure_dir = closed50-open_
        self.open_pose, self.open_fingers = open_, open_fingers
        self.release = dict(on=release_hold, z=release_z, rise=release_rise, max=release_max)
        self.closed = poses[round(close_width, 3)][1]
        self.finger_step = np.abs(self.closure_dir)/close_steps
        self.grasp_correct, self.place_correct = grasp_correct, place_correct
        self.finish_close, self.close_length = finish_close, close_steps+close_hold
        self.grasp = dict(radius=grasp_radius, gain=grasp_gain, step=grasp_step, hold=grasp_hold)
        self.place = dict(radius=place_radius, gain=place_gain, step=place_step, hold=place_hold)
        self.low_m, self.closure_max, self.place_height = low_m, closure_max, place_height
        self.wait = dict(m=grasp_wait, max=wait_max)
        self.cbl = dict(level=close_before_lift, grow=close_grow, wait=close_wait)
        self.pre_rule = dict(on=prealign, end=prealign_end, max=prealign_max, step=prealign_step)
        self.rs = dict(wait=release_settle, start=settle_start, floor=settle_floor, max=settle_max)
        self.dr = dict(blocks=delay_release, z=delay_z)
        self.lr = dict(start=lower_release, stop=lower_stop, max=lower_max, step=lower_step)
        self.tz = dict(radius=tower_zone, height=zone_height, rise=zone_rise, wait=zone_wait)
        if zone_wait is not None and upright_estimator is None:
            raise ValueError('zone_wait needs upright_estimator')
        self.settle_rule = dict(z=place_settle, steps=settle_steps)
        self.pl = dict(shift=None if place_shift is None else np.asarray(place_shift, np.float64), shift_z=place_shift_z,
                       shift_step=place_shift_step, wait=place_wait, wait_z=place_wait_z, lower=place_lower)
        self.re = dict(window=reapproach, end=reapproach_end, step=reapproach_step, max=reapproach_max,
                       height=reapproach_height, rise=reapproach_rise, descend=reapproach_descend, box_h=reapproach_box_h,
                       clear=reapproach_clear, reset_z=reapproach_reset_z, fallen=reapproach_fallen, diff=reapproach_diff)
        self.first_rule = dict(on=upright_first, z=upright_first_z, skip=skip_fallen, lock=reapproach_lock, high=skip_high_z,
                               entry=upright_first_entry)
        if (reapproach_fallen is not None or upright_first or skip_fallen or upright_first_entry) and upright_estimator is None:
            raise ValueError('reapproach_fallen, upright_first and skip_fallen need upright_estimator')
        super().__init__(policy_path, device, **kwargs)
        self.upright, self.counter = None, None
        if reapproach_count is not None:
            from assignment.training.training import count_model
            self.counter = count_model.load(reapproach_count, device)
        if upright_estimator is not None:
            from assignment.training.training.upright_estimator import load
            self.upright = load(upright_estimator, device)

    def reset(self, seed=None):
        super().reset(seed)
        self.memory.reset()
        self.executed, self.modes, self.variables = None, [], []
        self.prev_closure, self.closing, self.closed_steps = 0., False, 0
        self.was_descending, self.opened, self.entering_now = False, [], False
        self.hold_z, self.hold_steps, self.held = None, 0, []
        self.waited, self.waits, self.settle, self.settles = 0, [], None, []
        self.open_steps, self.approach, self.approaches, self.approach_ends = 0, None, [], []
        self.descending, self.approach_height, self.approach_counts = False, 0., []
        self.redirects, self.skips, self.lock_left, self.locks = [], [], None, []
        self.up_now, self.ups, self.commands, self.up_high = None, [], [], None
        self.cbl_prev, self.cbl_used, self.cbl_holds = 0., 0, []
        self.pre, self.pre_lock, self.prealigns, self.prealign_ends = None, None, [], []
        self.rs_state, self.rs_z0, self.rs_est, self.rs_steps, self.rs_log = None, 0., 0., 0, []
        self.dr_left, self.dr_done, self.dr_log = 0, False, []
        self.lr_active, self.lr_down, self.lr_log = False, 0., []
        self.tz_xy, self.tz_log, self.tz_blocked = None, [], 0
        self.shift_left, self.shifted, self.wait_left, self.waited_box = None, False, None, False
        self.shift_override, self.shift_steps, self.wait_steps = None, [], []
        self.re_offset = None   # diagnosis only (reapproach_dev.py --oracle): the re-approach's offset from the truth

    def end(self):
        return dict(super().end(), servo_mode=np.asarray(self.modes, np.int8),
                    servo_variables=np.asarray(self.variables, np.float32).reshape(-1, 7),
                    servo_opened=np.asarray(self.opened, np.int32), servo_held=np.asarray(self.held, np.int32),
                    servo_waits=np.asarray(self.waits, np.int32), servo_settles=np.asarray(self.settles, np.int32),
                    servo_approaches=np.asarray(self.approaches, np.int32),
                    servo_approach_ends=np.asarray(self.approach_ends, dtype=str),
                    servo_approach_counts=np.asarray(self.approach_counts, np.int8),
                    servo_redirects=np.asarray(self.redirects, np.int32), servo_skips=np.asarray(self.skips, np.int32),
                    servo_locks=np.asarray(self.locks, np.int32),
                    servo_upright=np.asarray(self.ups, np.float32).reshape(-1, 3),
                    servo_command=np.asarray(self.commands, np.float32).reshape(-1, 4),
                    servo_close_holds=np.asarray(self.cbl_holds, np.int32),
                    servo_prealigns=np.asarray(self.prealigns, np.int32),
                    servo_release_settle=np.asarray(self.rs_log, np.int32).reshape(-1, 2),
                    servo_delay_release=np.asarray(self.dr_log, np.int32),
                    servo_lower_release=np.asarray(self.lr_log, np.int32),
                    servo_tower_zone=np.asarray(self.tz_log, np.int32).reshape(-1, 2),
                    servo_prealign_ends=np.asarray(self.prealign_ends, dtype=str),
                    servo_shift_steps=np.asarray(self.shift_steps, np.int32), servo_wait_steps=np.asarray(self.wait_steps, np.int32))

    def _servo_variables(self, estimate):
        """The 7 state_variables the correction uses: here the estimator's; diagnostic subclasses use the truth."""
        return estimate

    def _extra(self, z):
        from assignment.training.training.estimator import Estimator
        from assignment.training.training.finetune_align import ALIGN, align_features
        x = torch.from_numpy(np.ascontiguousarray(self.frame)).to(self.device)[None]
        with self._autocast():
            v = Estimator.variables(self.estimator(x, None))
        self.estimates.append(v[0, ALIGN].cpu().numpy())
        self.decision = self._servo_variables(v[0].cpu().numpy())
        return align_features(v[:, ALIGN])[0]

    def _closure(self):
        change = self.memory.change
        return float(change[3:]@self.closure_dir/(self.closure_dir@self.closure_dir))

    def _descending(self, v):
        return bool(v[2] > 0 and v[6] == 0 and self.memory.change[2] < -self.low_m and self._closure() < self.closure_max)

    def _mode(self, v):
        change, closure = self.memory.change, self._closure()
        if (self.grasp_correct and v[2] > 0 and v[6] == 0 and change[2] < -self.low_m and closure < self.closure_max
                and np.linalg.norm(v[0:2]) < self.grasp['radius']):
            return GRASP, v[0:2], self.grasp
        if self.place_correct and v[6] > 0 and -.01 < v[5] < self.place_height and np.linalg.norm(v[3:5]) < self.place['radius']:
            return PLACE, v[3:5], self.place
        return NONE, None, None

    def step(self, frame):
        if self.executed is not None:
            for a in self.executed:
                self.memory.step(a)
            self.open_steps = 0 if self._closure() >= self.closure_max else self.open_steps+len(self.executed)
        fresh = not self.queue
        block = super().step(frame).copy()
        if fresh:
            v, closure = self.decision, self._closure()
            if (self.finish_close and not self.closing and self.prev_closure < self.closure_max <= closure
                    and self.memory.change[2] < -self.low_m and v[6] == 0):
                self.closing, self.closed_steps = True, 0
            self.prev_closure = closure
            mode, offset, rule = (CLOSE, None, None) if self.closing else self._mode(v)
            # Every decision: the upright estimator's reading (when loaded) and the commanded wrist change and finger
            # closure, kept in end() so that changed trigger conditions can be checked offline on recorded episodes.
            self.up_now = self._upright() if self.upright is not None else None
            if self.up_now is not None:
                self.ups.append(self.up_now)
                if self.first_rule['high'] is not None and self.memory.change[2] > self.first_rule['high']:
                    self.up_high = float(self.up_now[2])
            self.commands.append([*self.memory.change[:3], self._closure()])
            descending = self._descending(v)
            entering, self.was_descending = descending and not self.was_descending, descending
            self.modes.append(mode)
            self.variables.append(v)
            self.entering_now = entering
            if entering:
                self.waited = 0
            if self.open_fingers and entering and mode != CLOSE:
                self.opened.append(len(self.modes)-1)
                self._open(block)
            if mode == CLOSE:
                self._close(block)
            elif mode != NONE:
                scale = self.memory.scale[:2]
                remaining = -rule['gain']*np.asarray(offset, np.float64)
                for k in range(len(block)):
                    d = np.clip(remaining, -rule['step'], rule['step'])
                    block[k, :2] = d/scale
                    remaining = remaining-d
                if rule['hold'] is not None and np.linalg.norm(offset) > rule['hold']:
                    block[:, 2] = np.maximum(block[:, 2], 0.)
                if (mode == GRASP and self.wait['m'] is not None and np.linalg.norm(offset) > self.wait['m']
                        and self.waited < self.wait['max']):
                    self.waited += 1
                    self.waits.append(len(self.modes)-1)
                    block[:, 2] = np.maximum(block[:, 2], 0.)
                    self._limit_closure(block, closing=False)
            if self.cbl['level'] is not None:
                self._close_before_lift(v, block, closure)
            if self.pre_rule['on']:
                self._prealign(v, block, entering, closure)
            if self.rs['wait'] is not None:
                self._release_settle(v, block)
            if self.dr['blocks'] is not None:
                self._delay_release(v, block)
            if self.lr['start'] is not None:
                self._lower_release(v, block)
            if self.tz['radius'] is not None:
                self._tower_zone(v, block)
            if self.settle_rule['z'] is not None:
                self._settle(v, block)
            if self.re['window'] is not None or self.first_rule['entry'] or self.tz['wait'] is not None:
                self._reapproach(v, block)
            if self.pl['shift'] is not None or self.pl['wait'] is not None:
                self._place_rules(v, block)
            if self.release['on']:
                self._release_hold(v, block)
        if self.stuck_memory is not None:
            self.pending = block
        self.executed = block
        return block

    def _tower_zone(self, v, block):
        """tower_zone (module docstring); tz_log rows: (decision, 1 rising / 2 no going down / 3 re-approach started)."""
        change = self.memory.change
        if v[6] > 0:
            self.tz_xy, self.tz_blocked = change[:2].copy(), 0
            return
        if self.approach is not None:
            return
        if self.tz_xy is None or np.linalg.norm(change[:2]-self.tz_xy) >= self.tz['radius']:
            self.tz_blocked = 0
            return
        if (self.tz['wait'] is not None and self.tz_blocked >= self.tz['wait'] and self.up_now is not None
                and self.up_now[2] > 0 and v[2] > 0):
            self.tz_log.append((len(self.modes)-1, 3))
            self.tz_blocked = 0
            self.approach, self.approach_height, self.descending = 0, self.re['height'], False
            if self.counter is not None:
                model, mean, std = self.counter
                z = self.history[-1]*self.z_std+self.z_mean
                x = (z-torch.from_numpy(mean).to(z.device))/torch.from_numpy(std).to(z.device)
                count = int(model(x[None].float()).argmax(-1))
                self.approach_counts.append(count)
                self.approach_height = max(self.approach_height, count*self.re['box_h']+self.re['clear']-self.re['reset_z'])
            return
        z = float(change[2])
        if z < self.tz['height']:
            self.tz_log.append((len(self.modes)-1, 1))
            block[:, :2] = 0.
            for k in range(len(block)):
                dz = float(min(self.tz['rise'], max(self.tz['height']-z, 0.)))
                block[k, 2] = dz/self.memory.scale[2]
                z += dz
        else:
            self.tz_log.append((len(self.modes)-1, 2))
            self.tz_blocked += 1
            block[:, 2] = np.maximum(block[:, 2], 0.)

    def _lower_release(self, v, block):
        """lower_release (module docstring); lr_log: the decisions whose block it changed."""
        if v[6] == 0:
            self.lr_active, self.lr_down = False, 0.
            return
        over = np.linalg.norm(v[3:5]) < self.place['radius'] and v[5] > -.01
        opening = float((block[:, 3:]*self.memory.scale[3:]).sum(0)@self.closure_dir/(self.closure_dir@self.closure_dir)) < -OPEN_CLOSURE
        if not self.lr_active:
            if not (over and opening and v[5] > self.lr['start'] and self.lr_down < self.lr['max']):
                return
            self.lr_active = True
        if v[5] <= self.lr['stop'] or self.lr_down >= self.lr['max'] or not over:
            self.lr_active = False
            return
        self.lr_log.append(len(self.modes)-1)
        block[:, :2] = 0.
        self._limit_closure(block, closing=True)
        for k in range(len(block)):
            dz = min(self.lr['step'], self.lr['max']-self.lr_down)
            block[k, 2] = -dz/self.memory.scale[2]
            self.lr_down += dz

    def _delay_release(self, v, block):
        """delay_release (module docstring); dr_log: the decisions whose block was replaced."""
        if v[6] == 0:
            self.dr_left, self.dr_done = 0, False
            return
        if self.dr_left == 0 and not self.dr_done and -.01 < v[5] < self.dr['z'] and np.linalg.norm(v[3:5]) < self.place['radius']:
            change = (block[:, 3:]*self.memory.scale[3:]).sum(0)
            if float(change@self.closure_dir/(self.closure_dir@self.closure_dir)) < -OPEN_CLOSURE:
                self.dr_left, self.dr_done = self.dr['blocks'], True
        if self.dr_left > 0:
            self.dr_log.append(len(self.modes)-1)
            block[:] = 0.
            self.dr_left -= 1

    def _release_settle(self, v, block):
        """release_settle (module docstring); rs_log rows: (decision, 1 going down / 2 waiting)."""
        if v[6] == 0:
            self.rs_state = None
            return
        if self.rs_state is None:
            if -.01 < v[5] < self.rs['start'] and np.linalg.norm(v[3:5]) < self.place['radius']:
                self.rs_state, self.rs_z0, self.rs_est, self.rs_steps = 'down', float(self.memory.change[2]), float(v[5]), 0
            else:
                return
        if self.rs_state == 'done':
            return
        if self.rs_state == 'down':
            z = float(self.memory.change[2])
            resting = self.rs_steps > 0 and v[5] >= self.rs_est-.001
            if resting or z <= self.rs_z0-self.rs['floor']+1e-6 or self.rs_steps >= self.rs['max']:
                self.rs_state, self.rs_steps = 'wait', 0
            else:
                self.rs_est = float(v[5])
                self.rs_log.append((len(self.modes)-1, 1))
                block[:, :2] = 0.
                self._limit_closure(block, closing=True)
                for k in range(len(block)):
                    dz = float(np.clip(block[k, 2]*self.memory.scale[2], self.rs_z0-self.rs['floor']-z, 0.))
                    block[k, 2] = dz/self.memory.scale[2]
                    z += dz
                self.rs_steps += len(block)
                return
        if self.rs_steps >= self.rs['wait']:
            self.rs_state = 'done'
            return
        self.rs_log.append((len(self.modes)-1, 2))
        block[:] = 0.
        self.rs_steps += len(block)

    def _prealign(self, v, block, entering, closure):
        """prealign (module docstring)."""
        if self.pre_lock is not None:
            if closure >= self.closure_max or v[6] > 0 or self.memory.change[2] > 0 or self.pre_lock <= 0:
                self.pre_lock = None
            else:
                block[:, :2] = 0.
                self.pre_lock -= len(block)
        if self.pre is None and entering and v[2] > 0 and v[6] == 0:
            self.pre = 0
        if self.pre is None:
            return
        offset = np.asarray(v[0:2], np.float64)
        end = ('held' if v[6] > 0 else 'no target' if v[2] == 0 else 'aligned' if np.linalg.norm(offset) < self.pre_rule['end']
               else 'timeout' if self.pre >= self.pre_rule['max'] else None)
        if end is not None:
            self.prealign_ends.append(end)
            self.pre = None
            if self.first_rule['lock'] is not None and end in ('aligned', 'timeout'):
                self.pre_lock = self.first_rule['lock']
            return
        self.prealigns.append(len(self.modes)-1)
        remaining = -offset
        for k in range(len(block)):
            d = np.clip(remaining, -self.pre_rule['step'], self.pre_rule['step'])
            block[k, :2] = d/self.memory.scale[:2]
            remaining = remaining-d
            block[k, 2] = 0.
        self.pre += len(block)

    def _close_before_lift(self, v, block, closure):
        """close_before_lift (module docstring); closure is the closure at this decision."""
        grow, self.cbl_prev = closure-self.cbl_prev, closure
        if closure < self.closure_max:
            self.cbl_used = 0
        if (v[6] == 0 and self.memory.change[2] < -self.low_m and self.closure_max <= closure < self.cbl['level']
                and grow > self.cbl['grow'] and self.cbl_used < self.cbl['wait']):
            self.cbl_holds.append(len(self.modes)-1)
            block[:, 2] = np.minimum(block[:, 2], 0.)
            self.cbl_used += len(block)

    def _limit_closure(self, block, closing):
        """Remove from every finger action of block its component along the open -> closed direction when it closes
        (closing False: the fingers may not close) or when it opens (closing True: they may not open)."""
        scale = self.memory.scale[3:]
        direction = self.closure_dir/scale
        for k in range(len(block)):
            c = float(block[k, 3:]*scale@self.closure_dir/(self.closure_dir@self.closure_dir))
            if (c > 0) != closing and c != 0:
                block[k, 3:] = np.clip(block[k, 3:]-c*direction, -1, 1)

    def _place_rules(self, v, block):
        """place_shift and place_wait (module docstring)."""
        if v[6] == 0:
            self.shift_left, self.shifted, self.wait_left, self.waited_box = None, False, None, False
            return
        over = -.01 < v[5] and np.linalg.norm(v[3:5]) < self.place['radius']
        if self.pl['shift'] is not None and not self.shifted and self.shift_left is None and over and v[5] < self.pl['shift_z']:
            self.shift_left = (self.pl['shift'] if self.shift_override is None else self.shift_override).copy()
        if self.shift_left is not None:
            self.shift_steps.append(len(self.modes)-1)
            scale = self.memory.scale
            for k in range(len(block)):
                d = np.clip(self.shift_left, -self.pl['shift_step'], self.pl['shift_step'])
                block[k, :2] = d/scale[:2]
                block[k, 2:] = 0.
                self.shift_left = self.shift_left-d
            if np.abs(self.shift_left).max() < 1e-9:
                self.shift_left, self.shifted = None, True
            return
        if self.pl['wait'] is not None and not self.waited_box and self.wait_left is None and over and v[5] < self.pl['wait_z']:
            self.wait_left = self.pl['wait']
        if self.wait_left is not None:
            self.wait_steps.append(len(self.modes)-1)
            block[:] = 0.
            block[:, 2] = -self.pl['lower']/self.memory.scale[2]
            self.wait_left -= len(block)
            if self.wait_left <= 0:
                self.wait_left, self.waited_box = None, True

    @torch.no_grad()
    def _upright(self):
        """The upright estimator's (x, y, bit) for the current frame."""
        from assignment.training.training.upright_estimator import UprightEstimator
        x = torch.from_numpy(np.ascontiguousarray(self.frame)).to(self.device)[None]
        with self._autocast():
            return UprightEstimator.variables(self.upright(x))[0].cpu().numpy()

    def _reapproach(self, v, block):
        """Start, continue or end the re-approach (reapproach, module docstring)."""
        if self.lock_left is not None:
            if (self._closure() >= self.closure_max or v[6] > 0 or self.memory.change[2] > 0 or self.lock_left <= 0):
                self.lock_left = None
            else:
                self.locks.append(len(self.modes)-1)
                block[:, :2] = 0.
                self.lock_left -= len(block)
                return
        window = np.inf if self.re['window'] is None else self.re['window']
        first = window if self.re['fallen'] is None else min(window, self.re['fallen'])
        low = v[6] == 0 and self.memory.change[2] < -self.first_rule['z']
        watch = self.first_rule['on'] or self.first_rule['skip']
        entry = self.first_rule['entry'] and self.entering_now and v[2] > 0 and v[6] == 0
        if (self.approach is None and not (self.open_steps >= first and v[2] > 0 and v[6] == 0) and not (watch and low)
                and not entry):
            return
        up = self.up_now
        if self.approach is None:
            none_left = (up is not None and up[2] == 0) if self.first_rule['high'] is None else self.up_high == 0
            if none_left and self.first_rule['skip'] and v[6] == 0:
                self.skips.append(len(self.modes)-1)
                z = float(self.memory.change[2])
                if z < 0:
                    block[:, :2] = 0.
                    for k in range(len(block)):
                        dz = float(min(-z, self.re['rise']))
                        block[k, 2] = dz/self.memory.scale[2]
                        z += dz
                else:
                    block[:, 2] = np.maximum(block[:, 2], 0.)
                self._limit_closure(block, closing=False)
                return
            if up is not None and up[2] == 0:
                return
            mismatch = up is not None and np.linalg.norm(up[0:2]-v[0:2]) > self.re['diff']
            redirect = (self.first_rule['on'] and low and mismatch) or (entry and mismatch)
            if not redirect and not (self.open_steps >= first and v[2] > 0 and v[6] == 0):
                return
            if not redirect and self.open_steps < window and not mismatch:
                return
            if redirect:
                self.redirects.append(len(self.modes)-1)
            self.approach, self.approach_height = 0, self.re['height']
            if self.counter is not None:
                model, mean, std = self.counter
                z = self.history[-1]*self.z_std+self.z_mean
                x = (z-torch.from_numpy(mean).to(z.device))/torch.from_numpy(std).to(z.device)
                count = int(model(x[None].float()).argmax(-1))
                self.approach_counts.append(count)
                self.approach_height = max(self.approach_height,
                                           count*self.re['box_h']+self.re['clear']-self.re['reset_z'])
        source = self.re_offset if self.re_offset is not None else v[0:2] if up is None else up[0:2]
        offset = np.asarray(source, np.float64)
        z = float(self.memory.change[2])
        if not self.descending and np.linalg.norm(offset) < self.re['end'] and self.re['descend'] is not None:
            self.descending = True
        end = ('held' if v[6] > 0 else 'no target' if v[2] == 0 else 'no upright' if up is not None and up[2] == 0
               else 'reached' if (z <= -self.re['descend'] if self.descending
                                  else np.linalg.norm(offset) < self.re['end'])
               else 'timeout' if self.approach >= self.re['max'] else None)
        if end is not None:
            self.approach_ends.append(end)
            self.approach, self.open_steps, self.descending = None, 0, False
            if end == 'reached' and self.first_rule['lock'] is not None:
                self.lock_left = self.first_rule['lock']
            return
        self.approaches.append(len(self.modes)-1)
        scale = self.memory.scale
        remaining = np.zeros(2) if self.descending else -offset
        for k in range(len(block)):
            # Below reapproach_height the wrist only rises: moving sideways low could knock the tower over.
            rising = not self.descending and z < self.approach_height-1e-9
            d = np.zeros(2) if rising else np.clip(remaining, -self.re['step'], self.re['step'])
            block[k, :2] = d/scale[:2]
            remaining = remaining-d
            goal = -self.re['descend'] if self.descending else max(self.approach_height, z)
            dz = float(np.clip(goal-z, -self.re['rise'], self.re['rise']))
            block[k, 2] = dz/scale[2]
            z += dz
            block[k, 3:] = 0.
        self.approach += len(block)

    def _settle(self, v, block):
        """Start, keep or end the hold after the held box reaches the tower top (place_settle, module docstring)."""
        if v[6] == 0:
            self.settle = None
            return
        if (self.settle is None and -.01 < v[5] < self.settle_rule['z']
                and np.linalg.norm(v[3:5]) < self.place['radius']):
            self.settle = 0
        if self.settle is None or self.settle >= self.settle_rule['steps']:
            return
        self.settles.append(len(self.modes)-1)
        block[:, :2] = 0.
        block[:, 2] = np.minimum(block[:, 2], 0.)
        self._limit_closure(block, closing=True)
        self.settle += len(block)

    def _release_hold(self, v, block):
        """Start, keep or end the release hold (see the module docstring); while it holds, no horizontal wrist action."""
        z = self.memory.targets[2]
        if (self.hold_z is None and v[6] > 0 and -.01 < v[5] < self.release['z']
                and np.linalg.norm(v[3:5]) < self.place['radius']):
            self.hold_z, self.hold_steps = z, 0
        if self.hold_z is None:
            return
        if z >= self.hold_z+self.release['rise'] or self.hold_steps >= self.release['max']:
            self.hold_z = None
            return
        self.held.append(len(self.modes)-1)
        block[:, :2] = 0.
        self.hold_steps += len(block)

    def _open(self, block):
        """Replace the finger actions of block with a move to the open pose, one full action per step at most."""
        fingers = self.memory.targets[3:].copy()
        scale = self.memory.scale[3:]
        for k in range(len(block)):
            block[k, 3:] = np.clip((self.open_pose-fingers)/scale, -1, 1)
            fingers = np.clip(fingers+block[k, 3:]*scale, self.memory.low[3:], self.memory.high[3:])

    def _close(self, block):
        """Fill block with the scripted closing: fingers towards the 50 mm closed pose, wrist targets kept."""
        fingers = self.memory.targets[3:].copy()
        scale = self.memory.scale[3:]
        for k in range(len(block)):
            block[k, :3] = 0.
            step = np.clip(self.closed-fingers, -self.finger_step, self.finger_step)
            block[k, 3:] = step/scale
            fingers = np.clip(fingers+step, self.memory.low[3:], self.memory.high[3:])
        self.closed_steps += len(block)
        if self.closed_steps >= self.close_length:
            self.closing = False
