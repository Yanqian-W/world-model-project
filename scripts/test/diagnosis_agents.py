"""Variants of the baseline planner used by diagnose_failures.py --variant.

  switch  baseline selection until a given control step, then always the policy's first candidate
          (one policy sample, chosen without looking at the subgoal)
  sim     candidates are scored on their true outcome in the simulator instead of the
          world-model rollout; the subgoal rule and the distance are unchanged
  reloc   RelocalizingPlanningAgent (assignment/training/planning/relocalize.py): windowed and
          timeout subgoal relocalization and whole-rollout scoring; switches go into --config
  takeover          one-sample student policy (no planning) until a takeover point, then the
                    privileged teacher controls to the end of the episode
  takeover_planner  the same with the baseline planner (GoalPlanningAgent) as the student
  takeover_script   as takeover, but the scripted reference controller (the one that produced the
                    subgoal images) takes over instead of the teacher
  proprio           one-sample policy without planning whose observation also includes the 75-D
                    proprioception (assignment/training/planning/proprio_agent.py); for policies
                    fine-tuned with finetune_policy.py --proprio
  command           one-sample policy without planning that also reads the agent's memory of its own commands
                    (assignment/training/planning/command_agent.py); for policies fine-tuned with
                    finetune_dagger.py --command. Reads only the frames, as the evaluated agent must
  align_oracle      as proprio, but while the hand comes down on a box the horizontal part of the wrist
                    action is replaced by the scripted controller's step to its grasp pose of that box:
                    the upper bound for grasp alignment
  subgoal           one-sample policy conditioned on subgoals generated from the first frame
                    (assignment/training/planning/subgoal_agent.py; finetune_goal.py)
  align             one-sample policy conditioned on the alignment offset estimated from the frame
                    (assignment/training/planning/align_agent.py; finetune_align.py); also records the true offset
  align_truth       the same policy given the true offset read from the simulator (upper bound for the estimate);
                    also records the estimate

switch and sim sample the same 16 candidates per step as the baseline and log every replanning step.
"""
import multiprocessing as mp

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.signals import row_lifted, tower
from assignment.training.data.student_starts import pregrasp_box, pregrasp_constants
from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
from assignment.training.planning.align_agent import AlignPolicyAgent
from assignment.training.planning.command_agent import CommandPolicyAgent
from assignment.training.planning.proprio_agent import ProprioPolicyAgent
from assignment.training.planning.servo_agent import ServoAlignAgent
from assignment.training.planning.wm_select_agent import WMSelectAgent
from assignment.training.planning.relocalize import RelocalizingPlanningAgent
from assignment.training.planning.subgoal_agent import SubgoalPolicyAgent

import sim_branch


class DiagnosticAgent(GoalPlanningAgent):
    """GoalPlanningAgent with the choice of the executed candidate delegated to choose().

    step() repeats GoalPlanningAgent.step up to the choice of `best`; with the default choose()
    both agents act identically.
    """

    def begin(self, env, scene_seed):
        """Called by the episode loop after the environment is created."""
        self.env, self.scene_seed = env, scene_seed
        self.records, self.calls = [], 0

    def end(self):
        """Per-replan log as arrays (saved next to the episode's latents)."""
        return {f'sel_{k}': np.stack([r[k] for r in self.records]) for k in self.records[0]}

    def choose(self, raw, goal, wm_distance, record):
        return int(wm_distance.argmin())

    @torch.no_grad()
    def step(self, frame):
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator, noise=self.noise)
            past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
            acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
            with self._autocast():
                pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                            self.encoder.action_encoder(acts), self.generate)
            self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
            raw = np.clip(blocks.cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            record = dict(step=np.int32(self.calls*STRIDE), index=np.int16(self.index),
                          wm_distance=self.last_distance.cpu().numpy().astype(np.float32))
            best = self.choose(raw, goal, self.last_distance, record)
            record['chosen'] = np.int8(best)
            self.records.append(record)
            self.queue = list(raw[best, :self.execute].reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.calls += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class SwitchAgent(DiagnosticAgent):
    """switch_steps maps a scene seed to the control step from which candidate 0 is always executed.
    Scenes that are not listed never switch and act like the baseline."""

    def __init__(self, *args, switch_steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.switch_steps = {int(k): int(v) for k, v in switch_steps.items()}

    def choose(self, raw, goal, wm_distance, record):
        if self.calls*STRIDE >= self.switch_steps.get(self.scene_seed, float('inf')):
            return 0
        return int(wm_distance.argmin())


class SimSelectionAgent(DiagnosticAgent):
    """Every candidate is executed for `generate` blocks in a copy of the simulator, the frame it ends
    on is encoded, and that latent replaces the world model's predicted final latent."""

    def __init__(self, *args, sim_workers=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.sim_workers, self.pool = sim_workers, None

    def begin(self, env, scene_seed):
        super().begin(env, scene_seed)
        self.pool = mp.get_context('spawn').Pool(self.sim_workers, sim_branch.init, (scene_seed, env.task.horizon))

    def end(self):
        self.pool.terminate()
        self.pool = None
        return super().end()

    def choose(self, raw, goal, wm_distance, record):
        snap = sim_branch.snapshot(self.env.env)
        out = self.pool.map(sim_branch.branch, [(snap, chunk.reshape(-1, RAW_ACTION_DIM)) for chunk in raw], 1)
        true = (self._encode(np.stack([o['frame'] for o in out]))-goal).square().sum(-1)
        record.update(sim_distance=true.cpu().numpy().astype(np.float32),
                      count_start=np.int8(out[0]['count_start']),
                      **{k: np.stack([o[k] for o in out]) for k in ('count', 'lifted', 'touched', 'ground')})
        return int(true.argmin())


class _Takeover:
    """Mixin: the student agent it is combined with acts until a takeover point, then the teacher
    (BCPolicy on privileged state) controls to the end of the episode.

    stall          take over when the placed count, checked at every block boundary, has not risen above
                   its previous maximum for this many control steps
    takeover_step  take over at this control step instead (0 = the teacher from the start)
    rehome         before the teacher starts, drive the joint targets back to their initial values with
                   bounded increments: 'fingers' (the 22 finger joints, wrist stays) or 'full' (fingers
                   while the wrist rises, then wrist xy, then wrist height). Skipped when a box is held.

    Diagnostic only: the trigger and the teacher read the simulator state. The run is identical to the
    student-only run (the student agent with the same config) up to the takeover.
    """

    def __init__(self, *args, teacher='checkpoints/bc/step-050000.pt', stall=400, takeover_step=None, rehome=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_path, self.stall, self.takeover_step, self.rehome = teacher, stall, takeover_step, rehome

    def begin(self, env, scene_seed):
        self.env, self.scene_seed, self.calls = env, scene_seed, 0
        self.make_expert(env.env)
        self.peak, self.progress, self.taken = 0, 0, None
        self.home, self.phase, self.rehoming, self.rehome_steps, self.held, self.targets_log = env.env.targets.copy(), 0, False, 0, False, []

    def make_expert(self, sim):
        from assignment.training.data.teacher import BCPolicy
        self.teacher = BCPolicy(sim, dict(checkpoint=self.teacher_path, execute=STRIDE))

    def expert_block(self, sim):
        """The expert's actions for the next STRIDE control steps."""
        return np.stack([self.teacher.action(sim, sim.elapsed_steps)[0] for _ in range(STRIDE)]).astype(np.float32)

    def end(self):
        step, placed = self.taken if self.taken is not None else (-1, -1)
        return dict(takeover_step=np.int32(step), takeover_placed=np.int8(placed), rehome_steps=np.int32(self.rehome_steps),
                    held_at_takeover=np.bool_(self.held), targets=np.asarray(self.targets_log, np.float32))

    def _rehome_block(self, sim):
        """STRIDE bounded increments toward the initial joint targets; clears self.rehoming when they are reached."""
        block, t = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32), sim.targets.copy()
        top = min(sim.high[2], self.home[2]+.12)
        for i in range(STRIDE):
            goal = t.copy()
            goal[3:] = self.home[3:]
            if self.rehome == 'full':
                goal[:3] = ((t[0], t[1], top), (self.home[0], self.home[1], top), self.home[:3])[self.phase]
            block[i] = np.clip((goal-t)/sim.action_scale, -1, 1)
            t = np.clip(t+block[i]*sim.action_scale, sim.low, sim.high)
            self.rehome_steps += 1
            if np.abs(goal-t).max() < 1e-5:
                if self.rehome == 'full' and self.phase < 2:
                    self.phase += 1
                else:
                    self.rehoming = False
                    break
        return block

    @torch.no_grad()
    def step(self, frame):
        step, sim = self.calls*STRIDE, self.env.env
        self.calls += 1
        placed = int(tower(sim.history[-1], self.env.goal, self.env.half)[0].sum())-self.env.start_count
        if placed > self.peak:
            self.peak, self.progress = placed, step
        self.targets_log.append(sim.targets.copy())
        if self.taken is None and (step >= self.takeover_step if self.takeover_step is not None
                                   else step-self.progress >= self.stall):
            self.taken = (step, placed)
            self.held = bool(row_lifted(sim.history[-1]).any())
            self.rehoming = self.rehome is not None and not self.held
        if self.taken is None:
            return super().step(frame)
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]   # latent log only
        if self.rehoming:
            return self._rehome_block(sim)
        return self.expert_block(sim)


class TeacherTakeoverAgent(_Takeover, LatentPolicyAgent):
    """Student: one-sample policy without planning."""


class PlannerTakeoverAgent(_Takeover, GoalPlanningAgent):
    """Student: baseline planner."""


class _LiveBlock:
    """A block whose k-th action is computed when the episode loop reads it, i.e. from the simulator
    state of that control step. The loop reads each of the STRIDE entries exactly once, in order."""

    def __init__(self, action):
        self.action = action

    def __getitem__(self, k):
        return self.action()


class _ScriptTakeover(_Takeover):
    """Mixin: as _Takeover, but the scripted reference controller takes over instead of the teacher.

    The controller is ScriptedStackPolicy (nominal plan with recovery), the one that produced the
    subgoal images. It is a feedback controller with internal phases that acts on the simulator state
    of every control step, so its blocks are _LiveBlock. It is started at the takeover the way its own
    recover() restarts it: boxes already in the stable structure are kept, boxes on the ground are left
    out, the remaining boxes follow in the nominal order. A box that the student holds in the air at the
    takeover goes first and the controller enters at its lift phase with that box, instead of opening
    the hand. With takeover_step=0 this is the reference run of goals.py.

    max_retries, max_object_retries: the controller's own limits (it stops when they are used up; the
    hand then stays where it is).
    """

    def __init__(self, *args, max_retries=3, max_object_retries=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.retry_limits = dict(max_retries=max_retries, max_object_retries=max_object_retries)

    def make_expert(self, sim):
        self.script, self.script_stop = None, -1

    def _script_action(self):
        from assignment.training.data.scripted import resume_script
        sim = self.env.env
        if self.script is None:
            self.script = resume_script(sim, self.scene_seed, **self.retry_limits)
        action = None if self.script_stop >= 0 else self.script.action(sim, sim.elapsed_steps)[0]
        if action is None:
            if self.script_stop < 0:
                self.script_stop = sim.elapsed_steps
            return np.zeros(RAW_ACTION_DIM, np.float32)
        return action

    def expert_block(self, sim):
        return _LiveBlock(self._script_action)

    def end(self):
        import json
        events = self.script.events if self.script is not None else []
        return dict(super().end(), script_stop=np.int32(self.script_stop),
                    script_events=np.array(json.dumps(events, default=lambda v: v.tolist())))  # numpy values


class ScriptTakeoverAgent(_ScriptTakeover, LatentPolicyAgent):
    """Student: one-sample policy without planning; expert: the scripted controller."""


class _PatchedBlock:
    """A block whose k-th action is passed through `patch` when the episode loop reads it, i.e. with the
    simulator state of that control step. The loop reads each of the STRIDE entries exactly once, in order."""

    def __init__(self, block, patch):
        self.block, self.patch = block, patch

    def __getitem__(self, k):
        return self.patch(self.block[k])


class AlignOracleAgent(ProprioPolicyAgent):
    """Upper bound for grasp alignment: the proprio student acts as usual, but while the hand comes down on a
    box the horizontal part of its wrist action is replaced by the scripted controller's descend step, which
    moves the wrist to the controller's grasp pose of that box (read from the simulator).

    The wrist's x and y actions are replaced at every control step at which student_starts.pregrasp_box names a
    box: the wrist is below the height it is reset to, no box is lifted or pressed by two or more hand parts
    (so from the start of a grasp attempt the student alone controls the hand), and the grasp pose of the
    nearest box that is neither in the structure nor on the ground is horizontally within `radius` of the wrist.
    The replacement is the controller's bounded step (10 mm per control step) from the commanded wrist target
    to that grasp pose. Height and fingers are always the student's.

    error_m: the box position behind the grasp pose is off by this distance, in a horizontal direction drawn
    once per box and episode from the scene seed: what a position estimate with that error would give.

    Diagnostic only: the conditions and the grasp pose read the simulator state. Up to the first replaced
    action the run is identical to the student-only run (--variant proprio with the same config).
    """

    def __init__(self, *args, radius=.05, error_m=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.radius, self.error_m = radius, error_m

    def begin(self, env, scene_seed):
        super().begin(env, scene_seed)
        self.offsets, self.low = pregrasp_constants(env.env, scene_seed)
        angle = np.random.default_rng(np.random.SeedSequence([scene_seed, 1126])).uniform(0, 2*np.pi, len(self.offsets))
        self.error = self.error_m*np.stack([np.cos(angle), np.sin(angle)], 1)
        self.aligned = []

    def end(self):
        """Per control step: the box the wrist was moved to (-1: the student's action was executed) and the
        horizontal distance (m) from the wrist to that box's true grasp pose before the step (nan without one)."""
        box, distance = zip(*self.aligned)
        return dict(align_box=np.asarray(box, np.int8), align_distance=np.asarray(distance, np.float32))

    def _align(self, action):
        sim = self.env.env
        grasp = sim.history[-1]['object_pose'][:, :2]-self.offsets
        box = pregrasp_box(sim, self.env.members, grasp+self.error, self.low, self.radius)
        if box is None:
            self.aligned.append((-1, np.nan))
            return action
        action = action.copy()
        action[:2] = np.clip(grasp[box]+self.error[box]-sim.targets[:2], -.010, .010)/sim.action_scale[:2]
        self.aligned.append((box, np.linalg.norm(grasp[box]-sim.data.qpos[sim.qids[:2]])))
        return action

    def step(self, frame):
        return _PatchedBlock(super().step(frame), self._align)


class AlignRecordAgent(AlignPolicyAgent):
    """AlignPolicyAgent that also records, at every decision, the true alignment offset (state_variables.from_env
    with nearest_box, the estimator's definition) read from the simulator; the policy still gets the estimate.
    end() adds align_truth (decisions, 3) beside align_estimate. Diagnostic only."""

    use_truth = False

    def begin(self, env, scene_seed):
        from assignment.training.data.scripted import box_grasps
        self.env, self.grasps = env, box_grasps(env.env, scene_seed, full_grip=True)

    def reset(self, seed=None):
        super().reset(seed)
        self.truths = []

    def end(self):
        return dict(super().end(), align_truth=np.asarray(self.truths, np.float32).reshape(-1, 3))

    def _extra(self, z):
        from assignment.training.data.state_variables import from_env, nearest_box
        from assignment.training.training.finetune_align import ALIGN, align_features
        estimate = super()._extra(z)
        sim = self.env.env
        truth = from_env(sim, nearest_box(sim, self.grasps), self.grasps)[ALIGN]
        self.truths.append(truth)
        if not self.use_truth:
            return estimate
        return align_features(torch.from_numpy(truth)[None].to(self.device))[0]


class AlignTruthAgent(AlignRecordAgent):
    """Upper bound for the estimate: the policy gets the true alignment offset; the estimate is only recorded."""

    use_truth = True


class ServoRecordAgent(ServoAlignAgent):
    """ServoAlignAgent (plan A) that also records, at every decision, the true state_variables (from_env with
    nearest_box, the estimator's definition) read from the simulator. use_truth=False: the correction uses the
    estimate (what runs at test time); True: it uses the truth (upper bound of the correction, A0). The policy's
    alignment input is the estimate in both. end() adds servo_truth (decisions, 7) and align_truth (decisions, 3).
    Diagnostic only."""

    use_truth = False

    def begin(self, env, scene_seed):
        from assignment.training.data.scripted import box_grasps
        self.env, self.grasps = env, box_grasps(env.env, scene_seed, full_grip=True)

    def reset(self, seed=None):
        super().reset(seed)
        self.truths = []

    def end(self):
        from assignment.training.training.finetune_align import ALIGN
        truth = np.asarray(self.truths, np.float32).reshape(-1, 7)
        return dict(super().end(), servo_truth=truth, align_truth=truth[:, ALIGN])

    def _servo_variables(self, estimate):
        from assignment.training.data.state_variables import from_env, nearest_box
        sim = self.env.env
        truth = from_env(sim, nearest_box(sim, self.grasps), self.grasps)
        self.truths.append(truth)
        return truth if self.use_truth else estimate


class ServoTruthAgent(ServoRecordAgent):
    """Upper bound of plan A: the correction uses the true offsets; the policy still gets the estimate."""

    use_truth = True


class WMSelectRecordAgent(ServoRecordAgent, WMSelectAgent):
    """WMSelectAgent (world-model candidate selection, Experiment 3.9) with ServoRecordAgent's record of the true
    state_variables at every decision; the corrections and the phases use the estimate. end() also has the selection
    record of WMSelectAgent (select_phase, select_choice, select_first, select_best). Diagnostic only."""


class WMBranchRecordAgent(WMSelectRecordAgent):
    """WMSelectRecordAgent that also executes, at every branch_every-th decision the world model scores, each
    candidate's imagined blocks (with the correction if correct_imagined) in copies of the simulator restored to
    this decision's state (sim_branch.py, sim_workers processes), and records the true outcome after them beside
    the heads' scores of the imagined latents. end() adds per branched decision (candidate arrays padded to 16
    with NaN: the number of candidates differs between offset and sampled decisions): br_phase, br_held (a box
    outside the tower lifted at the last step, 0/1), br_count (official count at the last step), br_count_start,
    br_held_score and br_count_score (the heads of the phase's scorer that exist, NaN otherwise), br_choice
    (the candidate executed), br_offsets (1: the candidates were offsets); none of these when no decision was scored. Diagnostic only: the truth is never used
    to choose."""

    def __init__(self, *args, branch_every=2, sim_workers=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.branch_every, self.sim_workers, self.pool = branch_every, sim_workers, None

    def begin(self, env, scene_seed):
        super().begin(env, scene_seed)
        self.pool = mp.get_context('spawn').Pool(self.sim_workers, sim_branch.init, (scene_seed, env.task.horizon))

    def reset(self, seed=None):
        super().reset(seed)
        self.branches, self.n_scored = [], 0

    def end(self):
        self.pool.terminate()
        self.pool = None
        out = super().end()
        keys = ('phase', 'held', 'count', 'count_start', 'held_score', 'count_score', 'choice', 'offsets')
        if self.branches:
            out.update({f'br_{k}': np.stack([b[k] for b in self.branches]) for k in keys})
        return out

    def _choose(self, ctx, extra):
        self.scored = None
        chunk = super()._choose(ctx, extra)
        if self.scored is None:
            return chunk
        self.n_scored += 1
        if (self.n_scored-1) % self.branch_every:
            return chunk
        phase, acts, pred, offsets = self.scored
        raw = np.clip(acts.float().cpu().numpy()*self.a_std+self.a_mean, -1, 1).reshape(len(acts), -1, RAW_ACTION_DIM)
        snap = sim_branch.snapshot(self.env.env)
        res = self.pool.map(sim_branch.branch, [(snap, r) for r in raw], 1)
        heads = {h['name']: h for h in self.scorer[phase]}
        score = {n: (self._score(heads[n], pred).float().cpu().numpy() if n in heads else np.full(len(acts), np.nan, np.float32))
                 for n in ('held', 'count')}
        pad = lambda x: np.concatenate([np.asarray(x, np.float32), np.full(16-len(x), np.nan, np.float32)])
        self.branches.append(dict(phase=np.int8(phase), held=pad([r['lifted'][-1] for r in res]),
                                  count=pad([r['count'][-1] for r in res]),
                                  count_start=np.int8(res[0]['count_start']), held_score=pad(score['held']),
                                  count_score=pad(score['count']), choice=np.int8(self.choices[-1][1]),
                                  offsets=np.int8(offsets)))
        return chunk


VARIANTS = dict(switch=SwitchAgent, sim=SimSelectionAgent, reloc=RelocalizingPlanningAgent,
                takeover=TeacherTakeoverAgent, takeover_planner=PlannerTakeoverAgent,
                takeover_script=ScriptTakeoverAgent, proprio=ProprioPolicyAgent, align_oracle=AlignOracleAgent,
                command=CommandPolicyAgent, subgoal=SubgoalPolicyAgent,
                align=AlignRecordAgent, align_truth=AlignTruthAgent,
                servo=ServoRecordAgent, servo_truth=ServoTruthAgent, wmselect=WMSelectRecordAgent,
                wmbranch=WMBranchRecordAgent)
