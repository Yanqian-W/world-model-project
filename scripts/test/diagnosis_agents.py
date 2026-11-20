"""Variants of the baseline planner used by diagnose_failures.py --variant.

  switch  baseline selection until a given control step, then always the policy's first candidate
          (one policy sample, chosen without looking at the subgoal)
  sim     candidates are scored on their true outcome in the simulator instead of the
          world-model rollout; the subgoal rule and the distance are unchanged
  reloc   RelocalizingPlanningAgent (assignment/training/planning/relocalize.py): windowed and
          timeout subgoal relocalization and whole-rollout scoring; switches go into --config

switch and sim sample the same 16 candidates per step as the baseline and log every replanning step.
"""
import multiprocessing as mp

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.relocalize import RelocalizingPlanningAgent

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
        return {f'sel_{k}': np.stack([r[k] for r in self.records]) for k in self.records[0]} if self.records else {}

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
                                        self.lag, self.generator)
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

    def __init__(self, *args, switch_steps=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.switch_steps = {int(k): int(v) for k, v in (switch_steps or {}).items()}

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
        true[torch.tensor([not o['ok'] for o in out], device=true.device)] = float('inf')
        record.update(sim_distance=true.cpu().numpy().astype(np.float32),
                      count_start=np.int8(out[0]['count_start']),
                      **{k: np.stack([o[k] for o in out]) for k in ('count', 'lifted', 'touched', 'ground')})
        return int(true.argmin())


VARIANTS = dict(switch=SwitchAgent, sim=SimSelectionAgent, reloc=RelocalizingPlanningAgent)
