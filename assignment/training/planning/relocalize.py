"""Planner with a relocalizing subgoal index, whole-rollout scoring and a stall gate (docs/cn/Experiment.md).

GoalPlanningAgent with four changes, each with its own switch:

  window      Every step, find the subgoal m* closest to the current latent among subgoals
              m-back .. m+ahead around the current target m (the initial frame counts as
              subgoal -1) and make m*+1 the target. The target can skip ahead and move back.
  timeout     When the target has not changed for more than `timeout` control steps, m* is
              searched among all subgoals once.
  path_score  A candidate's score is its closest approach to the target over the whole
              predicted rollout plus the distance of its final latent to the subgoal after
              the target:  min_h ||z_hat_h - g_m||^2 + ||z_hat_H - g_{m+1}||^2.
  gate        While the target has not changed for more than `gate` control steps, the policy's
              first candidate is executed without scoring it against the subgoal; the target
              keeps following its rule and planning resumes as soon as it changes.

With window=None, timeout=None, path_score=False and gate=None the agent acts exactly like
GoalPlanningAgent.
"""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class RelocalizingPlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', window=(2, 6), timeout=160, path_score=True, gate=None,
                 **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.window = tuple(window) if window is not None else None
        self.timeout, self.path_score, self.gate = timeout, path_score, gate

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.calls, self.moved, self.relocations, self.gated = 0, 0, [], []
        if goal_frames is not None:
            # anchors[k] is subgoal k-1; anchors[0] is the initial frame.
            self.anchors = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals])

    def goal_index(self, z):
        n, step, prev = len(self.goals), self.calls*STRIDE, self.index
        if self.window is None:
            index = super().goal_index(z)
        else:
            d = (z-self.anchors).square().sum(-1)
            lo, hi = max(prev-self.window[0], -1), min(prev+self.window[1], n-1)
            index = min(lo+int(d[lo+1:hi+2].argmin())+1, n-1)
        if index != prev:
            self.moved = step
        if self.timeout is not None and step-self.moved > self.timeout:
            target = min(int((z-self.anchors).square().sum(-1).argmin()), n-1)
            self.relocations.append((step, index, target))
            index, self.moved = target, step
        self.index = index
        return index

    def end(self):
        """Episode log as arrays: timeout relocations (control step, target before, target after) and,
        per step() call, whether the stall gate was closed."""
        r = np.asarray(self.relocations, np.int32).reshape(-1, 3)
        return dict(reloc_step=r[:, 0], reloc_from=r[:, 1], reloc_to=r[:, 2], gated=np.asarray(self.gated, bool))

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        m = self.goal_index(z)
        gated = self.gate is not None and self.calls*STRIDE-self.moved > self.gate
        self.gated.append(gated)
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator, noise=self.noise)
            best = 0
            if n > 1 and not gated:
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate).float()
                if self.path_score:
                    after = self.goals[min(m+1, len(self.goals)-1)]
                    self.last_distance = ((pred-self.goals[m]).square().sum(-1).min(1).values
                                          + (pred[:, -1]-after).square().sum(-1))
                else:
                    self.last_distance = (pred[:, -1]-self.goals[m]).square().sum(-1)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.calls += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
