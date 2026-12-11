"""One-sample policy agent whose observation includes proprioception."""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import LatentPolicyAgent


class ProprioPolicyAgent(LatentPolicyAgent):
    """LatentPolicyAgent for a policy trained with PolicyConfig.proprio_dim > 0.

    step(frame) only receives the frame, so the episode loop must call begin(env, scene_seed) with the
    StackTaskEnv before the first step (scripts/test/diagnose_failures.py does); the agent then reads
    the 75-D proprioception (joint positions, joint velocities, actuator targets) from env.env.proprio()
    at every block boundary. No privileged simulator state is read.
    """

    def __init__(self, policy_path, device='cuda', **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if self.stuck_memory is not None:
            raise ValueError('stuck_window, stuck_radius and stuck_execute are implemented in LatentPolicyAgent.step only')
        if not self.policy.cfg.proprio_dim:
            raise ValueError('this policy has no proprioception input; use LatentPolicyAgent')
        self.p_mean = torch.tensor(self.info['proprio_mean'], dtype=torch.float32, device=device)
        self.p_std = torch.tensor(self.info['proprio_std'], dtype=torch.float32, device=device)
        self.env = None

    def begin(self, env, scene_seed):
        self.env = env

    @torch.no_grad()
    def step(self, frame):
        if self.env is None:
            raise RuntimeError('Call agent.begin(env, scene_seed) before step().')
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            proprio = (torch.from_numpy(self.env.env.proprio()).to(self.device)-self.p_mean)/self.p_std
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator, proprio=proprio[None])[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)
