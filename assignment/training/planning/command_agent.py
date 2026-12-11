"""One-sample policy agent whose observation adds the agent's memory of its own commands."""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.data.command_memory import from_env
from assignment.training.planning.agent import LatentPolicyAgent


class CommandPolicyAgent(LatentPolicyAgent):
    """LatentPolicyAgent for a policy fine-tuned with finetune_dagger.py --command.

    Besides the frame latent, the policy reads the change of the commanded targets since the start of the episode,
    which the agent tracks from the actions it has returned (assignment/training/data/command_memory.py). Every
    block returned by step() is assumed to be executed in full before the next call, as in the evaluation loops.
    The agent reads only the frames: the constants of the hand model (action scale, target limits, open-hand finger
    pose) are taken once from a fresh environment, and no environment of an episode is ever read, so the agent
    runs under the official evaluate.py as well as under diagnose_failures.py.
    """

    def __init__(self, policy_path, device='cuda', **kwargs):
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0)
        self.memory = from_env(env)
        env.close()
        super().__init__(policy_path, device, **kwargs)
        if self.stuck_memory is not None:
            raise ValueError('stuck_window, stuck_radius and stuck_execute are implemented in LatentPolicyAgent.step only')
        if self.info.get('extra_input') != 'command':
            raise ValueError('this policy has no command input; use LatentPolicyAgent or ProprioPolicyAgent')
        self.c_mean = torch.tensor(self.info['command_mean'], dtype=torch.float32, device=device)
        self.c_std = torch.tensor(self.info['command_std'], dtype=torch.float32, device=device)

    def reset(self, seed=None):
        super().reset(seed)
        self.memory.reset()
        self.pending = None

    @torch.no_grad()
    def step(self, frame):
        if self.pending is not None:
            for a in self.pending:
                self.memory.step(a)
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            command = (torch.from_numpy(self.memory.change).to(self.device)-self.c_mean)/self.c_std
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator, proprio=command[None], noise=self.noise,
                                        start=self.start)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        self.pending = self.queue.pop(0)
        return self.pending
