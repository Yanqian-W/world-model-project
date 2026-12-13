"""One-sample policy agent conditioned on subgoals generated from the episode's first frame (Experiments 3.5, 3.6)."""
import numpy as np
import torch

from assignment.training.planning.agent import LatentPolicyAgent


class SubgoalPolicyAgent(LatentPolicyAgent):
    """LatentPolicyAgent for a policy fine-tuned with finetune_goal.py.

    At the first decision of an episode the generator named in the policy's info (goal_model) turns the first
    frame's latent into the four subgoals; every decision then adds goal_model.subgoal_features of them and the
    current latent: mode 'all' gives all four, mode 'k' the one of the placed count that the count model
    (count_model) predicts from the current latent. The agent reads only the frames, so it runs under the official
    evaluate.py (--kind subgoal) and under diagnose_failures.py (--variant subgoal).
    """

    def __init__(self, policy_path, device='cuda', **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if self.info.get('extra_input') != 'subgoal':
            raise ValueError('this policy has no subgoal input; it was not trained with finetune_goal.py')
        from assignment.training.training import count_model, goal_model
        self.mode = self.info['subgoal_mode']
        self.goal_model, mean, std = goal_model.load(self.info['goal_model'], device)
        models = [(self.info['goal_model'], mean, std)]
        self.count_model = None
        if self.mode == 'k':
            self.count_model, mean, std = count_model.load(self.info['count_model'], device)
            models.append((self.info['count_model'], mean, std))
        for path, mean, std in models:
            if not (torch.allclose(torch.as_tensor(mean, device=device), self.z_mean)
                    and torch.allclose(torch.as_tensor(std, device=device), self.z_std)):
                raise ValueError(f'{path} uses another latent normalization than the policy')
        self.goals = None

    def reset(self, seed=None):
        super().reset(seed)
        self.goals = None
        self.counts = []

    def end(self):
        return dict(super().end(), predicted_count=np.asarray(self.counts, np.int8))

    def _extra(self, z):
        """The first call of an episode comes at its first frame (the queue is empty after reset), so the subgoals
        are made from that frame's latent."""
        from assignment.training.training.goal_model import scene_goals, subgoal_features
        if self.goals is None:
            self.goals = scene_goals(self.goal_model, z[None].float())
        k = None
        if self.mode == 'k':
            k = self.count_model(z[None].float()).argmax(-1)
            self.counts.append(int(k))
        return subgoal_features(self.goals, z[None].float(), self.mode, k)[0]
