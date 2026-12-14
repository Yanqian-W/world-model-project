"""One-sample policy agent conditioned on the alignment offset estimated from the current frame (Experiment 3.6)."""
import numpy as np
import torch

from assignment.training.planning.agent import LatentPolicyAgent


class AlignPolicyAgent(LatentPolicyAgent):
    """LatentPolicyAgent for a policy fine-tuned with finetune_align.py.

    At every decision the estimator named in the policy's info (estimator.py) reads the current 128 px frame, the
    one the world model encodes, and its alignment offset (finetune_align.align_features) is the policy's extra
    input. The agent reads only the frames, so it runs under the official evaluate.py (--kind align) and under
    diagnose_failures.py (--variant align); its time is part of the agent's. end() returns the estimates of the
    episode's decisions (align_estimate: x, y in metres and the valid bit).
    """

    def __init__(self, policy_path, device='cuda', estimator=None, **kwargs):
        """estimator: path of an estimator.pt to use instead of the one in the policy's info."""
        super().__init__(policy_path, device, **kwargs)
        if self.info.get('extra_input') != 'align':
            raise ValueError('this policy has no alignment input; it was not trained with finetune_align.py')
        from assignment.training.training.estimator import load
        self.estimator_path = self.info['estimator'] if estimator is None else estimator
        self.estimator = load(self.estimator_path, device)
        self.frame = None

    def reset(self, seed=None):
        super().reset(seed)
        self.estimates = []

    def end(self):
        return dict(super().end(), align_estimate=np.asarray(self.estimates, np.float32).reshape(-1, 3))

    def step(self, frame):
        self.frame = frame
        return super().step(frame)

    def _extra(self, z):
        from assignment.training.training.estimator import Estimator
        from assignment.training.training.finetune_align import ALIGN, align_features
        x = torch.from_numpy(np.ascontiguousarray(self.frame)).to(self.device)[None]
        with self._autocast():
            v = Estimator.variables(self.estimator(x, None))[:, ALIGN]
        self.estimates.append(v[0].cpu().numpy())
        return align_features(v)[0]
