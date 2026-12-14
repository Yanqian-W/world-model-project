"""World-model candidate selection on top of the servo agent (Experiment 3.9).

In the grasp and place phases, read from the frame and the agent's own action memory as the corrections read them
(servo_agent.py), the agent samples `candidates` chunks (the first with the agent's noise, usually 0, the others
with select_noise), rolls the world model out from its last C real latents (C its context) with the blocks executed
between them and each candidate, as many blocks ahead as the phase's head looks, and scores the imagined latent with
the readout heads of wm_readout.py:
  grasp   no box held (estimator), a target box, the commanded wrist below the start height by more than low_m:
          the probability that a box is held after the head's horizon (grasp_heads, if given, else heads);
          grasp_score 'count': the expected official count instead (a candidate that knocks the tower scores
          lower), 'both': the sum of the two
  place   a box held, its bottom less than place_height above the tower top and within place_radius of it:
          the expected official count after the head's horizon (heads)
The best candidate replaces the first only when its score is higher by more than `margin`. The corrections of the
servo agent then act on the chosen block as on any other. correct_imagined: the blocks the world model imagines carry
the horizontal wrist actions the correction would execute (the offset cancelled at the correction's step limit, then
held), not the candidate's own, which the correction overrides (default off: the candidates' own actions).
offsets (list of [dx, dy] in m, the first [0, 0]; default None: off): at a decision where a correction acts (the
correction's own conditions, servo_agent.py), the candidates are the first sample with the correction aimed at the
estimated target shifted by each offset (the imagined blocks carry each one's corrected horizontal actions), and the
chosen offset shifts the correction of the executed block; at the other decisions of the phases the candidates are
sampled as above. phases
names the phases that select (others execute the first candidate). The agent reads only the frames and its own actions (evaluate.py --kind wmselect); the world
model, the heads and the extra samples are part of its time. end() adds per decision the phase (0 none, 1 grasp,
2 place), the chosen candidate (0: the first) and the scores of the first and the chosen candidate.
"""
import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.planning.servo_agent import ServoAlignAgent

GRASP, PLACE = 1, 2


class WMSelectAgent(ServoAlignAgent):
    def __init__(self, policy_path, device='cuda', heads=None, candidates=8, select_noise=.5, margin=.05,
                 phases=('grasp', 'place'), correct_imagined=False, grasp_heads=None, grasp_score='held', offsets=None,
                 **kwargs):
        if heads is None:
            raise ValueError('give heads: the heads.pt of wm_readout.py')
        if not 2 <= candidates <= 16:
            raise ValueError('candidates must be 2-16')
        super().__init__(policy_path, device, **kwargs)
        if grasp_score not in ('held', 'count', 'both'):
            raise ValueError(f'grasp_score {grasp_score}: held, count or both')
        # Per phase: the heads whose scores add up (all from one file, so with one horizon).
        g = heads if grasp_heads is None else grasp_heads
        names = ('held', 'count') if grasp_score == 'both' else (grasp_score,)
        self.scorer = {GRASP: [self._load(g, n, device) for n in names], PLACE: [self._load(heads, 'count', device)]}
        self.candidates, self.select_noise, self.margin = candidates, select_noise, margin
        self.correct_imagined = correct_imagined
        if offsets is not None and not (2 <= len(offsets) <= 16 and offsets[0] == [0, 0]):
            raise ValueError('offsets: 2-16 [dx, dy] (m), the first [0, 0]')
        self.offsets = None if offsets is None else np.asarray(offsets, np.float64)
        self.phase_on = {GRASP: 'grasp' in phases, PLACE: 'place' in phases}
        self.a_mean_t = torch.from_numpy(self.a_mean).to(device)
        self.a_std_t = torch.from_numpy(self.a_std).to(device)

    def reset(self, seed=None):
        super().reset(seed)
        self.frames, self.blocks, self.choices = [], [], []
        self.shift = np.zeros(2)

    def end(self):
        c = np.asarray(self.choices, np.float32).reshape(-1, 4)
        return dict(super().end(), select_phase=c[:, 0].astype(np.int8), select_choice=c[:, 1].astype(np.int8),
                    select_first=c[:, 2], select_best=c[:, 3])

    def _phase(self, v):
        if v[2] > 0 and v[6] == 0 and self.memory.change[2] < -self.low_m:
            return GRASP
        if v[6] > 0 and -.01 < v[5] < self.place_height and np.linalg.norm(v[3:5]) < self.place['radius']:
            return PLACE
        return 0

    def _load(self, path, name, device):
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if ckpt['horizon'] > self.generate:
            raise ValueError(f'{path} looks {ckpt["horizon"]} blocks ahead, more than generate={self.generate}')
        v = ckpt['heads'][name]
        return dict(name=name, horizon=ckpt['horizon'], net=v['net'].to(device).eval(),
                    mean=torch.from_numpy(v['mean']).float().to(device), std=torch.from_numpy(v['std']).float().to(device))

    def _score(self, h, z):
        p = h['net']((z-h['mean'])/h['std']).softmax(-1)
        return p[:, 1] if h['name'] == 'held' else (p*torch.arange(p.shape[1], device=p.device)).sum(-1)

    def _mode(self, v):
        """The servo agent's correction, aimed at the estimated target shifted by the chosen offset."""
        mode, offset, rule = super()._mode(v)
        return mode, (None if offset is None else np.asarray(offset, np.float64)-self.shift), rule

    def _choose(self, ctx, extra):
        self.shift = np.zeros(2)
        prop = None if extra is None else extra[None]
        first = self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator, proprio=prop,
                                   noise=self.noise, start=self.start)[0]
        phase = self._phase(self.decision)
        past = self.encoder.cfg.context-1
        if not phase or not self.phase_on[phase] or len(self.frames) < past:
            self.choices.append((phase, 0, np.nan, np.nan))
            return first
        shifts = None
        if self.offsets is not None and self._mode(self.decision)[0] == phase:
            cands, shifts = first[None].expand(len(self.offsets), -1, -1), self.offsets
        else:
            n = self.candidates-1
            more = self.policy.sample(ctx.expand(n, -1, -1), self.generate, self.n_steps, self.lag, self.generator,
                                      proprio=None if prop is None else prop.expand(n, -1), noise=self.select_noise)
            cands = torch.cat([first[None], more])
        # The last C-1 frames before this one, the blocks executed from them, and this frame.
        frames = self.frames[len(self.frames)-past:]+[self.history[-1]*self.z_std+self.z_mean]
        scorers = self.scorer[phase]
        horizon = scorers[0]['horizon']
        acts = cands[:, :horizon]
        if self.correct_imagined or shifts is not None:
            acts = self._corrected(acts, shifts)
        own = acts
        if past:
            acts = torch.cat([torch.stack(self.blocks[len(self.blocks)-past:])[None].expand(len(cands), -1, -1), acts], 1)
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(frames)[None].expand(len(cands), -1, -1),
                                        self.encoder.action_encoder(acts), horizon)[:, -1].float()
            score = sum(self._score(h, pred).float() for h in scorers)
        # What this decision scored (diagnostic agents read it): the phase, the candidates' imagined blocks and
        # latents, whether the candidates were offsets.
        self.scored = (phase, own, pred, shifts is not None)
        best = int(score.argmax())
        if score[best]-score[0] <= self.margin:
            best = 0
        self.choices.append((phase, best, float(score[0]), float(score[best])))
        if shifts is not None:
            self.shift = shifts[best]
        return cands[best]

    def _corrected(self, acts, shifts=None):
        """acts (K, H, action_dim) normalized, with the horizontal wrist actions of the correction in this phase:
        the offset (less the candidate's shift, shifts (K, 2) or None) cancelled at the correction's step limit over
        the H blocks, 0 after; unchanged outside it."""
        mode, offset, rule = self._mode(self.decision)
        if mode == 0:
            return acts
        k, h = acts.shape[:2]
        raw = (acts*self.a_std_t+self.a_mean_t).clamp(-1, 1).reshape(k, h, STRIDE, -1)
        xy = np.zeros((k, h*STRIDE, 2))
        for c in range(k):
            remaining = -rule['gain']*(offset-(0 if shifts is None else shifts[c]))
            for t in range(h*STRIDE):
                d = np.clip(remaining, -rule['step'], rule['step'])
                xy[c, t], remaining = d/self.memory.scale[:2], remaining-d
        raw[..., :2] = torch.from_numpy(xy.reshape(k, h, STRIDE, 2)).to(raw)
        return (raw.reshape(k, h, -1)-self.a_mean_t)/self.a_std_t

    def step(self, frame):
        """Keeps the real latent of every frame and the block executed from it (the last C-1 of each)."""
        block = super().step(frame)
        keep = self.encoder.cfg.context-1
        self.frames = (self.frames+[self.history[-1]*self.z_std+self.z_mean])[-keep:]
        self.blocks = (self.blocks+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).float()
                                    .to(self.device)])[-keep:]
        return block
