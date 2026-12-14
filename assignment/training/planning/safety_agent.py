"""World-model safety check on top of the servo agent (plan 3.10, Experiment 13).

At every decision the world model imagines the policy's chunk (its first `horizon` blocks, the horizon of the readout
heads given) from the last C real latents and the blocks executed between them, and the readout head 'count' gives
the expected official count there; count_model.py reads the count from the current latent. When the imagined count is
lower than the current one by more than `drop` (the policy is about to knock the tower or drop its box), the block is
not executed: the wrist goes straight up at `rise` per control step to the height that clears a tower of that count
(servo_agent's reapproach_box_h, reapproach_clear and reapproach_reset_z), with no horizontal or finger action (a held
box stays held); at the next decision the check runs again on the policy's new chunk. Above that height the hand
holds still. With heads that look further than the chunk (e.g. 32 blocks), the chunk is chained: the world model
imagines its blocks, the policy samples (noise 0) another chunk from the imagined latent, with the alignment input
the decision's estimate moved by the wrist's own commanded horizontal change, and the imagined blocks go on with it.
`consecutive` checks in a row must fire before a block is vetoed, and after `max_veto` vetoed decisions in a row the
policy's block runs once (the placing itself lowers the official count while the hand touches the tower, so a check
that keeps firing must not freeze the hand). The agent reads only the frames and its own actions (evaluate.py --kind safety); the world model's time
is part of the agent's. end() adds per decision the current count, the imagined count and whether the block was vetoed.
"""
import numpy as np
import torch

from assignment.training.planning.servo_agent import ServoAlignAgent


class SafetyAgent(ServoAlignAgent):
    def __init__(self, policy_path, device='cuda', heads=None, count_model_path=None, drop=.5, rise=.01, consecutive=1,
                 max_veto=None, **kwargs):
        if heads is None or count_model_path is None:
            raise ValueError('give heads (wm_readout.py heads.pt) and count_model_path (count_model.py)')
        super().__init__(policy_path, device, **kwargs)
        from assignment.training.training import count_model
        ckpt = torch.load(heads, map_location='cpu', weights_only=False)
        if ckpt['horizon'] > 2*self.generate:
            raise ValueError(f'{heads} looks {ckpt["horizon"]} blocks ahead, more than twice generate={self.generate}')
        h = ckpt['heads']['count']
        self.head = dict(horizon=ckpt['horizon'], net=h['net'].to(device).eval(),
                         mean=torch.from_numpy(h['mean']).float().to(device), std=torch.from_numpy(h['std']).float().to(device))
        self.counter2 = count_model.load(count_model_path, device)
        self.drop, self.rise, self.consecutive, self.max_veto = drop, rise, consecutive, max_veto
        self.a_mean_t = torch.from_numpy(self.a_mean).to(device)
        self.a_std_t = torch.from_numpy(self.a_std).to(device)

    def reset(self, seed=None):
        super().reset(seed)
        self.frames, self.blocks, self.checks, self.veto = [], [], [], False
        self.fired, self.vetoed = 0, 0

    def end(self):
        c = np.asarray(self.checks, np.float32).reshape(-1, 3)
        return dict(super().end(), safety_now=c[:, 0], safety_future=c[:, 1], safety_veto=c[:, 2].astype(np.int8))

    def _choose(self, ctx, extra):
        first = super()._choose(ctx, extra)
        past = self.encoder.cfg.context-1
        self.veto = False
        if len(self.frames) < past:
            self.checks.append((np.nan, np.nan, 0))
            return first
        z = self.history[-1]*self.z_std+self.z_mean
        frames = torch.stack(self.frames[len(self.frames)-past:]+[z])[None]
        horizon = self.head['horizon']
        own = first[:horizon]
        hist = torch.stack(self.blocks[len(self.blocks)-past:])
        model, mean, std = self.counter2
        with torch.no_grad(), self._autocast():
            if horizon > len(own):
                own = torch.cat([own, self._continue(frames, hist, own, horizon-len(own))])
            acts = torch.cat([hist, own])[None]
            pred = self.encoder.rollout(frames, self.encoder.action_encoder(acts), horizon)[:, -1].float()
            p = self.head['net']((pred-self.head['mean'])/self.head['std']).softmax(-1).float()
            future = float((p*torch.arange(p.shape[1], device=p.device)).sum(-1))
            now = int(model(((z-torch.from_numpy(mean).to(z.device))/torch.from_numpy(std).to(z.device))[None].float()).argmax(-1))
        self.fired = self.fired+1 if future < now-self.drop else 0
        self.veto = self.fired >= self.consecutive and (self.max_veto is None or self.vetoed < self.max_veto)
        self.vetoed = self.vetoed+1 if self.veto else 0
        self.safe_count = now
        self.checks.append((now, future, int(self.veto)))
        return first

    def _continue(self, frames, hist, own, n):
        """n more blocks (normalized): the policy's chunk sampled at the latent imagined after own (class docstring)."""
        from assignment.training.data.cache import STRIDE
        from assignment.training.training.finetune_align import align_features
        mid = self.encoder.rollout(frames, self.encoder.action_encoder(torch.cat([hist, own])[None]), len(own))[:, -1].float()
        raw = (own*self.a_std_t+self.a_mean_t).clamp(-1, 1).reshape(len(own), STRIDE, -1)
        moved = raw[..., :2].sum((0, 1)).float().cpu().numpy()*self.memory.scale[:2]
        v = self.decision
        align = torch.tensor([[v[0]+moved[0]*v[2], v[1]+moved[1]*v[2], v[2]]], dtype=torch.float32, device=self.device)
        ctx = ((mid-self.z_mean)/self.z_std)[:, None]
        more = self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator,
                                  proprio=align_features(align), noise=0.)[0]
        return more[:n]

    def step(self, frame):
        fresh = not self.queue
        block = super().step(frame)
        if fresh and self.veto:
            self.queue = []          # a stuck chunk planned at a vetoed decision is dropped too
            block = block.copy()
            z = float(self.memory.change[2])
            target = max(0., self.safe_count*self.re['box_h']+self.re['clear']-self.re['reset_z'])
            for k in range(len(block)):
                dz = float(np.clip(target-z, 0., self.rise))
                block[k, :] = 0.
                block[k, 2] = dz/self.memory.scale[2]
                z += dz
            self.executed = block
            if self.stuck_memory is not None:
                self.pending = block
        keep = self.encoder.cfg.context-1
        self.frames = (self.frames+[self.history[-1]*self.z_std+self.z_mean])[-keep:]
        self.blocks = (self.blocks+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).float()
                                    .to(self.device)])[-keep:]
        return block


SHIFT_BLOCKS = 2


class LossSafetyAgent(ServoAlignAgent):
    """The safety check with the tower-loss head (wm_readout.py --loss), only near the tower (Experiment 13).

    Near the tower, as the agent can tell from its estimator and its own actions (a held box 0 to near_z above the
    tower top and within near_xy of it; or no held box, the commanded wrist below the start height and within
    near_release horizontally of where it was at the last decision that saw a held box, the last release), the world
    model imagines the policy's chunk chained to the head's horizon (as SafetyAgent) and the head reads, from the
    current latent with the imagined one, the probability that the tower loses a box or a box falls over by then. At
    or below `threshold` the chunk runs. Above it, more chunks are imagined the same way: one sampled with
    sample_noise (another of the policy's own ways) and `shifts` copies of the policy's chunk whose first SHIFT_BLOCKS
    blocks also move the wrist sideways by a random offset (each axis normal with shift_sigma, drawn afresh from the
    policy's chunk every time, never added up); the one with the lowest probability runs if it is at or below the threshold; else no
    block of the policy runs: the wrist goes up `retreat` over the block, nothing else moves, and the next decision
    checks again. Away from the tower nothing is imagined. held_only: only the held-box case counts as near the tower.
    freeze ({count: threshold}, with count_model_path; e.g. {"2": .995, "3": .99}): near the tower, when count_model
    reads one of these counts from the current latent and the policy's chunk is above that count's threshold, the hand
    stops for good: every action is 0 until the episode ends (no candidates, no retreat).
    hold (with no candidates: sample_noise None and shifts 0): instead of the retreat, every action of the block is 0
    (the hand holds still and keeps the box), for at most max_hold blocks in a row, after which the policy's block runs
    once. end() adds per decision: near (0/1), the probability of
    the policy's chunk, the chosen candidate (-1: retreat) and the lowest probability.
    """

    def __init__(self, policy_path, device='cuda', loss_heads=None, threshold=.5, sample_noise=1., shifts=2,
                 shift_sigma=.01, retreat=.02, near_z=.08, near_xy=.06, near_release=.10, held_only=False, hold=False,
                 max_hold=None, freeze=None, count_model_path=None, **kwargs):
        if loss_heads is None:
            raise ValueError('give loss_heads: a wm_readout.py --loss heads.pt')
        super().__init__(policy_path, device, **kwargs)
        ckpt = torch.load(loss_heads, map_location='cpu', weights_only=False)
        if ckpt['horizon'] > 2*self.generate:
            raise ValueError(f'{loss_heads} looks {ckpt["horizon"]} blocks ahead, more than twice generate={self.generate}')
        h = ckpt['heads']['loss']
        self.head = dict(horizon=ckpt['horizon'], net=h['net'].to(device).eval(),
                         mean=torch.from_numpy(h['mean']).float().to(device), std=torch.from_numpy(h['std']).float().to(device))
        self.threshold, self.sample_noise, self.shifts, self.shift_sigma = threshold, sample_noise, shifts, shift_sigma
        self.retreat, self.held_only, self.hold, self.max_hold = retreat, held_only, hold, max_hold
        self.freeze = None if freeze is None else {int(k): float(v) for k, v in freeze.items()}
        if self.freeze is not None:
            if count_model_path is None:
                raise ValueError('freeze needs count_model_path')
            from assignment.training.training import count_model
            self.counter3 = count_model.load(count_model_path, device)
        self.near_rule = dict(z=near_z, xy=near_xy, release=near_release)
        self.a_mean_t = torch.from_numpy(self.a_mean).to(device)
        self.a_std_t = torch.from_numpy(self.a_std).to(device)

    def reset(self, seed=None):
        super().reset(seed)
        self.frames, self.blocks, self.checks, self.veto, self.release_xy = [], [], [], False, None
        self.rng = np.random.default_rng(0 if seed is None else int(seed))
        self.held_in_row, self.frozen, self.frozen_at = 0, False, -1

    def end(self):
        c = np.asarray(self.checks, np.float32).reshape(-1, 4)
        return dict(super().end(), safety_frozen_at=np.int32(self.frozen_at), safety_near=c[:, 0].astype(np.int8), safety_first=c[:, 1],
                    safety_choice=c[:, 2].astype(np.int8), safety_best=c[:, 3])

    def _shifted(self, chunk):
        """chunk (normalized) whose first SHIFT_BLOCKS blocks also move the wrist by a random horizontal offset."""
        from assignment.training.data.cache import STRIDE
        raw = (chunk*self.a_std_t+self.a_mean_t).reshape(len(chunk), STRIDE, -1).clone()
        steps = SHIFT_BLOCKS*STRIDE
        per = self.rng.normal(0, self.shift_sigma, 2)/steps/self.memory.scale[:2]
        add = torch.zeros_like(raw[..., :2]).reshape(-1, 2)
        add[:steps] = torch.from_numpy(per).to(add)
        raw[..., :2] = (raw[..., :2]+add.reshape(raw[..., :2].shape)).clamp(-1, 1)
        return (raw.reshape(len(chunk), -1)-self.a_mean_t)/self.a_std_t

    def _near(self, v):
        change = self.memory.change
        if v[6] > 0:
            self.release_xy = change[:2].copy()
            return bool(0 <= v[5] < self.near_rule['z'] and np.linalg.norm(v[3:5]) < self.near_rule['xy'])
        return bool(not self.held_only and self.release_xy is not None and change[2] < 0
                    and np.linalg.norm(change[:2]-self.release_xy) < self.near_rule['release'])

    def _loss(self, cands, frames, hist, z):
        """Probability of a tower loss by the head's horizon for each chunk of cands (K, generate, action_dim)."""
        from assignment.training.data.cache import STRIDE
        from assignment.training.training.finetune_align import align_features
        k, horizon = len(cands), self.head['horizon']
        own = cands[:, :min(horizon, cands.shape[1])]
        f = frames.expand(k, -1, -1)
        h = hist[None].expand(k, -1, -1)
        if horizon > own.shape[1]:
            mid = self.encoder.rollout(f, self.encoder.action_encoder(torch.cat([h, own], 1)), own.shape[1])[:, -1].float()
            raw = (own*self.a_std_t+self.a_mean_t).clamp(-1, 1).reshape(k, own.shape[1], STRIDE, -1)
            moved = raw[..., :2].sum((1, 2)).float().cpu().numpy()*self.memory.scale[:2]
            v = self.decision
            align = np.concatenate([v[0:2]+moved*v[2], np.full((k, 1), v[2])], 1)
            more = self.policy.sample(((mid-self.z_mean)/self.z_std)[:, None], self.generate, self.n_steps, self.lag,
                                      self.generator, proprio=align_features(torch.from_numpy(align).float().to(self.device)),
                                      noise=0.)
            own = torch.cat([own, more[:, :horizon-own.shape[1]]], 1)
        pred = self.encoder.rollout(f, self.encoder.action_encoder(torch.cat([h, own], 1)), horizon)[:, -1].float()
        x = torch.cat([z[None].expand(k, -1).float(), pred], 1)
        return self.head['net']((x-self.head['mean'])/self.head['std']).softmax(-1)[:, 1].float().cpu().numpy()

    def _choose(self, ctx, extra):
        first = super()._choose(ctx, extra)
        past = self.encoder.cfg.context-1
        self.veto = False
        if self.frozen:
            self.veto = True
            self.checks.append((0, np.nan, -2, np.nan))
            return first
        near = self._near(self.decision)
        if not near or len(self.frames) < past:
            self.held_in_row = 0
            self.checks.append((int(near), np.nan, 0, np.nan))
            return first
        z = self.history[-1]*self.z_std+self.z_mean
        frames = torch.stack(self.frames[len(self.frames)-past:]+[z])[None]
        hist = torch.stack(self.blocks[len(self.blocks)-past:])
        with torch.no_grad(), self._autocast():
            p0 = float(self._loss(first[None], frames, hist, z)[0])
            if self.freeze is not None:
                model, mean, std = self.counter3
                count = int(model(((z-torch.from_numpy(mean).to(z.device))/torch.from_numpy(std).to(z.device))[None].float()).argmax(-1))
                if count in self.freeze and p0 > self.freeze[count]:
                    self.frozen, self.veto, self.frozen_at = True, True, len(self.modes)-1
                    self.checks.append((1, p0, -2, p0))
                else:
                    self.checks.append((1, p0, 0, p0))
                return first
            if p0 <= self.threshold or (self.max_hold is not None and self.held_in_row >= self.max_hold):
                self.held_in_row = 0
                self.checks.append((1, p0, 0, p0))
                return first
            if self.sample_noise is None and self.shifts == 0:
                self.veto, self.held_in_row = True, self.held_in_row+1
                self.checks.append((1, p0, -1, p0))
                return first
            more = [self.policy.sample(ctx, self.generate, self.n_steps, self.lag, self.generator,
                                       proprio=None if extra is None else extra[None], noise=self.sample_noise)[0]]
            more += [self._shifted(first) for _ in range(self.shifts)]
            more = torch.stack(more)
            p = self._loss(more, frames, hist, z)
        best = int(np.argmin(p))
        if p[best] <= self.threshold:
            self.checks.append((1, p0, best+1, float(p[best])))
            return more[best]
        self.veto = True
        self.checks.append((1, p0, -1, float(p[best])))
        return first

    def step(self, frame):
        fresh = not self.queue
        block = super().step(frame)
        if fresh and self.veto:
            self.queue = []
            block = np.zeros_like(block)
            if not self.hold and not self.frozen:
                block[:, 2] = self.retreat/len(block)/self.memory.scale[2]
            self.executed = block
            if self.stuck_memory is not None:
                self.pending = block
        keep = self.encoder.cfg.context-1
        self.frames = (self.frames+[self.history[-1]*self.z_std+self.z_mean])[-keep:]
        self.blocks = (self.blocks+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).float()
                                    .to(self.device)])[-keep:]
        return block


class ReleaseTimingAgent(LossSafetyAgent):
    """When to let go on the tower, chosen by the world model (Experiment 13).

    Once per held box, at the first decision at which the estimator sees it within release_z of the tower top and
    within near_xy of it, the world model imagines, chained to the head's horizon as LossSafetyAgent: the policy's
    chunk as it is, and for each w in waits the same chunk with its release put off by w blocks (w blocks of no action
    inserted before the first block whose finger actions open the hand by more than OPEN; a chunk that does not open
    stays as it is). The tower-loss head scores each; a delay is chosen only if its probability is lower than the
    policy's by more than margin. A chosen delay then acts on the executed blocks: while the box is held, a block of
    the policy that opens the hand is replaced by no action, w times. end() keeps per decision the choice (-1 none, 0
    the policy, k the k-th delay, -3 a delayed block) in safety_choice and the probabilities in safety_first/safety_best.
    """

    OPEN = .02

    def __init__(self, policy_path, device='cuda', waits=(2, 4), release_z=.03, margin=.05, **kwargs):
        kwargs.setdefault('hold', True)          # a delayed block is no action at all
        super().__init__(policy_path, device, **kwargs)
        self.waits, self.release_z, self.margin = list(waits), release_z, margin

    def reset(self, seed=None):
        super().reset(seed)
        self.timed, self.delay = False, 0

    def _opening(self, block_norm):
        """Closure change (open -> closed units) of one normalized block's finger actions."""
        from assignment.training.data.cache import STRIDE
        raw = (block_norm*self.a_std_t+self.a_mean_t).clamp(-1, 1).reshape(STRIDE, -1)[:, 3:].float().cpu().numpy()
        change = (raw*self.memory.scale[3:]).sum(0)
        return float(change@self.closure_dir/(self.closure_dir@self.closure_dir))

    def _choose(self, ctx, extra):
        first = ServoAlignAgent._choose(self, ctx, extra)
        past = self.encoder.cfg.context-1
        v = self.decision
        self.veto = False
        if v[6] == 0:
            self.timed, self.delay = False, 0
        if self.delay > 0 and v[6] > 0 and self._opening(first[0]) < -self.OPEN:
            self.delay -= 1
            self.veto = True
            self.checks.append((1, np.nan, -3, np.nan))
            return first
        if (self.timed or v[6] == 0 or not (-.01 < v[5] < self.release_z) or np.linalg.norm(v[3:5]) >= self.near_rule['xy']
                or len(self.frames) < past):
            self.checks.append((0, np.nan, -1, np.nan))
            return first
        self.timed = True
        z = self.history[-1]*self.z_std+self.z_mean
        frames = torch.stack(self.frames[len(self.frames)-past:]+[z])[None]
        hist = torch.stack(self.blocks[len(self.blocks)-past:])
        still = ((torch.zeros(1, first.shape[-1], device=first.device)-self.a_mean_t[None].float())/self.a_std_t[None].float()).to(first.dtype)
        opens = [i for i in range(len(first)) if self._opening(first[i]) < -self.OPEN]
        cands = [first]
        for w in self.waits:
            r = opens[0] if opens else None
            cands.append(first if r is None else torch.cat([first[:r], still.expand(w, -1), first[r:len(first)-w]]))
        with torch.no_grad(), self._autocast():
            p = self._loss(torch.stack(cands), frames, hist, z)
        best = int(np.argmin(p))
        if best > 0 and opens and p[best] < p[0]-self.margin:
            self.delay = self.waits[best-1]
        else:
            best = 0
        self.checks.append((1, float(p[0]), best, float(p[best])))
        return first
