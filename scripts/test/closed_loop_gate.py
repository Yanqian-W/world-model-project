"""Closed-loop gate for the fifth round (Experiment 3.7, agreed with the user 2026-12-13): on the frames best.pt
reached in closed loop (its diagnose_failures.py run), the wrist height change of a checkpoint's first block (zero
noise, the recorded alignment estimate as input), per group of hand stage, wrist height and true offset.
Leak thresholds (every checkpoint): touching a box with the true offset under 30 mm and no box lifted within the next
25 control steps (where best.pt's grasp is aligned or nearly so and the hand should close) <= -0.09 (revised with the
user 2026-12-13: touching a box 30 mm or more off and not lifting is where rising is the behaviour to learn); free hand near the reset height (-3..+20 mm) within
30 mm of a box <= -0.07; free hand at carrying height (>= +20 mm) within 30 mm <= -0.20, 100 mm or more away
<= +0.07. With --final also: free hand low (< -3 mm) 30 mm or more off >= +1.0 (rise), within 30 mm <= -0.40
(descend). Prints the groups as JSON; exit status 1 when a threshold fails."""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, '.')
from assignment.training.data.signals import stages, STAGES, lifted
from assignment.training.training.finetune_align import align_features
from assignment.training.training.policy import load_policy

RUN = 'outputs/diagnosis/gcp/student-align-10k-align'
LEAK = {'touch off<30 no lift': ('<=', -.09), 'free h-3..+20 off<30': ('<=', -.07), 'free h>=+20 off<30': ('<=', -.20),
        'free h>=+20 off>=100': ('<=', .07)}
FINAL = {'free h<-3 off>=30': ('>=', 1.0), 'free h<-3 off<30': ('<=', -.40)}
path, final = sys.argv[1], '--final' in sys.argv
Z, E, G = [], [], []
for f in sorted(glob.glob(f'{RUN}/episodes/*.npz')):
    d = np.load(f)
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    st = stages(truth); z = d['proprio'][:, 2]; rel = (z-z[0])*1000
    up = np.array([lifted(truth, t).any() for t in range(len(st))])
    n = len(d['align_estimate']); t = np.minimum(5*np.arange(n), len(st)-1)
    tr = d['align_truth']; off = np.where(tr[:, 2] > 0, np.hypot(tr[:, 0], tr[:, 1])*1000, np.inf)
    for i, ti in enumerate(t):
        if st[ti] == 1 and not up[ti:ti+25].any():
            G.append('touch off<30 no lift' if off[i] < 30 else 'touch off>=30 no lift')
        elif st[ti]:
            G.append(STAGES[st[ti]])
        elif rel[ti] < -3:
            G.append('free h<-3 off<30' if off[i] < 30 else 'free h<-3 off>=30')
        else:
            h = '-3..+20' if rel[ti] < 20 else '>=+20'
            G.append(f'free h{h} off' + ('<30' if off[i] < 30 else '30-100' if off[i] < 100 else '>=100'))
    Z.append(d['latents'][:n].astype(np.float32)); E.append(d['align_estimate'])
Z, E, G = np.concatenate(Z), np.concatenate(E), np.array(G)
model, info = load_policy(path, 'cuda')
q = (torch.from_numpy(Z).cuda()-torch.tensor(info['z_mean']).cuda())/torch.tensor(info['z_std']).cuda()
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    p = torch.cat([model.sample(q[s:s+4096, None], 1, proprio=align_features(torch.from_numpy(E[s:s+4096]).cuda()),
                                noise=0)[:, 0].float() for s in range(0, len(q), 4096)])
p = (p.view(-1, 5, 25)*torch.tensor(info['action_std']).cuda().view(5, 25)
     + torch.tensor(info['action_mean']).cuda().view(5, 25)).sum(1)[:, 2].cpu().numpy()
out = {g: round(float(p[G == g].mean()), 3) for g in sorted(set(G))}
fails = [f'{g} {out[g]:+.2f} {op} {v:+.2f}' for g, (op, v) in {**LEAK, **(FINAL if final else {})}.items()
         if not (out[g] <= v if op == '<=' else out[g] >= v)]
print(json.dumps(dict(checkpoint=path, groups=out, fails=fails)))
sys.exit(1 if fails else 0)
