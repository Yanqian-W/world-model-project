"""On the frames of a diagnose_failures.py run (the states one policy reached in closed loop), the first block each
policy predicts (zero noise, the recorded alignment estimate as input), grouped by hand stage (signals.stages) and,
for free-hand frames, whether the wrist is low; per group the mean wrist height change, horizontal movement and
finger change (sum over the block, raw units) of each policy."""
import glob, sys
import numpy as np, torch
sys.path.insert(0, '.')
from assignment.training.data.signals import stages, STAGES
from assignment.training.training.finetune_align import align_features
from assignment.training.training.policy import load_policy
run, policies = sys.argv[1], sys.argv[2:]
dev = 'cuda'
Z, E, G = [], [], []
for f in sorted(glob.glob(f'{run}/episodes/*.npz')):
    d = np.load(f)
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    st = stages(truth)
    z = d['proprio'][:, 2]; low = z < z[0]-.003
    n = len(d['align_estimate'])
    fr = np.arange(n); t = np.minimum(5*fr, len(st)-1)
    tr = d['align_truth']; off = np.where(tr[:, 2] > 0, np.hypot(tr[:, 0], tr[:, 1])*1000, np.inf)
    ob = np.array(['<30' if o < 30 else '30-100' if o < 100 else '>=100' for o in off])
    rel = (z-z[0])*1000
    hb = np.array(['<-3' if r < -3 else '-3..+20' if r < 20 else '>=+20' for r in rel])
    g = np.array([STAGES[s] + (f'/h{hb[ti]}/off{ob[i]}' if s == 0 else '') for i, (s, ti) in enumerate(zip(st[t], t))])
    Z.append(d['latents'][:n].astype(np.float32)); E.append(d['align_estimate']); G.append(g)
Z, E, G = np.concatenate(Z), np.concatenate(E), np.concatenate(G)
res = {}
for path in policies:
    model, info = load_policy(path, dev)
    zt = (torch.from_numpy(Z).to(dev)-torch.tensor(info['z_mean'], device=dev))/torch.tensor(info['z_std'], device=dev)
    prop = align_features(torch.from_numpy(E).to(dev))
    out = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for s in range(0, len(zt), 4096):
            out.append(model.sample(zt[s:s+4096, None], 1, proprio=prop[s:s+4096], noise=0)[:, 0].float())
    p = torch.cat(out).cpu().numpy().reshape(-1, 5, 25)*np.asarray(info['action_std']).reshape(5, 25)+np.asarray(info['action_mean']).reshape(5, 25)
    res[path] = p.sum(1)
print(f'frames {len(G)} of {run}')
base = res[policies[0]]
for g in sorted(set(G)):
    s = G == g
    line = f'{g:12s} {s.sum():6d}'
    for path in policies:
        p = res[path][s]
        line += f' | {path.split("/")[-2][:14]:14s} z {p[:, 2].mean():+.2f} xy {np.linalg.norm(p[:, :2], axis=1).mean():.2f} fing {p[:, 3:].sum(1).mean():+.2f}'
        if path != policies[0]:
            line += f' dz {np.abs(p[:, 2]-base[s][:, 2]).mean():.2f}'
    print(line)
