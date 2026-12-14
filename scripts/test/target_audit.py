"""What a training configuration would teach on the states a policy reaches in closed loop, before training.

Query states: the frames of a diagnose_failures.py run (latent, recorded alignment estimate), grouped by hand stage and,
for a free hand, the wrist height against its reset height and the true offset to the nearest box. For each, the K
nearest student training states (StudentLabelData with the configuration's rules) and the K nearest demonstration
frames in normalized-latent space; the student target is the mean label over neighbours whose loss includes that
column (height, horizontal); also the distance to the nearest student state and demonstration frame. Compared with
the starting policy's own block on the same frame."""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '.')
from assignment.training.data.signals import stages, STAGES
from assignment.training.training.finetune_align import align_features
from assignment.training.training.finetune_student import StudentLabelData, init_blocks, WRIST_Z
from assignment.training.training.policy import load_policy
p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--init', default='outputs/train/best.pt')
p.add_argument('--rules', required=True, help='JSON of StudentLabelData rules (init_policy added when needed)')
p.add_argument('--k', type=int, default=16)
p.add_argument('--groups', default='')
a = p.parse_args()
dev = 'cuda'
ckpt = torch.load(a.init, map_location=dev, weights_only=False)
info = ckpt['info']
model, _ = load_policy(a.init, dev)
rules = json.loads(a.rules)
if rules.get('init_pressed') or rules.get('init_near') or rules.get('init_others'):
    rules['init_policy'] = init_blocks(ckpt, info, dev)
stu = StudentLabelData(['t1-stuck', 'b-stuck'], 'train', info, 16, dev, 'dataset/variable-labels-self-collected',
                       'dataset/self-rollouts-self-collected', 'dataset/student-frames-self-collected', **rules)
s_z = (stu.z-stu.z_mean)/stu.z_std
s_act = (stu.actions*stu.a_std+stu.a_mean).view(len(s_z), 5, 25).sum(1)
s_dims = stu.dims.view(len(s_z), 5, 25)[:, 0]
# demonstrations (train, 4 placed), every 4th frame
dz, dl = [], []
for f in sorted(glob.glob('dataset/script-demos-slot-self-collected/train/episodes/*.npz')):
    with np.load(f, allow_pickle=True) as d:
        if json.loads(str(d['meta']))['max_placed'] < 4: continue
        dz.append(d['latents'][::4].astype(np.float32)); dl.append(d['clean'][::4].sum(1))
d_z = (torch.from_numpy(np.concatenate(dz)).to(dev)-stu.z_mean)/stu.z_std
d_act = torch.from_numpy(np.concatenate(dl)).to(dev)
# query frames
Z, E, G = [], [], []
for f in sorted(glob.glob(f'{a.run}/episodes/*.npz')):
    d = np.load(f)
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    st = stages(truth); z = d['proprio'][:, 2]
    n = len(d['align_estimate']); t = np.minimum(5*np.arange(n), len(st)-1)
    tr = d['align_truth']; off = np.where(tr[:, 2] > 0, np.hypot(tr[:, 0], tr[:, 1])*1000, np.inf)
    rel = (z-z[0])*1000
    for i, ti in enumerate(t):
        s = st[ti]
        if s == 0:
            h = '<-3' if rel[ti] < -3 else '-3..+20' if rel[ti] < 20 else '>=+20'
            o = '<30' if off[i] < 30 else '30-100' if off[i] < 100 else '>=100'
            G.append(f'free h{h} off{o}')
        else:
            G.append(STAGES[s])
    Z.append(d['latents'][:n].astype(np.float32)); E.append(d['align_estimate'])
Z, E, G = np.concatenate(Z), np.concatenate(E), np.array(G)
q = (torch.from_numpy(Z).to(dev)-stu.z_mean)/stu.z_std
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    own = torch.cat([model.sample(q[s:s+4096, None], 1, proprio=align_features(torch.from_numpy(E[s:s+4096]).to(dev)),
                                  noise=0)[:, 0].float() for s in range(0, len(q), 4096)])
own = (own.view(-1, 5, 25)*torch.tensor(info['action_std'], device=dev).view(5, 25)
       + torch.tensor(info['action_mean'], device=dev).view(5, 25)).sum(1)

def knn(ref, x):
    dist, idx = [], []
    for s in range(0, len(x), 2048):
        dd = torch.cdist(x[s:s+2048], ref)
        v, i = dd.topk(a.k, largest=False)
        dist.append(v); idx.append(i)
    return torch.cat(dist), torch.cat(idx)
sd, si = knn(s_z, q)
dd, di = knn(d_z, q)
s_zmask = s_dims[si][:, :, WRIST_Z]
s_ztarget = (s_act[si][:, :, 2]*s_zmask).sum(1)/s_zmask.sum(1).clamp(min=1)
s_zshare = s_zmask.mean(1)
d_ztarget = d_act[di][:, :, 2].mean(1)
print(f'rules {a.rules}\nstudent states {len(s_z)}, demo frames {len(d_z)}, query frames {len(q)}')
print(f"{'group':26s} {'n':>5} {'own z':>6} {'stud z':>6} {'z in loss':>9} {'demo z':>6} {'d stud':>6} {'d demo':>6}")
kind_of = np.empty(len(s_z), object)
for k, idx in stu.kinds.items():
    kind_of[idx.cpu().numpy()] = k
kind_of[kind_of == None] = 'descend_high'
si_np = si.cpu().numpy(); sz_np = s_act[:, 2].cpu().numpy()
for g in [x for x in a.groups.split(',') if x]:
    m = G == g
    ks = kind_of[si_np[m]].ravel(); zs = sz_np[si_np[m]].ravel()
    print(f'-- {g}: student neighbours by kind (share, mean height label)')
    off = (torch.hypot(stu.proprio[:, 0], stu.proprio[:, 1])*1000).cpu().numpy()[si_np[m]].ravel()
    r = ks == 'rise'
    print(f'   rise neighbours: offset 30-50 mm {np.mean(off[r] < 50)*100:.0f}%, 50-100 mm {np.mean((off[r] >= 50) & (off[r] < 100))*100:.0f}%, >=100 mm {np.mean(off[r] >= 100)*100:.0f}%')
    print(f'   target without rise neighbours {zs[~r].mean():+.2f}; without rise neighbours under 50 mm {zs[~(r & (off < 50))].mean():+.2f}')
    for k in sorted(set(ks), key=lambda k: -(ks == k).sum()):
        print(f'   {k:12s} {np.mean(ks == k)*100:5.1f}%  {zs[ks == k].mean():+.2f}')
for g in sorted(set(G)):
    m = torch.from_numpy(G == g).to(dev)
    print(f"{g:26s} {int(m.sum()):5d} {own[m, 2].mean():+6.2f} {s_ztarget[m].mean():+6.2f} {s_zshare[m].mean()*100:8.0f}% "
          f"{d_ztarget[m].mean():+6.2f} {sd[m, 0].mean():6.1f} {dd[m, 0].mean():6.1f}")
