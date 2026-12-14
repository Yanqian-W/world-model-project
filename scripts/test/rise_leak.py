"""Fifth round: (1) the alignment input the rise states get in training (true offset + AlignNoise), against the
other low-hand kinds; (2) the latent nearest training student states of best.pt's touching frames (gate groups)."""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, '.')
from assignment.training.training.finetune_student import StudentLabelData, WRIST_Z
from assignment.training.training.finetune_align import AlignNoise
from assignment.training.data.signals import stages, lifted
ck = torch.load('outputs/train/best.pt', map_location='cpu', weights_only=False); info = ck['info']
# r5 rules without the init labels (they only relabel pressed / near / others; kinds of rise and descend unchanged)
d = StudentLabelData(['t1-stuck', 'b-stuck'], 'train', info, 16, 'cpu', 'dataset/variable-labels-self-collected',
                     'dataset/self-rollouts-self-collected', 'dataset/student-frames-self-collected', rise_rules=True,
                     height=True, drop_tower_contact=True, drop_rise_touch=True)
kind = np.empty(len(d.z), object)
for k, idx in d.kinds.items(): kind[idx.numpy()] = k
kind[kind == None] = 'other'
noise = AlignNoise('outputs/train/estimator-vit128', 'cpu')
gen = torch.Generator().manual_seed(0)
v = d.proprio
true_mm = torch.where(v[:, 2] > 0, torch.hypot(v[:, 0], v[:, 1])*1000, torch.tensor(float('inf'))).numpy()
lt = []
for _ in range(20):
    n = noise(v, gen); lt.append(((n[:, 2] > 0) & (torch.hypot(n[:, 0], n[:, 1])*1000 < 30)).numpy())
lt = np.stack(lt).mean(0)                  # per state: probability the input says < 30 mm
raw = (d.actions*d.a_std+d.a_mean).view(-1, 5, 25)[:, :, WRIST_Z].sum(1).numpy()
print('(1) per kind: states, true<30 share, input<30 share, label height (all / input<30-weighted)')
for k in ['rise', 'descend_off', 'descend_on', 'high', 'near', 'lift', 'lower', 'pressed', 'other']:
    m = kind == k
    if not m.any(): continue
    w = lt[m]
    print(f'  {k:12s} {m.sum():6d} {np.mean(true_mm[m] < 30):6.2f} {w.mean():6.2f} {raw[m].mean():+7.2f} '
          f'{(raw[m]*w).sum()/max(w.sum(), 1e-9):+7.2f}')
low_in = np.isin(kind, ['rise', 'descend_off', 'descend_on'])
w = lt*low_in
print('  low-hand states whose input says <30 mm: share that are rise %.2f; mean label height %+.2f' %
      ((w*(kind == 'rise')).sum()/w.sum(), (raw*w).sum()/w.sum()))
r = kind == 'rise'
print('  rise true offset quantiles (mm):', np.percentile(true_mm[r][np.isfinite(true_mm[r])], [10, 25, 50, 75]).round(1))
# (2) nearest training states of the gate's touch frames
RUN = 'outputs/diagnosis/gcp/student-align-10k-align'
Z, G = [], []
for f in sorted(glob.glob(f'{RUN}/episodes/*.npz')):
    e = np.load(f); truth = {k[6:]: e[k] for k in e.files if k.startswith('truth_')}
    st = stages(truth); up = np.array([lifted(truth, t).any() for t in range(len(st))])
    n = len(e['align_estimate']); t = np.minimum(5*np.arange(n), len(st)-1); tr = e['align_truth']
    off = np.where(tr[:, 2] > 0, np.hypot(tr[:, 0], tr[:, 1])*1000, np.inf)
    for i, ti in enumerate(t):
        if st[ti] == 1 and not up[ti:ti+25].any():
            Z.append(e['latents'][i].astype(np.float32)); G.append('<30' if off[i] < 30 else '>=30')
Z, G = torch.from_numpy(np.stack(Z)), np.array(G)
zm, zs = torch.tensor(info['z_mean']), torch.tensor(info['z_std'])
q, base = ((Z-zm)/zs).flatten(1), ((d.z-zm)/zs).flatten(1)
nn = torch.cat([torch.cdist(q[s:s+256], base).topk(16, largest=False).indices for s in range(0, len(q), 256)]).numpy()
print('(2) touching frames not lifting: kinds of the 16 nearest training student states, and their label height')
for g in ['<30', '>=30']:
    idx = nn[G == g].ravel(); ks, c = np.unique(kind[idx], return_counts=True)
    print(f'  touch off{g} ({(G == g).sum()} frames):', {k: round(x/len(idx), 2) for k, x in zip(ks, c)},
          'label height of rise neighbours %+.2f, their input<30 share %.2f' % (raw[idx][kind[idx] == 'rise'].mean(), lt[idx][kind[idx] == 'rise'].mean()))
