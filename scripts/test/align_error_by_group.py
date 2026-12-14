"""Alignment estimate vs truth on best.pt's closed-loop frames, by the r5 gate groups."""
import glob, sys
import numpy as np
sys.path.insert(0, '.')
from assignment.training.data.signals import stages, STAGES, lifted
RUN = 'outputs/diagnosis/gcp/student-align-10k-align'
rows = []
for f in sorted(glob.glob(f'{RUN}/episodes/*.npz')):
    d = np.load(f)
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    st = stages(truth); z = d['proprio'][:, 2]; rel = (z-z[0])*1000
    up = np.array([lifted(truth, t).any() for t in range(len(st))])
    n = len(d['align_estimate']); t = np.minimum(5*np.arange(n), len(st)-1)
    tr, es = d['align_truth'], d['align_estimate']
    for i, ti in enumerate(t):
        off = np.hypot(*tr[i, :2])*1000 if tr[i, 2] > 0 else np.inf
        eo = np.hypot(*es[i, :2])*1000 if es[i, 2] > 0 else np.inf
        err = np.hypot(*(es[i, :2]-tr[i, :2]))*1000 if tr[i, 2] > 0 and es[i, 2] > 0 else np.nan
        if st[ti] == 1 and not up[ti:ti+25].any(): g = 'touch off<30 no lift' if off < 30 else 'touch off>=30 no lift'
        elif st[ti]: g = STAGES[st[ti]]
        elif rel[ti] < -3: g = 'free h<-3 off<30' if off < 30 else 'free h<-3 off>=30'
        else:
            h = '-3..+20' if rel[ti] < 20 else '>=+20'
            g = f'free h{h} off' + ('<30' if off < 30 else '30-100' if off < 100 else '>=100')
        rows.append((g, off, eo, err, tr[i, 2] > 0, es[i, 2] > 0))
G = np.array([r[0] for r in rows]); off, eo, err = (np.array([r[k] for r in rows], float) for k in (1, 2, 3))
tv, ev = np.array([r[4] for r in rows]), np.array([r[5] for r in rows])
print(f"{'group':26s} {'n':>6s} {'valid t/e':>10s} {'err med':>8s} {'err p75':>8s} {'true med':>8s} {'est med':>8s} {'est<30':>7s}")
for g in sorted(set(G)):
    m = G == g; e = err[m]; e = e[~np.isnan(e)]
    o, q = off[m & tv], eo[m & ev]
    print(f"{g:26s} {m.sum():6d} {tv[m].mean():5.2f}/{ev[m].mean():4.2f} {np.median(e) if len(e) else np.nan:8.1f} "
          f"{np.percentile(e, 75) if len(e) else np.nan:8.1f} {np.median(o) if len(o) else np.nan:8.1f} "
          f"{np.median(q) if len(q) else np.nan:8.1f} {(eo[m] < 30).mean():7.2f}")
