"""Figures of the report, from the evaluation reports in results/ and the videos in results/videos/.

  python report/make_figures.py      (repository root, after source scripts/gcp/env.sh)
"""
import glob
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

OUT = Path('report/figures')
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})


def episodes(run):
    out = {}
    for f in glob.glob(f'results/{run}/*.json'):
        r = json.load(open(f))
        for e in r['episodes']:
            out[(r['sample_seed'], e['scene_seed'])] = e
    if not out:
        raise ValueError(f'no reports in results/{run}')
    return out


def mean(run, key='max_placed'):
    return float(np.mean([e[key] for e in episodes(run).values()]))


def paired(a, b):
    x, y = episodes(a), episodes(b)
    d = np.array([y[k]['max_placed']-x[k]['max_placed'] for k in sorted(x)])
    return d.mean(), d.std(ddof=1)/np.sqrt(len(d))


def stills():
    """Front-camera panels of the three rows of video 1 at step 1500."""
    frame = OUT/'_frame.png'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'results/videos/01-baseline-vs-best.mp4', '-vf',
                    "select='eq(n\\,300)'", '-frames:v', '1', str(frame)], check=True)
    img = Image.open(frame)
    rows = [img.crop((0, 366*i+46, 320, 366*i+366)) for i in range(3)]
    strip = Image.new('RGB', (3*320+2*8, 320), 'white')
    for i, r in enumerate(rows):
        strip.paste(r, (i*328, 0))
    strip.save(OUT/'stills.png')
    frame.unlink()


def stages():
    chain = [('Baseline policy, sampling noise 1', 'n100/baseline'),
             ('+ zero sampling noise', 'n100/baseline-noise0'),
             ('+ demonstration fine-tuning', 'n100/ft-slot-10k-noise0'),
             ('+ offset input', 'n100/align-vit128-10k-noise0'),
             ('+ student-state labels', 'n100/student-align-10k-noise0'),
             ('+ stall rule', 'n100/student-align-10k-stuck200-noise0'),
             ('+ finger reset (final system)', 'n100/servo-nocorrect-open-stuck200-noise0')]
    full = 'n100/servo-nocorrect-open-stuck200-noise0'
    ablate = [('Final system', full), ('without the stall rule', 'n100/final-no-stall-rule'),
              ('without finger reset', 'n100/student-align-10k-stuck200-noise0'),
              ('without student-state labels', 'n100/final-nostudent')]
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.3), gridspec_kw=dict(height_ratios=[7, 4], hspace=.55))
    for ax, items, title, base in ((axes[0], chain, '(a) Adding one change at a time', None),
                                   (axes[1], ablate, '(b) Removing one change from the final system', full)):
        y = np.arange(len(items))[::-1]
        values = [mean(run) for _, run in items]
        ax.barh(y, values, height=.62, color=BLUE, edgecolor='white', linewidth=1)
        for i, ((label, run), v) in enumerate(zip(items, values)):
            if base is None and i == 0 or base is not None and run == base:
                note = f'{v:.2f}'
            else:
                d, se = paired(items[i-1][1] if base is None else base, run)
                note = f'{v:.2f}   ({d:+.2f} ± {se:.2f}{"" if abs(d) > 2*se else ", n.s."})'
            ax.text(v+.04, y[i], note, va='center', fontsize=7.5, color=INK)
        ax.set_yticks(y, [label for label, _ in items])
        ax.set_xlim(0, 4)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.xaxis.grid(True, color=GRID, linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.set_title(title, loc='left', fontsize=8, color=INK)
    axes[1].set_xlabel('Mean boxes (peak stack), 100 validation scenes, seed 0')
    fig.savefig(OUT/'stages.pdf', bbox_inches='tight')
    plt.close(fig)


def compute():
    points = [('Baseline policy', 'n100/baseline', BLUE, (0, -12)),
              ('+ baseline planner', 'n100/final-baseline-planner', ORANGE, (-4, 6)),
              ('Demonstration-tuned\npolicy, noise 1', 'n100/final-demo-tuned-noise1', BLUE, (0, -20)),
              ('+ baseline planner\n(new subgoal images)', 'n100/final-demo-tuned-planner-slotgoals', ORANGE, (-4, 6)),
              ('Final system', 'n100/servo-nocorrect-open-stuck200-noise0', BLUE, (4, 3)),
              ('+ readout-head scoring', 'n100/final-wmselect16', ORANGE, (5, -10))]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    xy = {}
    for label, run, color, off in points:
        x, y = mean(run, 'agent_s'), mean(run)
        xy[run] = (x, y)
        ax.scatter(x, y, s=28, color=color, edgecolor='white', linewidth=1.2, zorder=3)
        ax.annotate(label, (x, y), xytext=off, textcoords='offset points', fontsize=6.5, color=INK,
                    ha='right' if off[0] < 0 else ('center' if off[0] == 0 else 'left'))
    for a, b in (('n100/baseline', 'n100/final-baseline-planner'), ('n100/final-demo-tuned-noise1', 'n100/final-demo-tuned-planner-slotgoals'),
                 ('n100/servo-nocorrect-open-stuck200-noise0', 'n100/final-wmselect16')):
        ax.annotate('', xy=xy[b], xytext=xy[a], arrowprops=dict(arrowstyle='->', color=MUTED, lw=.8, shrinkA=4, shrinkB=4))
    ax.scatter([], [], s=28, color=BLUE, label='no world-model ranking')
    ax.scatter([], [], s=28, color=ORANGE, label='world-model ranking')
    ax.legend(frameon=False, fontsize=6.5, loc='lower right', markerscale=.8)
    ax.set_xlim(0, 160)
    ax.set_ylim(.8, 3.4)
    ax.set_xlabel('Mean agent time per episode (s), one NVIDIA L4')
    ax.set_ylabel('Mean boxes (peak stack)')
    ax.grid(True, color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT/'compute.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    stills()
    stages()
    compute()
