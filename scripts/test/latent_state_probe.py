"""Probe: what of the simulator state can be read from the latent of one frame?

A small MLP (--width 0: a linear probe) is fitted from the frame latent (z-scored with the policy's statistics) to
quantities taken from the simulator rows that collect_dagger.py records, and evaluated on episodes of other scenes:

  wrist      wrist position (x, y, z), from the proprioception of the frame
  offset     horizontal vector from the wrist to the scripted controller's grasp pose of the nearest remaining
             box (remaining: neither in the structure in the goal zone, signals.structure, nor on the ground)
  box        the same grasp pose in world coordinates, i.e. offset + wrist: the error that would be left of
             `offset` if the wrist position were known exactly
  nearest    as offset, but to the nearest of all four boxes. It needs only the box poses, so it also exists for
             the scripted demonstrations of collect_script.py (--demos): with them the probe sees ten times as
             many scenes, each with its own box layout. Before a grasp it is the same box as in `offset`
  holding    a box is held off the table (signals.row_lifted)
  placed     the placed count (0-4)

Position errors are Euclidean, in mm; 'mean' predicts the training mean. `offset` is also given by the true
distance and for frames with the wrist below its reset height (where the hand is on its way to a grasp), because
a grasp needs it to a few mm: the scripted controller closes within 6 mm of the grasp pose.

Models are selected on --select-episodes training episodes held back from the fit. The per-frame targets are
cached next to --out. With --demos, `nearest` is fitted twice, without and with the demonstrations, and reported
on the same frames of --val-data both times.

  python scripts/test/latent_state_probe.py --data dataset/dagger-self-collected/round1/train \
      --val-data dataset/dagger-self-collected/round1/val --policy outputs/train/ft-script/policy.pt \
      --out outputs/diagnosis/pod/latent-state-probe/round1.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from torch import nn

BINS_MM = (0, 10, 30, 60, 150, 1000)


def targets(path):
    """Per frame of one episode: latent, wrist (3), offset (2), box (2), holding, placed, flags."""
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.collect_dagger import STUDENT
    from assignment.training.data.scripted import box_grasps, reset_height
    from assignment.training.data.signals import row_lifted, structure
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as d:
        meta = json.loads(str(d['meta']))
        z, proprio, source, placed = d['latents'], d['proprio'], d['source'], d['placed']
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    seed = meta['scene_seed']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    grasps, low_below, goal, half = box_grasps(env.env, seed), reset_height(env.env)-.003, env.goal, env.half
    env.close()
    n = len(z)
    out = dict(z=z, wrist=proprio[:, :3].astype(np.float32), offset=np.full((n, 2), np.nan, np.float32),
               box=np.full((n, 2), np.nan, np.float32), holding=np.zeros(n, bool), placed=np.zeros(n, np.int64),
               low=proprio[:, 2] < low_below, student=source[::STRIDE][:n] == STUDENT,
               nearest=nearest(truth['object_pose'][::STRIDE][:n], proprio, grasps))
    for f in range(n):
        s = f*STRIDE
        row = {k: v[s] for k, v in truth.items()}
        members = structure(row, goal, half)[0]
        out['holding'][f] = row_lifted(row).any()
        out['placed'][f] = placed[s-1] if s else 0
        pose = {b: row['object_pose'][b, :2]-grasps[b][0][:2] for b in grasps
                if not members[b] and row['object_ground_contacts'][b] == 0}
        if pose:
            box = min(pose, key=lambda b: np.linalg.norm(pose[b]-out['wrist'][f, :2]))
            out['box'][f], out['offset'][f] = pose[box], pose[box]-out['wrist'][f, :2]
    return out


def nearest(pose, proprio, grasps):
    """(frames, 2) horizontal vector from the wrist to the grasp pose of the nearest of all boxes."""
    grasp = np.stack([pose[:, b, :2]-grasps[b][0][:2] for b in sorted(grasps)], 1)          # (frames, boxes, 2)
    offset = grasp-proprio[:, None, :2]
    return offset[np.arange(len(offset)), np.linalg.norm(offset, axis=2).argmin(1)].astype(np.float32)


def demo_targets(path):
    """Per frame of one episode of collect_script.py: latent and `nearest`."""
    from assignment.training.data.scripted import box_grasps
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    with np.load(path) as d:
        seed = json.loads(str(d['meta']))['scene_seed']
        z, proprio, pose = d['latents'], d['proprio'], d['object_pose']
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    grasps = box_grasps(env.env, seed)
    env.close()
    return dict(z=z, nearest=nearest(pose, proprio, grasps))


def build(root, cache, workers, per_episode=targets):
    """Targets of all episodes of a directory; a list with one dict per episode."""
    if cache.exists():
        with np.load(cache, allow_pickle=True) as f:
            return list(f['episodes'])
    files = sorted(Path(root).glob('episodes/*.npz'))
    if not files:
        raise FileNotFoundError(f'no episodes in {root}')
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as pool:
        episodes = list(pool.map(per_episode, [str(f) for f in files], chunksize=8))
    np.savez_compressed(cache, episodes=np.array(episodes, dtype=object))
    return episodes


def fit(x, y, xs, ys, seed, steps, classes, width):
    """Probe from x to y (regression on z-scored targets, or classification into `classes`): one linear layer for
    width 0, otherwise an MLP with three hidden layers. The state with the lowest loss on the selection set
    (xs, ys) is kept."""
    torch.manual_seed(seed)
    out = classes or y.shape[1]
    layers = [nn.Linear(x.shape[1], out)] if width == 0 else [
        nn.Linear(x.shape[1], width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
        nn.Linear(width, width), nn.GELU(), nn.Linear(width, out)]
    model = nn.Sequential(*layers).cuda()
    loss_of = (lambda p, t: nn.functional.cross_entropy(p, t)) if classes else (lambda p, t: (p-t).square().mean())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator('cuda').manual_seed(seed)
    best, state = np.inf, None
    for step in range(1, steps+1):
        i = torch.randint(len(x), (2048,), device='cuda', generator=gen)
        loss = loss_of(model(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            with torch.no_grad():
                err = float(loss_of(model(xs), ys))
            if err < best:
                best, state = err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='Episodes of collect_dagger.py to fit on')
    p.add_argument('--val-data', type=Path, required=True, help='Episodes of other scenes to report on')
    p.add_argument('--policy', type=Path, required=True, help='Policy checkpoint whose latent statistics are used')
    p.add_argument('--demos', type=Path, default=None, help='Demonstrations of collect_script.py to add to the fit of `nearest`')
    p.add_argument('--select-episodes', type=int, default=30)
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--width', type=int, default=1024, help='Hidden width of the MLP probe; 0 for a linear probe')
    p.add_argument('--cache', type=Path, default=None, help='Prefix of the cached targets; default: --out without its suffix')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    info = torch.load(args.policy, map_location='cpu', weights_only=False)['info']
    z_mean, z_std = (np.asarray(info[k], np.float32) for k in ('z_mean', 'z_std'))
    cache = args.out.with_suffix('') if args.cache is None else args.cache
    train = build(args.data, cache.with_name(cache.name+'-fit.npz'), args.workers)
    test = build(args.val_data, cache.with_name(cache.name+'-report.npz'), args.workers)
    cat = lambda part, key: np.concatenate([e[key] for e in part])
    parts = dict(fit=train[:-args.select_episodes], select=train[-args.select_episodes:], report=test)
    x = {k: torch.from_numpy((cat(v, 'z').astype(np.float32)-z_mean)/z_std).cuda() for k, v in parts.items()}
    res, pred = {}, {}
    for name in ('wrist', 'offset', 'box'):                             # positions, in m
        y = {k: cat(v, name) for k, v in parts.items()}
        ok = {k: ~np.isnan(v).any(1) for k, v in y.items()}
        mean, std = y['fit'][ok['fit']].mean(0), y['fit'][ok['fit']].std(0)
        t = {k: torch.from_numpy((y[k][ok[k]]-mean)/std).cuda() for k in y}
        outs = []
        for seed in range(args.seeds):
            model = fit(x['fit'][ok['fit']], t['fit'], x['select'][ok['select']], t['select'], seed, args.steps, 0, args.width)
            with torch.no_grad():
                outs.append(model(x['report'][ok['report']]).cpu().numpy()*std+mean)
        err = np.linalg.norm(np.mean(outs, 0)-y['report'][ok['report']], axis=1)*1e3
        base = np.linalg.norm(mean-y['report'][ok['report']], axis=1)*1e3
        pred[name] = (ok['report'], err)
        res[name] = dict(frames=int(ok['report'].sum()), median_mm=float(np.median(err)), mean_mm=float(err.mean()),
                         p90_mm=float(np.percentile(err, 90)), mean_predictor_median_mm=float(np.median(base)))
    for name, classes in (('holding', 2), ('placed', 5)):
        y = {k: cat(v, name).astype(np.int64) for k, v in parts.items()}
        t = {k: torch.from_numpy(v).cuda() for k, v in y.items()}
        votes = []
        for seed in range(args.seeds):
            model = fit(x['fit'], t['fit'], x['select'], t['select'], seed, args.steps, classes, args.width)
            with torch.no_grad():
                votes.append(model(x['report']).softmax(1).cpu().numpy())
        guess = np.mean(votes, 0).argmax(1)
        res[name] = dict(frames=len(guess), accuracy=float((guess == y['report']).mean()),
                         majority=float(np.bincount(y['report']).max()/len(guess)),
                         recall={int(c): float((guess[y['report'] == c] == c).mean()) for c in np.unique(y['report'])})
    ok, err = pred['offset']
    dist = np.linalg.norm(cat(test, 'offset')[ok], axis=1)*1e3
    low, student = cat(test, 'low')[ok], cat(test, 'student')[ok]
    res['offset_by_distance'] = []
    for label, sel in (('all frames', np.ones(len(err), bool)), ('student in control, wrist below the reset height', low & student)):
        for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
            s = sel & (dist >= lo) & (dist < hi)
            if s.sum() >= 20:
                res['offset_by_distance'].append(dict(frames_of=label, lo=lo, hi=hi, frames=int(s.sum()), median_mm=float(np.median(err[s])),
                                                      p90_mm=float(np.percentile(err[s], 90)), within_6mm=float((err[s] < 6).mean()),
                                                      within_10mm=float((err[s] < 10).mean())))
    # `nearest`: fitted on the rollouts alone and, with --demos, on the rollouts and the demonstrations
    y = {k: cat(v, 'nearest') for k, v in parts.items()}
    true = np.linalg.norm(y['report'], axis=1)*1e3
    low, student = cat(test, 'low'), cat(test, 'student')
    fits = {'rollouts': (x['fit'], y['fit'])}
    if args.demos is not None:
        demos = build(args.demos, cache.with_name(cache.name+'-demos.npz'), args.workers, demo_targets)
        xd = torch.from_numpy((cat(demos, 'z').astype(np.float32)-z_mean)/z_std).cuda()
        fits['rollouts + demonstrations'] = (torch.cat([x['fit'], xd]), np.concatenate([y['fit'], cat(demos, 'nearest')]))
        res['demo_frames'], res['demo_episodes'] = len(xd), len(demos)
    res['nearest'] = []
    for label, (xf, yf) in fits.items():
        mean, std = yf.mean(0), yf.std(0)
        outs = []
        for seed in range(args.seeds):
            model = fit(xf, torch.from_numpy((yf-mean)/std).cuda(), x['select'],
                        torch.from_numpy((y['select']-mean)/std).cuda(), seed, args.steps*(1 if label == 'rollouts' else 3), 0, args.width)
            with torch.no_grad():
                outs.append(model(x['report']).cpu().numpy()*std+mean)
        err = np.linalg.norm(np.mean(outs, 0)-y['report'], axis=1)*1e3
        for rows, sel in (('all frames', np.ones(len(err), bool)), ('student in control, wrist below the reset height', low & student)):
            for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
                s = sel & (true >= lo) & (true < hi)
                if s.sum() >= 20:
                    res['nearest'].append(dict(fit=label, fit_frames=len(xf), frames_of=rows, lo=lo, hi=hi, frames=int(s.sum()),
                                               median_mm=float(np.median(err[s])), p90_mm=float(np.percentile(err[s], 90)),
                                               within_6mm=float((err[s] < 6).mean()), within_10mm=float((err[s] < 10).mean())))
    args.out.write_text(json.dumps(dict(data=str(args.data), val_data=str(args.val_data), fit_frames=len(x['fit']),
                                        report_frames=len(x['report']), seeds=args.seeds, width=args.width, **res), indent=1))
    print(f"fit on {len(x['fit'])} frames, reported on {len(x['report'])} frames of other scenes\n")
    print('| 量 | 帧数 | 误差中位数（mm） | 平均（mm） | 90% 分位（mm） | 只猜训练集平均时的中位数（mm） |')
    print('|---|---|---|---|---|---|')
    for name, text in (('wrist', '腕部位置'), ('offset', '腕部到最近剩余箱子抓取位置的水平偏移'), ('box', '该抓取位置的绝对坐标')):
        r = res[name]
        print(f"| {text} | {r['frames']} | {r['median_mm']:.1f} | {r['mean_mm']:.1f} | {r['p90_mm']:.1f} | {r['mean_predictor_median_mm']:.0f} |")
    print('\n| 水平偏移的误差，按真实距离 | 帧 | 帧数 | 误差中位数（mm） | 90% 分位（mm） | 误差 < 6 mm | 误差 < 10 mm |')
    print('|---|---|---|---|---|---|---|')
    for r in res['offset_by_distance']:
        print(f"| {r['lo']}–{r['hi']} mm | {'全部' if r['frames_of'] == 'all frames' else '学生控制且手低于复位高度'} | {r['frames']} | "
              f"{r['median_mm']:.1f} | {r['p90_mm']:.1f} | {100*r['within_6mm']:.0f}% | {100*r['within_10mm']:.0f}% |")
    print('\n| 到最近箱子（四个里）的水平偏移的误差，按真实距离 | 拟合用的数据 | 帧 | 帧数 | 误差中位数（mm） | 90% 分位（mm） | 误差 < 6 mm | 误差 < 10 mm |')
    print('|---|---|---|---|---|---|---|---|')
    for r in res['nearest']:
        print(f"| {r['lo']}–{r['hi']} mm | {'只有闭环运行' if r['fit'] == 'rollouts' else '闭环运行 + 示范'}（{r['fit_frames']} 帧） | "
              f"{'全部' if r['frames_of'] == 'all frames' else '学生控制且手低于复位高度'} | {r['frames']} | "
              f"{r['median_mm']:.1f} | {r['p90_mm']:.1f} | {100*r['within_6mm']:.0f}% | {100*r['within_10mm']:.0f}% |")
    print('\n| 量 | 帧数 | 准确率 | 只猜最多的一类 | 各类的召回率 |')
    print('|---|---|---|---|---|')
    for name, text in (('holding', '手里有没有箱子'), ('placed', '已放置数')):
        r = res[name]
        print(f"| {text} | {r['frames']} | {100*r['accuracy']:.1f}% | {100*r['majority']:.1f}% | "
              + ', '.join(f'{c}: {100*v:.0f}%' for c, v in r['recall'].items())+' |')


if __name__ == '__main__':
    main()
