"""Paired comparison of diagnose_failures.py runs that used the same scenes and sample seed.

  python scripts/test/compare_runs.py --baseline <run> --runs <run> [<run> ...]
  python scripts/test/compare_runs.py --baseline <run> --first-event drop     # switch_steps JSON for --variant switch
  python scripts/test/compare_runs.py --baseline <run> --runs <switch run> --switch-steps '<json>'

Only recorded quantities are used: max_placed, the final and verified counts, and the events of
assignment.training.data.signals.events. The longest interval without a grasp attempt is the longest
stretch between consecutive grasp_attempt events, counting episode start to the first attempt and the
last attempt to the end of the episode. Prints Markdown tables.
"""
import argparse
import json
from pathlib import Path

import numpy as np

EVENTS = ('grasp_attempt', 'lift', 'grasp_failure', 'drop', 'placement', 'collapse', 'regrasp')


def load(run):
    files = sorted((run/'episodes').glob('*.json'))
    if not files:
        raise FileNotFoundError(f'no episodes in {run}')
    return {r['scene_seed']: r for r in (json.loads(f.read_text()) for f in files)}


def attempts(r, start=0):
    return [e['step'] for e in r['events'] if e['event'] == 'grasp_attempt' and start <= e['step'] <= r['steps']]


def longest_idle(r):
    """(length, start, end) of the longest interval without a grasp attempt."""
    edges = [0]+attempts(r)+[r['steps']]
    i = int(np.argmax(np.diff(edges)))
    return edges[i+1]-edges[i], edges[i], edges[i+1]


def sign_counts(d):
    return f'{int((d > 0).sum())} / {int((d == 0).sum())} / {int((d < 0).sum())}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='*', default=[])
    p.add_argument('--first-event', default=None,
                   help='Print {scene seed: step of the first event of this kind in the baseline run} and exit')
    p.add_argument('--switch-steps', default=None,
                   help='switch_steps JSON of a --variant switch run: adds the comparison after the switch step')
    args = p.parse_args()
    base = load(args.baseline)
    if args.first_event:
        first = {}
        for s, r in base.items():
            steps = [e['step'] for e in r['events'] if e['event'] == args.first_event and e['step'] <= r['steps']]
            if steps:
                first[str(s)] = min(steps)
        print(json.dumps(first, separators=(',', ':')))
        return
    runs = {'baseline': base, **{run.name: load(run) for run in args.runs}}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    col = lambda rows, f: np.array([f(rows[s]) for s in seeds])  # noqa: E731
    base_peak, base_idle = col(base, lambda r: r['max_placed']), col(base, lambda r: longest_idle(r)[0])

    print(f'共同场景 {len(seeds)} 个\n')
    print('| 运行 | ≥1 | ≥2 | ≥3 | 4 | 平均峰值 | 平均终值 | 验证后平均 | 峰值差均值（− baseline） | 标准差 | 标准误 | 更好 / 相同 / 更差 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for name, rows in runs.items():
        peak = col(rows, lambda r: r['max_placed'])
        d = peak-base_peak
        paired = ('— | — | — | —' if name == 'baseline' else
                  f'{d.mean():+.2f} | {d.std(ddof=1):.2f} | {d.std(ddof=1)/np.sqrt(len(d)):.2f} | {sign_counts(d)}')
        print(f'| {name} | ' + ' | '.join(f'{(peak >= k).mean():.0%}' for k in range(1, 5)) +
              f" | {peak.mean():.2f} | {col(rows, lambda r: r['final_count']).mean():.2f} | "
              f"{col(rows, lambda r: r['verified_count']).mean():.2f} | {paired} |")

    print('\n| 运行 | 抓取尝试 | 抬起 | 抓取失败 | 掉落 | 放置 | 倒塌 | 重抓 | 最长无尝试区间中位数 | 区间比 baseline 短 / 相同 / 长 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for name, rows in runs.items():
        idle = col(rows, lambda r: longest_idle(r)[0])
        print(f'| {name} | ' + ' | '.join(f"{col(rows, lambda r: r['event_counts'].get(e, 0)).mean():.2f}" for e in EVENTS) +
              f" | {np.median(idle):.0f} | {'—' if name == 'baseline' else sign_counts(base_idle-idle)} |")

    print('\n每格：峰值 / 抓取尝试次数 / 最长无尝试区间（起–止）\n')
    print('| 场景 | ' + ' | '.join(runs) + ' |')
    print('|---|' + '---|'*len(runs))
    for s in seeds:
        cells = []
        for rows in runs.values():
            n, a, b = longest_idle(rows[s])
            cells.append(f"{rows[s]['max_placed']} / {len(attempts(rows[s]))} / {n}（{a}–{b}）")
        print(f'| {s} | ' + ' | '.join(cells) + ' |')

    if args.switch_steps:
        switch = {int(k): int(v) for k, v in json.loads(args.switch_steps).items()}
        for name, rows in list(runs.items())[1:]:
            same = [s for s in seeds if s not in switch]
            identical = sum(rows[s]['stage_steps'] == base[s]['stage_steps'] and rows[s]['events'] == base[s]['events']
                            for s in same)
            print(f'\n{name}：未切换的场景 {len(same)} 个，其中与 baseline 的放置时刻和事件完全相同的 {identical} 个\n')
            print('切换步之后的量，每格：baseline → 切换\n')
            print('| 场景 | 切换步 | 之后的抓取尝试次数 | 之后首次抓取尝试（步） | 之后的放置次数 | 峰值 | 终值 | 验证后 |')
            print('|---|---|---|---|---|---|---|---|')
            after = []
            for s in (s for s in seeds if s in switch):
                t, pair = switch[s], (base[s], rows[s])
                tries = [attempts(r, t) for r in pair]
                placed = [sum(e['event'] == 'placement' and t <= e['step'] <= r['steps'] for e in r['events']) for r in pair]
                after.append((len(tries[0]), len(tries[1]), placed[0], placed[1]))
                arrow = lambda a, b: f'{a} → {b}'  # noqa: E731
                print(f'| {s} | {t} | {arrow(len(tries[0]), len(tries[1]))} | '
                      f"{arrow(*(x[0] if x else '—' for x in tries))} | {arrow(*placed)} | "
                      f"{arrow(base[s]['max_placed'], rows[s]['max_placed'])} | "
                      f"{arrow(base[s]['final_count'], rows[s]['final_count'])} | "
                      f"{arrow(base[s]['verified_count'], rows[s]['verified_count'])} |")
            a = np.array(after)
            for label, d in (('抓取尝试次数', a[:, 1]-a[:, 0]), ('放置次数', a[:, 3]-a[:, 2])):
                print(f'\n切换后{label}的配对差（切换 − baseline），{len(d)} 个场景：均值 {d.mean():+.2f}，'
                      f'标准差 {d.std(ddof=1):.2f}，标准误 {d.std(ddof=1)/np.sqrt(len(d)):.2f}，'
                      f'更多 / 相同 / 更少 {sign_counts(d)}')


if __name__ == '__main__':
    main()
