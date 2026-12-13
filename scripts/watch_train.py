"""Wait on a training run and exit, printing why, when: the driver process has ended, a logged loss is not finite,
the evaluation at --until-step has been logged, or train-log.jsonl has not grown for --stall minutes.

  python scripts/watch_train.py outputs/train/<name>/train-log.jsonl <driver pid> --until-step 2500 --stall 10
"""
import argparse
import json
import math
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('log', type=Path)
    p.add_argument('pid', type=int)
    p.add_argument('--until-step', type=int, required=True)
    p.add_argument('--stall', type=float, default=10, help='Minutes without a new line')
    args = p.parse_args()
    last_size, last_change = -1, time.time()
    while True:
        try:
            os.kill(args.pid, 0)
        except ProcessLookupError:
            print('driver ended')
            return
        if args.log.exists() and args.log.stat().st_size != last_size:
            last_size, last_change = args.log.stat().st_size, time.time()
            rows = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
            bad = [r for r in rows if 'loss' in r and not math.isfinite(r['loss'])]
            if bad:
                print('non-finite loss at step', bad[0]['step'])
                return
            done = [r for r in rows if 'eval' in r and r['step'] >= args.until_step]
            if done:
                r = done[0]
                print('eval at step', r['step'], 'val', r['eval']['val_loss'], 'train', r['eval_train']['val_loss'])
                return
        if time.time()-last_change > args.stall*60:
            print(f'log unchanged for {args.stall} min')
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
