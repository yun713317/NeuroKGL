"""Offline synthetic smoke test or authorized local five-fold evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from neurokgl.model import FIELDS, ROI, evaluate


def synthetic():
    rng = np.random.default_rng(2026)
    n = 90
    frame = pd.DataFrame(rng.integers(0, 4, (n, len(FIELDS))), columns=FIELDS)
    frame['his_HYPERTEN'] %= 2
    frame['fold'] = np.repeat(np.arange(1, 6), n//5)
    frame['label'] = np.arange(n) % 3
    frame['group'] = np.arange(n) % 2
    frame[ROI] = rng.random((n, 7))
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true')
    source.add_argument('--input', type=Path, help='Authorized local training CSV')
    parser.add_argument('--checkpoint', type=Path, help='Local TabICLv2 weights')
    parser.add_argument('--seed', type=int, default=11)
    args = parser.parse_args()
    if args.demo:
        if args.checkpoint:
            parser.error('Demo uses the adjacent heads alone.')
        scores = evaluate(synthetic())
        if not all(np.isfinite(list(row.values())).all() for row in scores.values()):
            raise ValueError('Non-finite output')
        print(f'Synthetic smoke test passed for {len(scores)} heads and five folds. No study scores.')
    else:
        if not args.checkpoint or not args.checkpoint.is_file():
            parser.error('Full evaluation requires --checkpoint pointing to local TabICLv2 weights')
        scores = evaluate(pd.read_csv(args.input), args.seed, args.checkpoint)
        print(json.dumps({'seed': args.seed, 'aggregate_metrics': scores}, indent=2))
