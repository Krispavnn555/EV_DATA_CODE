"""Compare the matched ACN inputs and combine them with the arrival baselines."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from run_analysis import SEED, conformal_evaluate, evaluate_once, load_acn, sha256, summarize_repeats


def compute(item):
    summary, kind, definition = item
    data = load_acn(summary)
    print(f'Fitting {kind} {definition}', flush=True)
    if kind == 'interval':
        return kind, conformal_evaluate(data, 'arrival_context', definition, SEED)
    tier, model, matched = definition
    return kind, evaluate_once(data, tier, 'chronological', model, SEED,
                               keep_predictions=True, matched_five_min=matched)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--acn-summary', type=Path, required=True)
    parser.add_argument('--point-results-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    target = args.output_dir
    target.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.acn_summary)
    point_run = args.point_results_dir
    tasks = [
        (args.acn_summary, 'early_matched', (tier, 'ExtraTrees', True))
        for tier in ('arrival_context', 'early_5min')
    ] + [(args.acn_summary, 'interval', protocol) for protocol in ['chronological', 'unseen_station']]
    matched, intervals, coverage = [], [], []
    predictions = [pd.read_csv(point_run / 'chronological_predictions.csv')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind, (metrics, cases) in pool.map(compute, tasks):
            if kind == 'interval':
                coverage.append(metrics)
                intervals.append(cases)
            else:
                cases['tier'] = metrics['tier']
                predictions.append(cases)
                matched.append(metrics)
    point = pd.read_csv(point_run / 'model_protocol_results.csv')
    if set(point['dataset']) != {'ACN-Static'}:
        raise ValueError('Use the arrival-baseline run for the ACN cohort')
    tier = pd.DataFrame(matched)
    point.to_csv(target / 'model_protocol_results.csv', index=False)
    tier.to_csv(target / 'decision_time_results.csv', index=False)
    summarize_repeats(point).to_csv(target / 'model_protocol_summary.csv', index=False)
    summarize_repeats(tier).to_csv(target / 'decision_time_summary.csv', index=False)
    pd.concat(coverage, ignore_index=True).to_csv(target / 'conformal_calibration.csv', index=False)
    pd.concat(intervals, ignore_index=True).to_csv(target / 'conformal_intervals_90.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(target / 'chronological_predictions.csv', index=False)
    manifest = {'acn_summary_sha256': digest, 'seed': SEED,
                'arrival_baselines': 'Recomputed for random, fixed-future and held-out-station tests',
                'matched_and_interval_tests': 'Fixed-future matched five-minute comparison, future and held-out-station intervals'}
    (target / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
