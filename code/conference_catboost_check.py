"""Cross the conference learner's information set and the evaluation split."""
from __future__ import annotations

import argparse
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

from run_analysis import SEED, load_workplace_norms, point_metrics, split_indices

ARRIVAL = [
    "startTime", "weekday", "managerVehicle", "distance", "userId", "stationId", "locationId",
]
CATEGORICAL = ["weekday", "userId", "stationId", "locationId"]


def evaluate(workplace: Path, output: Path) -> None:
    data = load_workplace_norms(workplace)
    frame = data.frame.copy()
    frame[CATEGORICAL] = frame[CATEGORICAL].astype(str)
    rows = []
    for seed in range(SEED, SEED + 5):
        for protocol in ("random_session", "chronological"):
            train, test = split_indices(data, protocol, seed)
            for tier, fields in (
                ("arrival", ARRIVAL),
                ("retrospective", ARRIVAL + ["chargeTimeHrs", "endTime"]),
            ):
                # The learning rate, depth and training budget are fixed at the
                # settings in the public conference notebook. No held-out
                # observations select a tree or a stopping point.
                reg = CatBoostRegressor(
                    iterations=1000, depth=8, learning_rate=0.1,
                    loss_function="RMSE", random_seed=seed, thread_count=2,
                    verbose=False, allow_writing_files=False, use_best_model=False,
                )
                reg.fit(frame.loc[train, fields], frame.loc[train, data.target], cat_features=CATEGORICAL)
                truth = frame.loc[test, data.target].to_numpy()
                predictions = np.clip(reg.predict(frame.loc[test, fields]), 0.0, None)
                scores = point_metrics(truth, predictions)
                rows.append({
                    "protocol": protocol, "information": tier, "seed": seed,
                    "n_train": len(train), "n_test": len(test), **scores,
                })
                print(protocol, tier, seed, f"{scores['rmse_kwh']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.workplace_data, args.output)
