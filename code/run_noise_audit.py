"""Input degradation at the fixed workplace origin, with no retuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_graph_analysis import (
    SEED,
    cyc,
    endpoint_arrays,
    load_workplace,
    make_entity_index,
    metrics,
    outer_split,
    predict_extra_trees,
    refit_predict_neural,
)


def scenarios(frame: pd.DataFrame, test: np.ndarray) -> list[tuple[str, pd.DataFrame, int]]:
    base = frame.loc[test].copy()
    observed = base.index[base["distance_km"].notna()].to_numpy()
    generator = np.random.default_rng(20261210)
    masked = base.copy()
    missing_rows = generator.choice(observed, size=round(0.25 * len(observed)), replace=False)
    masked.loc[missing_rows, "distance_km"] = np.nan

    jittered = base.copy()
    minutes = generator.choice(np.r_[np.arange(-15, 0), np.arange(1, 16)], size=len(base))
    times = (jittered["timestamp"] + pd.to_timedelta(minutes, unit="min")).dt
    jittered["hour_sin"], jittered["hour_cos"] = cyc(times.hour + times.minute / 60, 24)
    jittered["dow_sin"], jittered["dow_cos"] = cyc(times.dayofweek, 7)
    jittered["month_sin"], jittered["month_cos"] = cyc(times.month - 1, 12)
    return [
        ("Clean", base, 0),
        ("Distance masked", masked, len(missing_rows)),
        ("Timestamp jitter", jittered, len(test)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--graph-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = load_workplace(args.workplace_data)
    entities = make_entity_index(frame)
    user, station = endpoint_arrays(frame, entities)
    train, test = outer_split(frame, "chronological", SEED)
    y_test = frame.loc[test, "kwhTotal"].to_numpy()
    locked = pd.read_csv(args.graph_results).query(
        "protocol == 'chronological' and model == 'CountSAGE'"
    ).set_index("seed")["selected_epochs"]
    rows = []
    for scenario, inputs, count in scenarios(frame, test):
        for seed, epochs in locked.items():
            tree, _, _ = predict_extra_trees(
                frame, train, test, seed, personalized=True, history=False, test_frame=inputs
            )
            graph, _, _ = refit_predict_neural(
                frame, entities, user, station, train, test, seed,
                graph=True, shuffled=False, energy_weighted=False,
                epochs=int(epochs), test_frame=inputs,
            )
            for model, prediction in [("PersonalizedExtraTrees", tree), ("CountSAGE", graph)]:
                rows.append(
                    {"scenario": scenario, "model": model, "seed": seed, "altered_sessions": count,
                     **metrics(y_test, prediction)}
                )
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
