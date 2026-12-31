"""Fixed-future topology and strong-tabular sensitivity comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paired_graph_audit import paired_rows, summarize_cluster
from run_graph_analysis import (
    SEED,
    endpoint_arrays,
    fit_neural_model,
    history_counts,
    load_workplace,
    make_entity_index,
    metrics,
    outer_split,
    predict_extra_trees,
    refit_predict_neural,
    validation_split,
)


def run(data_path: Path, core_predictions: Path, output: Path) -> None:
    frame = load_workplace(data_path)
    entities = make_entity_index(frame)
    user_index, station_index = endpoint_arrays(frame, entities)
    train, test = outer_split(frame, "chronological", SEED)
    truth = frame.loc[test, "kwhTotal"].to_numpy(dtype=float)
    histories = history_counts(frame, train, test).reset_index(drop=True)
    rows = []
    forecasts = []
    for seed in range(SEED, SEED + 5):
        proper, validation = validation_split(frame, train, "chronological", seed)
        shuffled_epochs = fit_neural_model(
            frame, entities, user_index, station_index,
            proper, validation, seed,
            graph=True, shuffled=True, energy_weighted=False, max_epochs=700,
        )
        shuffled, _, _ = refit_predict_neural(
            frame, entities, user_index, station_index, train, test, seed,
            graph=True, shuffled=True, energy_weighted=False, epochs=shuffled_epochs,
        )
        strong_tree, _, _ = predict_extra_trees(
            frame, train, test, seed, personalized=True, history=True, chronological=True,
        )
        for model, prediction, epochs in (
            ("ShuffledCountSAGE", shuffled, shuffled_epochs),
            ("PersonalizedHistoryExtraTrees", strong_tree, 0),
        ):
            scores = metrics(truth, prediction)
            rows.append({"model": model, "seed": seed, "epochs": epochs, **scores})
            forecasts.append(pd.DataFrame({
                "row_index": test,
                "timestamp": frame.loc[test, "timestamp"].astype(str).to_numpy(),
                "actual_kwh": truth,
                "predicted_kwh": prediction,
                "protocol": "chronological",
                "model": model,
                "seed": seed,
            }).join(histories))
            print(seed, model, epochs, f"{scores['rmse_kwh']:.5f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "additional_model_results.csv", index=False)
    extra = pd.concat(forecasts, ignore_index=True)
    extra.to_csv(output / "additional_model_predictions.csv", index=False)
    core = pd.read_csv(core_predictions).query("protocol == 'chronological'")
    combined_file = output / "combined_future_predictions.csv"
    pd.concat([core, extra], ignore_index=True).to_csv(combined_file, index=False)
    errors = paired_rows(combined_file, frame)
    comparisons = []
    for a, b in (
        ("CountSAGE", "ShuffledCountSAGE"),
        ("CountSAGE", "PersonalizedHistoryExtraTrees"),
    ):
        estimate, lower, upper, p, clusters = summarize_cluster(errors[a] - errors[b], errors["userId"])
        comparisons.append({
            "model_a": a,
            "model_b": b,
            "effect_kwh": estimate,
            "ci_low_kwh": lower,
            "ci_high_kwh": upper,
            "p_raw": p,
            "n_users": clusters,
            "n_sessions": len(errors),
        })
    pd.DataFrame(comparisons).to_csv(output / "additional_graph_contrasts.csv", index=False)

    # Descriptive neighborhood test on the same seed-averaged predictions.
    combined = pd.concat([core, extra], ignore_index=True)
    aggregate = combined.groupby(["row_index", "model"], as_index=False).agg(
        actual_kwh=("actual_kwh", "first"),
        predicted_kwh=("predicted_kwh", "mean"),
        user_sessions=("prior_user_sessions", "first"),
        station_sessions=("prior_station_sessions", "first"),
        pair_sessions=("prior_pair_sessions", "first"),
    )
    selectors = {
        "seen_pair": aggregate["pair_sessions"].gt(0),
        "new_pair_known_endpoints": aggregate["pair_sessions"].eq(0) & aggregate["user_sessions"].gt(0)
        & aggregate["station_sessions"].gt(0),
        "new_user_known_station": aggregate["user_sessions"].eq(0) & aggregate["station_sessions"].gt(0),
        "known_user_new_station": aggregate["user_sessions"].gt(0) & aggregate["station_sessions"].eq(0),
        "both_new": aggregate["user_sessions"].eq(0) & aggregate["station_sessions"].eq(0),
    }
    conditional = []
    for stratum, keep in selectors.items():
        for model, part in aggregate.loc[keep].groupby("model"):
            conditional.append({
                "stratum": stratum,
                "model": model,
                "n_sessions": len(part),
                "n_users": frame.loc[part["row_index"], "userId"].nunique(),
                "rmse_kwh": np.sqrt(np.square(part["actual_kwh"] - part["predicted_kwh"]).mean()),
            })
    pd.DataFrame(conditional).to_csv(output / "relationship_controls.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--core-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.workplace_data, args.core_predictions, args.output_dir)
