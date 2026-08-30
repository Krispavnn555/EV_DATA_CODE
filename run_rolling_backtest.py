#!/usr/bin/env python3
"""Expanding-window backtest for workplace session-energy prediction.

Six non-overlapping 10% future blocks are evaluated after training on the first
40%, 50%, ..., 90% of sessions.  This prevents a single chronological cut from
determining the temporal conclusion.  All graph construction, preprocessing,
and history are confined to the observations preceding each test block.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from run_graph_analysis import (
    SEED,
    endpoint_arrays,
    fit_neural_model,
    load_workplace,
    make_entity_index,
    metrics,
    predict_extra_trees,
    refit_predict_neural,
    sha256,
    split_diagnostics,
    validation_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = args.output_dir / "figures"
    figures.mkdir(exist_ok=True)

    frame = load_workplace(args.workplace_data)
    entities = make_entity_index(frame)
    user_index, station_index = endpoint_arrays(frame, entities)
    repeats = 1 if args.quick else 3
    max_epochs = 140 if args.quick else 600
    n = len(frame)
    test_size = int(np.floor(0.10 * n))
    rows: list[dict] = []
    diagnostics: list[dict] = []

    for fold, train_fraction in enumerate(np.arange(0.40, 1.00, 0.10), start=1):
        train_end = int(np.floor(train_fraction * n))
        test_end = min(n, train_end + test_size)
        train = np.arange(0, train_end)
        test = np.arange(train_end, test_end)
        if len(test) == 0:
            continue
        diagnostic = split_diagnostics(frame, train, test)
        diagnostic.update(
            {
                "fold": fold,
                "train_fraction": train_fraction,
                "train_end_timestamp": str(frame.loc[train[-1], "timestamp"]),
                "test_start_timestamp": str(frame.loc[test[0], "timestamp"]),
                "test_end_timestamp": str(frame.loc[test[-1], "timestamp"]),
                "train_mean_kwh": float(frame.loc[train, "kwhTotal"].mean()),
                "test_mean_kwh": float(frame.loc[test, "kwhTotal"].mean()),
            }
        )
        diagnostics.append(diagnostic)
        truth = frame.loc[test, "kwhTotal"].to_numpy(dtype=float)

        for repeat in range(repeats):
            seed = SEED + repeat
            for model_name, personalized in [
                ("ContextExtraTrees", False),
                ("PersonalizedExtraTrees", True),
            ]:
                prediction, complexity, fit_seconds = predict_extra_trees(
                    frame, train, test, seed, personalized=personalized, history=False
                )
                row = metrics(truth, prediction)
                row.update(
                    {
                        "fold": fold,
                        "train_fraction": train_fraction,
                        "model": model_name,
                        "seed": seed,
                        "n_train": len(train),
                        "n_test": len(test),
                        "fit_seconds": fit_seconds,
                        "model_parameters_or_nodes": complexity,
                        "selected_epochs": 0,
                    }
                )
                rows.append(row)

            proper, validation = validation_split(frame, train, "chronological", seed)
            for model_name, energy_weighted in [
                ("CountSAGE", False),
                ("EnergySAGE", True),
            ]:
                epochs = fit_neural_model(
                    frame,
                    entities,
                    user_index,
                    station_index,
                    proper,
                    validation,
                    seed,
                    graph=True,
                    shuffled=False,
                    energy_weighted=energy_weighted,
                    max_epochs=max_epochs,
                )
                prediction, complexity, fit_seconds = refit_predict_neural(
                    frame,
                    entities,
                    user_index,
                    station_index,
                    train,
                    test,
                    seed,
                    graph=True,
                    shuffled=False,
                    energy_weighted=energy_weighted,
                    epochs=epochs,
                )
                row = metrics(truth, prediction)
                row.update(
                    {
                        "fold": fold,
                        "train_fraction": train_fraction,
                        "model": model_name,
                        "seed": seed,
                        "n_train": len(train),
                        "n_test": len(test),
                        "fit_seconds": fit_seconds,
                        "model_parameters_or_nodes": complexity,
                        "selected_epochs": epochs,
                    }
                )
                rows.append(row)
                print(
                    fold,
                    f"train={train_fraction:.0%}",
                    seed,
                    model_name,
                    f"RMSE={row['rmse_kwh']:.3f}",
                    flush=True,
                )

    results = pd.DataFrame(rows)
    metric_columns = [
        "mae_kwh",
        "rmse_kwh",
        "r2",
        "wape_pct",
        "q95_underforecast_kwh",
        "q95_absolute_error_kwh",
    ]
    grouped = results.groupby(["fold", "train_fraction", "model"], sort=True)[metric_columns]
    summary = grouped.mean().add_suffix("_mean").join(
        grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
    ).reset_index()
    overall = results.groupby("model", sort=False)[metric_columns].agg(["mean", "std"])
    overall.columns = ["_".join(column) for column in overall.columns]
    overall = overall.reset_index()

    results.to_csv(args.output_dir / "rolling_origin_results.csv", index=False)
    summary.to_csv(args.output_dir / "rolling_origin_summary.csv", index=False)
    overall.to_csv(args.output_dir / "rolling_origin_overall.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(
        args.output_dir / "rolling_origin_diagnostics.csv", index=False
    )

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    colors = {
        "ContextExtraTrees": "#777777",
        "PersonalizedExtraTrees": "#377eb8",
        "CountSAGE": "#a65628",
        "EnergySAGE": "#e41a1c",
    }
    for model, color in colors.items():
        part = summary[summary["model"].eq(model)].sort_values("fold")
        ax.errorbar(
            part["fold"],
            part["rmse_kwh_mean"],
            yerr=part["rmse_kwh_std"],
            marker="o",
            linewidth=1.1,
            capsize=2,
            label=model,
            color=color,
        )
    ax.set_xticks(range(1, len(diagnostics) + 1))
    ax.set_xlabel("Expanding-window future block")
    ax.set_ylabel("RMSE (kWh)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(figures / "rolling_origin_rmse.pdf")
    plt.close(fig)

    manifest = {
        "seed": SEED,
        "repeats": repeats,
        "input": str(args.workplace_data),
        "input_sha256": sha256(args.workplace_data),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
        },
    }
    (args.output_dir / "rolling_run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
