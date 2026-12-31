"""Paired inference on the fixed workplace test set and an optional original-run check."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from run_graph_analysis import load_workplace

CONTRASTS = [
    ("CountSAGE", "EdgeMLP"),
    ("CountSAGE", "PersonalizedExtraTrees"),
    ("EnergySAGE", "CountSAGE"),
    ("EnergySAGE", "ShuffledEnergySAGE"),
]


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1))
    )
    return adjusted


def paired_rows(path: Path, data: pd.DataFrame) -> pd.DataFrame:
    stored = pd.read_csv(path)
    part = stored.loc[stored["protocol"].eq("chronological")].copy()
    predictions = part.pivot(index="row_index", columns=["model", "seed"], values="predicted_kwh")
    if predictions.shape[0] != 679 or predictions.isna().any().any():
        raise ValueError("The fixed test needs one prediction for every session, model and seed")
    if len(predictions.columns.unique(level="seed")) != 5:
        raise ValueError("Expected five seeds")
    observations = part.groupby("row_index")["actual_kwh"]
    if observations.nunique().ne(1).any():
        raise ValueError("Models and seeds must share the same test targets")
    truth = observations.first().reindex(predictions.index)
    np.testing.assert_allclose(truth, data.loc[truth.index, "kwhTotal"], rtol=0, atol=1e-10)
    means = predictions.T.groupby(level="model", sort=False).mean().T
    return means.sub(truth, axis=0).abs().join(data[["userId", "stationId"]])


def summarize_cluster(differences: pd.Series, clusters: pd.Series) -> tuple[float, float, float, float, int]:
    by_cluster = differences.groupby(clusters, sort=True).agg(["sum", "size"])
    count = len(by_cluster)
    estimate = differences.mean()
    scores = by_cluster["sum"] - estimate * by_cluster["size"]
    standard_error = np.sqrt(count / (count - 1) * np.square(scores).sum()) / len(differences)
    critical = t.ppf(0.975, df=count - 1)
    half_width = critical * standard_error
    p_value = 2 * t.sf(abs(estimate / standard_error), df=count - 1) if standard_error > 0 else float(estimate == 0)
    return estimate, estimate - half_width, estimate + half_width, p_value, count


def analyze(path: Path, data: pd.DataFrame, original: bool) -> pd.DataFrame:
    rows = paired_rows(path, data)
    records = []
    for index, (a, b) in enumerate(CONTRASTS):
        delta = rows[a] - rows[b]
        users = delta.groupby(rows["userId"], sort=True).agg(["sum", "size", "mean"])
        rng = np.random.default_rng(20260920 + index)
        sample = rng.integers(0, len(users), size=(10000, len(users)))
        sums = users["sum"].to_numpy()[sample].sum(axis=1)
        sizes = users["size"].to_numpy()[sample].sum(axis=1)
        boot_low, boot_high = np.quantile(sums / sizes, [0.025, 0.975])
        estimate, low, high, p_raw, n_users = summarize_cluster(delta, rows["userId"])
        _, station_low, station_high, station_p, n_stations = summarize_cluster(delta, rows["stationId"])
        leave_user_out = (delta.sum() - users["sum"]) / (len(delta) - users["size"])
        record = {
            "model_a": a,
            "model_b": b,
            "effect_kwh": estimate,
            "ci_low_kwh": low,
            "ci_high_kwh": high,
            "p_raw": p_raw,
            "n_sessions": len(rows),
            "n_users": n_users,
            "df": n_users - 1,
            "largest_user_n": int(users["size"].max()),
            "n_stations": n_stations,
            "boot_low_kwh": boot_low,
            "boot_high_kwh": boot_high,
            "leave_user_out_min_kwh": leave_user_out.min(),
            "leave_user_out_max_kwh": leave_user_out.max(),
            "station_ci_low_kwh": station_low,
            "station_ci_high_kwh": station_high,
            "station_p_raw": station_p,
        }
        if original:
            signed_rank = wilcoxon(users["mean"].to_numpy(), zero_method="wilcox")
            record["wilcoxon_statistic"] = signed_rank.statistic
            record["wilcoxon_p"] = signed_rank.pvalue
        records.append(record)
    result = pd.DataFrame(records)
    result["p_holm"] = holm(result["p_raw"].to_numpy())
    if original:
        result["wilcoxon_p_holm"] = holm(result["wilcoxon_p"].to_numpy())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    analyze(args.predictions, load_workplace(args.workplace_data), args.original).to_csv(
        args.output, index=False
    )


if __name__ == "__main__":
    main()
