#!/usr/bin/env python3
"""Leakage-aware evaluation of workplace EV session-energy prediction.

This script supersedes the disconnected notebooks in the original repository.
Every model is evaluated on identical features and identical test indices. All
preprocessing is fitted on the training partition only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from temporal import completed_before

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 20260819
MILES_TO_KM = 1.609344
TREE_COUNT = 180


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    frame: pd.DataFrame
    target: str
    timestamp: str
    feature_tiers: dict[str, tuple[list[str], list[str]]]
    group_columns: dict[str, str]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cyc(values: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    angle = 2.0 * np.pi * values.astype(float) / period
    return np.sin(angle), np.cos(angle)


def load_workplace_norms(path: Path) -> DatasetSpec:
    raw = pd.read_csv(path, na_values=["NA"])
    required = {
        "sessionId",
        "kwhTotal",
        "created",
        "ended",
        "chargeTimeHrs",
        "userId",
        "stationId",
        "locationId",
    }
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Workplace dataset is missing columns: {sorted(missing)}")

    # The released file stores 2014/2015 as 0014/0015. The correction changes
    # only the century digits and preserves the exact within-study ordering.
    created_text = raw["created"].str.replace(r"^00(?=\d{2}-)", "20", regex=True)
    ended_text = raw["ended"].str.replace(r"^00(?=\d{2}-)", "20", regex=True)
    frame = raw.copy()
    frame["timestamp"] = pd.to_datetime(created_text, errors="raise")
    frame["end_timestamp"] = pd.to_datetime(ended_text, errors="raise")
    duration_check = (
        (frame["end_timestamp"] - frame["timestamp"]).dt.total_seconds() / 3600.0
    )
    if not np.allclose(duration_check, frame["chargeTimeHrs"], atol=1.0 / 3600.0):
        raise ValueError("Released timestamps and chargeTimeHrs are inconsistent")
    frame["kwhTotal"] = pd.to_numeric(frame["kwhTotal"], errors="raise")
    if not np.isfinite(frame["kwhTotal"].to_numpy(dtype=float)).all():
        raise ValueError("Workplace delivered energy must be finite")
    if (frame["kwhTotal"] < 0).any():
        raise ValueError("Negative workplace delivered energy is not physically admissible")

    frame["distance_km"] = frame["distance"] * MILES_TO_KM
    frame["hour_sin"], frame["hour_cos"] = cyc(
        frame["timestamp"].dt.hour + frame["timestamp"].dt.minute / 60.0, 24.0
    )
    frame["dow_sin"], frame["dow_cos"] = cyc(frame["timestamp"].dt.dayofweek, 7.0)
    frame["month_sin"], frame["month_cos"] = cyc(frame["timestamp"].dt.month - 1, 12.0)
    frame["end_hour_sin"], frame["end_hour_cos"] = cyc(
        frame["end_timestamp"].dt.hour + frame["end_timestamp"].dt.minute / 60.0,
        24.0,
    )
    for column in ["platform", "facilityType", "locationId", "stationId", "userId"]:
        frame[column] = frame[column].astype("string")

    time_numeric = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    context_numeric = time_numeric + ["distance_km", "managerVehicle", "reportedZip"]
    context_categorical = ["platform", "facilityType", "locationId", "stationId"]
    personalized_categorical = context_categorical + ["userId"]
    oracle_numeric = context_numeric + ["chargeTimeHrs", "end_hour_sin", "end_hour_cos", "dollars"]

    tiers = {
        "arrival_context": (context_numeric, context_categorical),
        "arrival_personalized": (context_numeric, personalized_categorical),
        "post_session_oracle": (oracle_numeric, personalized_categorical),
    }
    return DatasetSpec(
        name="Workplace-Norms",
        frame=frame,
        target="kwhTotal",
        timestamp="timestamp",
        feature_tiers=tiers,
        group_columns={"unseen_user": "userId", "unseen_station": "stationId"},
    )


def load_acn(path: Path) -> DatasetSpec:
    raw = pd.read_csv(path)
    diagnostic_columns = {
        "initial_energy_kwh",
        "early_energy_reset_count",
        "peak_power_kw",
        "energy_5min_kwh",
        "mean_power_5min_kw",
    }
    missing_diagnostics = diagnostic_columns - set(raw)
    if missing_diagnostics:
        raise ValueError(
            "ACN summary must be generated by the bundled integrity-aware extractor; "
            f"missing {sorted(missing_diagnostics)}"
        )
    frame = raw.copy()
    frame["timestamp"] = pd.to_datetime(
        frame["start_timestamp"], format="mixed", utc=True, errors="raise"
    )
    frame["end_timestamp"] = pd.to_datetime(
        frame["end_timestamp"], format="mixed", utc=True, errors="raise"
    )
    # All sites in this snapshot are in California; derive operational calendar
    # features in local time, including daylight-saving transitions.
    local = frame["timestamp"].dt.tz_convert("America/Los_Angeles")
    frame["hour_sin"], frame["hour_cos"] = cyc(local.dt.hour + local.dt.minute / 60.0, 24.0)
    frame["dow_sin"], frame["dow_cos"] = cyc(local.dt.dayofweek, 7.0)
    frame["month_sin"], frame["month_cos"] = cyc(local.dt.month - 1, 12.0)
    frame["energy_kwh"] = pd.to_numeric(frame["energy_kwh"], errors="coerce")
    frame["connection_hours"] = pd.to_numeric(frame["connection_hours"], errors="coerce")
    average_power = frame["energy_kwh"] / frame["connection_hours"]
    early_energy_limit = frame["mean_power_5min_kw"] * (5.0 / 60.0) * 1.50 + 0.10
    physically_usable = (
        frame["connection_hours"].between(1.0 / 60.0, 48.0)
        & frame["energy_kwh"].between(0.02, 80.0)
        & frame["peak_power_kw"].between(0.1, 20.0)
        & (average_power <= 1.10 * frame["peak_power_kw"] + 0.10)
        & frame["initial_energy_kwh"].between(0.0, 0.05)
        & frame["early_energy_reset_count"].eq(0)
        & frame["mean_power_5min_kw"].notna()
        & frame["energy_5min_kwh"].between(0.0, early_energy_limit)
    )
    frame = frame.loc[physically_usable].copy().reset_index(drop=True)
    for column in ["site_group", "garage", "station_id"]:
        frame[column] = frame[column].astype("string")

    time_numeric = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    context_categorical = ["site_group", "garage", "station_id"]
    early_numeric = time_numeric + ["energy_5min_kwh", "mean_power_5min_kw"]
    oracle_numeric = early_numeric + ["connection_hours"]
    tiers = {
        "arrival_context": (time_numeric, context_categorical),
        "early_5min": (early_numeric, context_categorical),
        "post_session_oracle": (oracle_numeric, context_categorical),
    }
    return DatasetSpec(
        name="ACN-Static",
        frame=frame,
        target="energy_kwh",
        timestamp="timestamp",
        feature_tiers=tiers,
        group_columns={"unseen_station": "station_id"},
    )


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
            ),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop",
        sparse_threshold=0.2,
    )


def make_model(name: str, numeric: list[str], categorical: list[str], seed: int) -> Pipeline:
    preprocessor = make_preprocessor(numeric, categorical)
    if name == "Median":
        estimator = DummyRegressor(strategy="median")
    elif name == "Ridge":
        estimator = Ridge(alpha=10.0)
    elif name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=TREE_COUNT,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=seed,
            n_jobs=3,
        )
    elif name == "ExtraTrees":
        estimator = ExtraTreesRegressor(
            n_estimators=TREE_COUNT,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=seed,
            n_jobs=3,
        )
    else:
        raise KeyError(name)
    return Pipeline([("preprocess", preprocessor), ("regressor", estimator)])


def split_indices(spec: DatasetSpec, protocol: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    frame = spec.frame
    indices = np.arange(len(frame))
    if protocol == "random_session":
        train, test = train_test_split(indices, test_size=0.2, random_state=seed, shuffle=True)
        return np.asarray(train), np.asarray(test)
    if protocol == "chronological":
        ordered = frame.sort_values(spec.timestamp, kind="mergesort").index.to_numpy()
        cut = int(math.floor(0.8 * len(ordered)))
        test = ordered[cut:]
        return completed_before(frame, ordered[:cut], test, spec.timestamp), test
    if protocol in spec.group_columns:
        group_column = spec.group_columns[protocol]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, test = next(splitter.split(indices, groups=frame[group_column]))
        return np.asarray(train), np.asarray(test)
    raise KeyError(f"Unknown protocol {protocol} for {spec.name}")


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.clip(np.asarray(y_pred, dtype=float).reshape(-1), 0.0, None)
    denominator = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(
        2.0 * np.abs(y_true - y_pred),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return {
        "mae_kwh": mean_absolute_error(y_true, y_pred),
        "rmse_kwh": math.sqrt(mean_squared_error(y_true, y_pred)),
        "median_ae_kwh": median_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "smape_pct": 100.0 * float(np.mean(smape_terms)),
        "wape_pct": 100.0 * float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))),
        "underforecast_pct": 100.0 * float(np.mean(y_pred < y_true)),
    }


def daily_budget_wape(
    frame: pd.DataFrame,
    timestamp_column: str,
    test_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    times = frame.loc[test_indices, timestamp_column].dt
    dates = times.tz_convert("America/Los_Angeles").dt.date if times.tz else times.date
    budget = pd.DataFrame({"date": dates, "actual": y_true, "predicted": y_pred})
    daily = budget.groupby("date", sort=True)[["actual", "predicted"]].sum()
    return 100.0 * float(
        np.abs(daily["actual"] - daily["predicted"]).sum() / np.abs(daily["actual"]).sum()
    )


def evaluate_once(
    spec: DatasetSpec,
    tier: str,
    protocol: str,
    model_name: str,
    seed: int,
    keep_predictions: bool = False,
    matched_five_min: bool = False,
) -> tuple[dict, pd.DataFrame | None]:
    numeric, categorical = spec.feature_tiers[tier]
    train_indices, test_indices = split_indices(spec, protocol, seed)
    columns = numeric + categorical
    train = spec.frame.loc[train_indices]
    test = spec.frame.loc[test_indices]
    if matched_five_min:
        live_at_update = spec.frame["connection_hours"].gt(5 / 60)
        train = train.loc[live_at_update.loc[train.index]]
        test = test.loc[live_at_update.loc[test.index]]
        train_indices, test_indices = train.index.to_numpy(), test.index.to_numpy()
    model = make_model(model_name, numeric, categorical, seed)

    start = time.perf_counter()
    model.fit(train[columns], train[spec.target])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = np.clip(model.predict(test[columns]), 0.0, None)
    predict_seconds = time.perf_counter() - start
    truth = test[spec.target].to_numpy(dtype=float)

    metrics = point_metrics(truth, prediction)
    metrics.update(
        {
            "dataset": spec.name,
            "tier": "arrival_on_five_min_subset" if matched_five_min and tier == "arrival_context" else tier,
            "protocol": protocol,
            "model": model_name,
            "seed": seed,
            "n_train": len(train_indices),
            "n_test": len(test_indices),
            "fit_seconds": fit_seconds,
            "predict_ms_per_1000": 1000.0 * predict_seconds / len(test_indices) * 1000.0,
            "daily_budget_wape_pct": daily_budget_wape(
                spec.frame, spec.timestamp, test_indices, truth, prediction
            ),
        }
    )

    predictions = None
    if keep_predictions:
        predictions = pd.DataFrame(
            {
                "row_index": test_indices,
                "timestamp": spec.frame.loc[test_indices, spec.timestamp].astype(str).to_numpy(),
                "actual_kwh": truth,
                "predicted_kwh": prediction,
                "dataset": spec.name,
                "tier": tier,
                "protocol": protocol,
                "model": model_name,
                "seed": seed,
            }
        )
    return metrics, predictions


def calibration_split(
    spec: DatasetSpec, outer_train: np.ndarray, protocol: str, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if protocol == "chronological":
        ordered = spec.frame.loc[outer_train].sort_values(spec.timestamp, kind="mergesort").index.to_numpy()
        cut = int(math.floor(0.8 * len(ordered)))
        calibration = ordered[cut:]
        return completed_before(spec.frame, ordered[:cut], calibration, spec.timestamp), calibration
    if protocol in spec.group_columns:
        group_column = spec.group_columns[protocol]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + 991)
        proper_local, calibration_local = next(
            splitter.split(
                outer_train,
                groups=spec.frame.loc[outer_train, group_column],
            )
        )
        return outer_train[proper_local], outer_train[calibration_local]
    proper, calibration = train_test_split(
        outer_train, test_size=0.2, random_state=seed + 991, shuffle=True
    )
    return np.asarray(proper), np.asarray(calibration)


def conformal_evaluate(
    spec: DatasetSpec,
    tier: str,
    protocol: str,
    seed: int,
    levels: Iterable[float] = (0.50, 0.80, 0.90, 0.95),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric, categorical = spec.feature_tiers[tier]
    columns = numeric + categorical
    outer_train, test_indices = split_indices(spec, protocol, seed)
    proper_indices, calibration_indices = calibration_split(spec, outer_train, protocol, seed)
    model = make_model("ExtraTrees", numeric, categorical, seed)
    model.fit(
        spec.frame.loc[proper_indices, columns], spec.frame.loc[proper_indices, spec.target]
    )
    calibration_prediction = np.clip(
        model.predict(spec.frame.loc[calibration_indices, columns]), 0.0, None
    )
    calibration_truth = spec.frame.loc[calibration_indices, spec.target].to_numpy(dtype=float)
    residuals = np.abs(calibration_truth - calibration_prediction)
    test_prediction = np.clip(model.predict(spec.frame.loc[test_indices, columns]), 0.0, None)
    test_truth = spec.frame.loc[test_indices, spec.target].to_numpy(dtype=float)

    rows = []
    intervals_for_plot = None
    n_cal = len(residuals)
    for level in levels:
        rank = math.ceil((n_cal + 1) * level)
        quantile = float(np.partition(residuals, rank - 1)[rank - 1]) if rank <= n_cal else math.inf
        lower = np.clip(test_prediction - quantile, 0.0, None)
        upper = test_prediction + quantile
        coverage = float(np.mean((test_truth >= lower) & (test_truth <= upper)))
        width = float(np.mean(upper - lower))
        rows.append(
            {
                "dataset": spec.name,
                "tier": tier,
                "protocol": protocol,
                "seed": seed,
                "nominal_coverage": level,
                "empirical_coverage": coverage,
                "mean_width_kwh": width,
                "normalized_width_pct": 100.0 * width / float(np.mean(test_truth)),
                "calibration_quantile_kwh": quantile,
                "n_calibration": n_cal,
                "n_test": len(test_indices),
            }
        )
        if math.isclose(level, 0.90):
            intervals_for_plot = pd.DataFrame(
                {
                    "row_index": test_indices,
                    "timestamp": spec.frame.loc[test_indices, spec.timestamp].astype(str).to_numpy(),
                    "actual_kwh": test_truth,
                    "predicted_kwh": test_prediction,
                    "lower_kwh": lower,
                    "upper_kwh": upper,
                    "dataset": spec.name,
                    "tier": tier,
                    "protocol": protocol,
                }
            )
    assert intervals_for_plot is not None
    return pd.DataFrame(rows), intervals_for_plot


def summarize_repeats(results: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "mae_kwh",
        "rmse_kwh",
        "r2",
        "smape_pct",
        "wape_pct",
        "daily_budget_wape_pct",
        "n_train",
        "n_test",
        "fit_seconds",
        "predict_ms_per_1000",
    ]
    grouped = results.groupby(["dataset", "tier", "protocol", "model"], sort=True)[metrics]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
    return mean.join(std).reset_index()


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def write_tabular(frame: pd.DataFrame, path: Path) -> None:
    """Write a booktabs fragment without pandas' optional Jinja2 dependency."""
    align = "".join("r" if pd.api.types.is_numeric_dtype(frame[column]) else "l" for column in frame)
    lines = [f"\\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(latex_escape(column) for column in frame.columns) + r" \\")
    lines.append(r"\midrule")
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(latex_escape(value) for value in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n")


def write_latex_tables(model_summary: pd.DataFrame, tier_summary: pd.DataFrame, calibration: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_table = model_summary[
        ["dataset", "protocol", "model", "rmse_kwh_mean", "rmse_kwh_std", "mae_kwh_mean", "r2_mean", "daily_budget_wape_pct_mean"]
    ].copy()
    tier_table = tier_summary[
        ["dataset", "tier", "protocol", "rmse_kwh_mean", "rmse_kwh_std", "mae_kwh_mean", "r2_mean", "daily_budget_wape_pct_mean"]
    ].copy()
    calibration_table = calibration[
        calibration["nominal_coverage"].eq(0.90)
    ][["dataset", "tier", "protocol", "empirical_coverage", "mean_width_kwh", "normalized_width_pct"]].copy()
    for frame in (model_table, tier_table, calibration_table):
        numeric = frame.select_dtypes(include=[np.number]).columns
        frame[numeric] = frame[numeric].round(3)
    write_tabular(model_table, output_dir / "model_protocol_table.tex")
    write_tabular(tier_table, output_dir / "decision_time_table.tex")
    write_tabular(calibration_table, output_dir / "conformal_table.tex")


def main() -> None:
    global TREE_COUNT
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path)
    parser.add_argument("--acn-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="One repeat and 60 trees for smoke testing")
    parser.add_argument("--point-only", action="store_true", help="Run the arrival baselines only")
    args = parser.parse_args()
    if args.workplace_data is None and args.acn_summary is None:
        parser.error("supply --workplace-data, --acn-summary, or both")

    if args.quick:
        TREE_COUNT = 60

    np.random.seed(SEED)
    random.seed(SEED)
    os.environ.setdefault("PYTHONHASHSEED", str(SEED))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = args.output_dir / "tables"
    tables_dir.mkdir(exist_ok=True)

    specs = []
    hashes = {}
    if args.workplace_data is not None:
        specs.append(load_workplace_norms(args.workplace_data))
        hashes["workplace_sha256"] = sha256(args.workplace_data)
    if args.acn_summary is not None:
        specs.append(load_acn(args.acn_summary))
        hashes["acn_summary_sha256"] = sha256(args.acn_summary)
    models = ["Median", "Ridge", "RandomForest", "ExtraTrees"]
    protocol_config = {
        "Workplace-Norms": ["random_session", "chronological", "unseen_user", "unseen_station"],
        "ACN-Static": ["random_session", "chronological", "unseen_station"],
    }
    repeat_config = {"Workplace-Norms": 1 if args.quick else 5, "ACN-Static": 1 if args.quick else 3}

    records: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    for spec in specs:
        arrival_tier = "arrival_context"
        for protocol in protocol_config[spec.name]:
            repeats = 1 if protocol == "chronological" else repeat_config[spec.name]
            for repeat in range(repeats):
                seed = SEED + repeat
                for model_name in models:
                    metrics, predictions = evaluate_once(
                        spec,
                        arrival_tier,
                        protocol,
                        model_name,
                        seed,
                        keep_predictions=(protocol == "chronological"),
                    )
                    records.append(metrics)
                    if predictions is not None:
                        prediction_frames.append(predictions)
                    print(spec.name, arrival_tier, protocol, model_name, seed, f"RMSE={metrics['rmse_kwh']:.3f}", flush=True)

    model_results = pd.DataFrame(records)
    model_summary = summarize_repeats(model_results)
    model_results.to_csv(args.output_dir / "model_protocol_results.csv", index=False)
    model_summary.to_csv(args.output_dir / "model_protocol_summary.csv", index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(args.output_dir / "chronological_predictions.csv", index=False)
    if args.point_only:
        return

    tier_records: list[dict] = []
    tier_protocols = {
        "Workplace-Norms": ["random_session", "chronological", "unseen_user"],
        "ACN-Static": ["random_session", "chronological", "unseen_station"],
    }
    for spec in specs:
        tier_specs = [(tier, tier == "early_5min") for tier in spec.feature_tiers]
        if "early_5min" in spec.feature_tiers:
            tier_specs.append(("arrival_context", True))
        for tier, matched_five_min in tier_specs:
            for protocol in tier_protocols[spec.name]:
                repeats = 1 if protocol == "chronological" else repeat_config[spec.name]
                for repeat in range(repeats):
                    seed = SEED + repeat
                    metrics, _ = evaluate_once(
                        spec, tier, protocol, "ExtraTrees", seed, matched_five_min=matched_five_min
                    )
                    tier_records.append(metrics)
                    print(spec.name, tier, protocol, "ExtraTrees", seed, f"RMSE={metrics['rmse_kwh']:.3f}", flush=True)
    tier_results = pd.DataFrame(tier_records)
    tier_summary = summarize_repeats(tier_results)
    tier_results.to_csv(args.output_dir / "decision_time_results.csv", index=False)
    tier_summary.to_csv(args.output_dir / "decision_time_summary.csv", index=False)

    calibration_frames = []
    interval_frames = []
    for spec in specs:
        for protocol in ("chronological", next(iter(spec.group_columns))):
            calibration, intervals = conformal_evaluate(
                spec, "arrival_context", protocol, SEED
            )
            calibration_frames.append(calibration)
            if protocol == "chronological":
                interval_frames.append(intervals)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    intervals = pd.concat(interval_frames, ignore_index=True)
    calibration.to_csv(args.output_dir / "conformal_calibration.csv", index=False)
    intervals.to_csv(args.output_dir / "conformal_intervals_90.csv", index=False)

    # Publication plots use the separate make_revision_figures.py script.
    write_latex_tables(model_summary, tier_summary, calibration, tables_dir)

    manifest = {
        "seed": SEED,
        "inputs": hashes,
        "usable_sessions": {spec.name: len(spec.frame) for spec in specs},
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
