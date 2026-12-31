#!/usr/bin/env python3
"""Leakage-controlled graph and history analysis for workplace EV sessions.

The session table is represented as a bipartite graph whose nodes are users and
charging stations and whose labelled edges are charging sessions.  The graph is
built from outer-training sessions only.  This prevents test-session links or
targets from entering message passing.  The script compares a GraphSAGE edge
regressor with an edge MLP using identical non-graph inputs, shuffled links
that preserve the session counts per user and station, and tabular Extra Trees.
The experiment tests whether graph topology adds predictive information under
decision-time and entity-shift controls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from temporal import completed_before


SEED = 20260820
MILES_TO_KM = 1.609344
TREE_COUNT = 300
REPEATS = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cyc(values: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    angle = 2.0 * np.pi * values.astype(float) / period
    return np.sin(angle), np.cos(angle)


def load_workplace(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, na_values=["NA"])
    required = {
        "created",
        "ended",
        "chargeTimeHrs",
        "kwhTotal",
        "userId",
        "stationId",
        "locationId",
        "facilityType",
        "platform",
    }
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    created = frame["created"].str.replace(r"^00(?=\d{2}-)", "20", regex=True)
    ended = frame["ended"].str.replace(r"^00(?=\d{2}-)", "20", regex=True)
    frame["timestamp"] = pd.to_datetime(created, errors="raise")
    frame["end_timestamp"] = pd.to_datetime(ended, errors="raise")
    duration = (frame["end_timestamp"] - frame["timestamp"]).dt.total_seconds() / 3600.0
    if not np.allclose(duration, frame["chargeTimeHrs"], atol=1.0 / 3600.0):
        raise ValueError("Timestamp and released duration fields are inconsistent")

    frame["distance_km"] = frame["distance"] * MILES_TO_KM
    frame["hour_sin"], frame["hour_cos"] = cyc(
        frame["timestamp"].dt.hour + frame["timestamp"].dt.minute / 60.0, 24.0
    )
    frame["dow_sin"], frame["dow_cos"] = cyc(frame["timestamp"].dt.dayofweek, 7.0)
    frame["month_sin"], frame["month_cos"] = cyc(frame["timestamp"].dt.month - 1, 12.0)
    for column in ["userId", "stationId", "locationId", "facilityType", "platform"]:
        frame[column] = frame[column].astype("string")
    # Node descriptors are supplied by the site roster at query time.
    for entity, columns in [
        ("userId", ["managerVehicle", "reportedZip"]),
        ("stationId", ["locationId", "facilityType"]),
    ]:
        if frame.groupby(entity)[columns].nunique(dropna=False).gt(1).any().any():
            raise ValueError(f"Nonstatic descriptors for {entity}; use a time-indexed roster")
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    frame["kwhTotal"] = pd.to_numeric(frame["kwhTotal"], errors="raise")
    if not np.isfinite(frame["kwhTotal"].to_numpy(dtype=float)).all():
        raise ValueError("Delivered energy must be finite")
    if (frame["kwhTotal"] < 0).any():
        raise ValueError("Negative delivered energy is not physically admissible")
    return frame


def outer_split(frame: pd.DataFrame, protocol: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(frame))
    if protocol == "random_session":
        train, test = train_test_split(indices, test_size=0.2, random_state=seed, shuffle=True)
    elif protocol == "chronological":
        cut = int(math.floor(0.8 * len(indices)))
        test = indices[cut:]
        train = completed_before(frame, indices[:cut], test)
    elif protocol == "unseen_user":
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, test = next(split.split(indices, groups=frame["userId"]))
    elif protocol == "unseen_station":
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, test = next(split.split(indices, groups=frame["stationId"]))
    else:
        raise KeyError(protocol)
    return np.asarray(train), np.asarray(test)


def validation_split(
    frame: pd.DataFrame, outer_train: np.ndarray, protocol: str, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if protocol == "chronological":
        ordered = frame.loc[outer_train].sort_values("timestamp", kind="mergesort").index.to_numpy()
        cut = int(math.floor(0.82 * len(ordered)))
        validation = ordered[cut:]
        return completed_before(frame, ordered[:cut], validation), validation
    if protocol in {"unseen_user", "unseen_station"}:
        column = "userId" if protocol == "unseen_user" else "stationId"
        split = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 731)
        proper_local, val_local = next(
            split.split(outer_train, groups=frame.loc[outer_train, column])
        )
        return outer_train[proper_local], outer_train[val_local]
    proper, val = train_test_split(
        outer_train, test_size=0.18, random_state=seed + 731, shuffle=True
    )
    return np.asarray(proper), np.asarray(val)


@dataclass
class EntityIndex:
    users: list[str]
    stations: list[str]
    user_to_index: dict[str, int]
    station_to_index: dict[str, int]

    @property
    def node_count(self) -> int:
        return len(self.users) + len(self.stations)


def make_entity_index(frame: pd.DataFrame) -> EntityIndex:
    users = sorted(frame["userId"].astype(str).unique())
    stations = sorted(frame["stationId"].astype(str).unique())
    user_to_index = {value: i for i, value in enumerate(users)}
    offset = len(users)
    station_to_index = {value: offset + i for i, value in enumerate(stations)}
    return EntityIndex(users, stations, user_to_index, station_to_index)


class GraphFeatureBuilder:
    """Fit decision-time encodings on one training partition only."""

    def __init__(self, frame: pd.DataFrame, entities: EntityIndex):
        self.frame = frame
        self.entities = entities
        self.edge_numeric = [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "distance_km",
        ]

    def fit(self, indices: np.ndarray) -> "GraphFeatureBuilder":
        train = self.frame.loc[indices]
        numeric = train[self.edge_numeric].astype(float)
        self.numeric_median = numeric.median().fillna(0.0)
        filled = numeric.fillna(self.numeric_median)
        self.numeric_mean = filled.mean()
        self.numeric_std = filled.std(ddof=0).replace(0.0, 1.0)
        self.platforms = sorted(train["platform"].dropna().astype(str).unique())
        self.facilities = sorted(train["facilityType"].dropna().astype(str).unique())
        self.locations = sorted(train["locationId"].dropna().astype(str).unique())
        return self

    def edge_features(self, observations: pd.DataFrame | None = None) -> np.ndarray:
        part = self.frame if observations is None else observations
        numeric = part[self.edge_numeric].astype(float)
        missing = numeric[["distance_km"]].isna().astype(float).to_numpy()
        numeric = ((numeric.fillna(self.numeric_median) - self.numeric_mean) / self.numeric_std).to_numpy()
        platform = np.zeros((len(part), len(self.platforms)), dtype=np.float32)
        mapping = {value: i for i, value in enumerate(self.platforms)}
        for row, value in enumerate(part["platform"].astype(str)):
            if value in mapping:
                platform[row, mapping[value]] = 1.0
        return np.column_stack([numeric, missing, platform]).astype(np.float32)

    def node_features(self) -> np.ndarray:
        dimension = 4 + len(self.facilities) + len(self.locations)
        result = np.zeros((self.entities.node_count, dimension), dtype=np.float32)
        user_meta = self.frame.groupby("userId", sort=False).first()
        station_meta = self.frame.groupby("stationId", sort=False).first()
        for user in self.entities.users:
            idx = self.entities.user_to_index[user]
            result[idx, 0] = 1.0
            row = user_meta.loc[user]
            result[idx, 2] = float(row["managerVehicle"])
            result[idx, 3] = float(row["reportedZip"])
        facility_map = {value: i for i, value in enumerate(self.facilities)}
        location_map = {value: i for i, value in enumerate(self.locations)}
        for station in self.entities.stations:
            idx = self.entities.station_to_index[station]
            result[idx, 1] = 1.0
            row = station_meta.loc[station]
            facility = str(row["facilityType"])
            location = str(row["locationId"])
            if facility in facility_map:
                result[idx, 4 + facility_map[facility]] = 1.0
            if location in location_map:
                result[idx, 4 + len(self.facilities) + location_map[location]] = 1.0
        return result


def endpoint_arrays(frame: pd.DataFrame, entities: EntityIndex) -> tuple[np.ndarray, np.ndarray]:
    users = frame["userId"].astype(str).map(entities.user_to_index).to_numpy(dtype=np.int64)
    stations = frame["stationId"].astype(str).map(entities.station_to_index).to_numpy(dtype=np.int64)
    return users, stations


def normalized_adjacency(
    node_count: int,
    user_index: np.ndarray,
    station_index: np.ndarray,
    target: np.ndarray,
    graph_indices: np.ndarray,
    seed: int,
    shuffled: bool,
    energy_weighted: bool,
) -> np.ndarray:
    users = user_index[graph_indices].copy()
    stations = station_index[graph_indices].copy()
    if shuffled:
        stations = np.random.default_rng(seed + 1907).permutation(stations)
    counts = np.zeros((node_count, node_count), dtype=np.float32)
    energy_sums = np.zeros((node_count, node_count), dtype=np.float32)
    energies = target[graph_indices].astype(np.float32)
    np.add.at(counts, (users, stations), 1.0)
    np.add.at(counts, (stations, users), 1.0)
    np.add.at(energy_sums, (users, stations), energies)
    np.add.at(energy_sums, (stations, users), energies)
    if energy_weighted:
        pair_mean = np.divide(
            energy_sums, counts, out=np.zeros_like(energy_sums), where=counts > 0
        )
        scale = float(np.mean(energies)) or 1.0
        adjacency = np.log1p(counts) * pair_mean / scale
    else:
        adjacency = np.log1p(counts)
    degree = adjacency.sum(axis=1, keepdims=True)
    return np.divide(adjacency, degree, out=np.zeros_like(adjacency), where=degree > 0)


class SageLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_linear = nn.Linear(hidden, hidden)
        self.neighbour_linear = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.self_linear(hidden) + self.neighbour_linear(adjacency @ hidden))


class SelfLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(hidden, hidden)

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        del adjacency
        return torch.relu(self.linear(hidden))


class SessionEdgeRegressor(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, graph: bool, hidden: int = 40):
        super().__init__()
        self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        layer = SageLayer if graph else SelfLayer
        self.layers = nn.ModuleList([layer(hidden), layer(hidden)])
        self.decoder = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, 72),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(72, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        edge_features: torch.Tensor,
        users: torch.Tensor,
        stations: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.node_encoder(node_features)
        for layer in self.layers:
            hidden = layer(hidden, adjacency)
        joined = torch.cat([hidden[users], hidden[stations], edge_features], dim=1)
        return self.decoder(joined).squeeze(1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_neural_model(
    frame: pd.DataFrame,
    entities: EntityIndex,
    user_index: np.ndarray,
    station_index: np.ndarray,
    proper: np.ndarray,
    validation: np.ndarray,
    seed: int,
    graph: bool,
    shuffled: bool,
    energy_weighted: bool,
    max_epochs: int,
) -> int:
    seed_everything(seed)
    builder = GraphFeatureBuilder(frame, entities).fit(proper)
    node = torch.tensor(builder.node_features())
    edge = torch.tensor(builder.edge_features())
    target = frame["kwhTotal"].to_numpy(dtype=np.float32)
    adjacency = torch.tensor(
        normalized_adjacency(
            entities.node_count,
            user_index,
            station_index,
            target,
            proper,
            seed,
            shuffled,
            energy_weighted,
        )
    )
    users = torch.tensor(user_index)
    stations = torch.tensor(station_index)
    mean = float(target[proper].mean())
    std = float(target[proper].std()) or 1.0
    target_z = torch.tensor((target - mean) / std)
    proper_t = torch.tensor(proper, dtype=torch.long)
    validation_t = torch.tensor(validation, dtype=torch.long)

    model = SessionEdgeRegressor(node.shape[1], edge.shape[1], graph=graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=2e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.50)
    best_rmse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            node,
            adjacency,
            edge[proper_t],
            users[proper_t],
            stations[proper_t],
        )
        loss = loss_fn(prediction, target_z[proper_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_z = model(
                node,
                adjacency,
                edge[validation_t],
                users[validation_t],
                stations[validation_t],
            )
            val = torch.clamp(mean + std * val_z, min=0.0)
            truth = torch.tensor(target[validation], dtype=torch.float32)
            rmse = float(torch.sqrt(torch.mean((truth - val) ** 2)))
        if rmse < best_rmse - 1e-5:
            best_rmse = rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 70 and epoch >= 100:
            break
    model.load_state_dict(best_state)
    return best_epoch


def refit_predict_neural(
    frame: pd.DataFrame,
    entities: EntityIndex,
    user_index: np.ndarray,
    station_index: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    graph: bool,
    shuffled: bool,
    energy_weighted: bool,
    epochs: int,
    test_frame: pd.DataFrame | None = None,
) -> tuple[np.ndarray, int, float]:
    seed_everything(seed)
    builder = GraphFeatureBuilder(frame, entities).fit(train)
    node = torch.tensor(builder.node_features())
    edge = torch.tensor(builder.edge_features())
    target = frame["kwhTotal"].to_numpy(dtype=np.float32)
    adjacency = torch.tensor(
        normalized_adjacency(
            entities.node_count,
            user_index,
            station_index,
            target,
            train,
            seed,
            shuffled,
            energy_weighted,
        )
    )
    users = torch.tensor(user_index)
    stations = torch.tensor(station_index)
    mean = float(target[train].mean())
    std = float(target[train].std()) or 1.0
    target_z = torch.tensor((target - mean) / std)
    train_t = torch.tensor(train, dtype=torch.long)
    test_t = torch.tensor(test, dtype=torch.long)

    model = SessionEdgeRegressor(node.shape[1], edge.shape[1], graph=graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=2e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.50)
    started = time.perf_counter()
    for _ in range(max(1, epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            node,
            adjacency,
            edge[train_t],
            users[train_t],
            stations[train_t],
        )
        loss = loss_fn(prediction, target_z[train_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    fit_seconds = time.perf_counter() - started
    model.eval()
    edge_test = edge[test_t] if test_frame is None else torch.tensor(builder.edge_features(test_frame.loc[test]))
    with torch.no_grad():
        prediction_z = model(
            node,
            adjacency,
            edge_test,
            users[test_t],
            stations[test_t],
        )
        prediction = torch.clamp(mean + std * prediction_z, min=0.0).numpy()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return prediction, parameters, fit_seconds


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0.2,
    )


def history_statistics(
    frame: pd.DataFrame, train: np.ndarray, test: np.ndarray,
    chronological: bool, alpha: float = 5.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal history for temporal training rows and LOO history otherwise."""
    target = "kwhTotal"
    global_mean = float(frame.loc[train, target].mean())
    train_output = pd.DataFrame(index=train)
    test_output = pd.DataFrame(index=test)
    if chronological:
        events = frame.loc[train].sort_values("end_timestamp", kind="mergesort")
        queries = frame.loc[train].sort_values("timestamp", kind="mergesort")
        n_prior = np.searchsorted(events["end_timestamp"], queries["timestamp"], side="left")
        totals = np.r_[0.0, events[target].to_numpy().cumsum()][n_prior]
        prior = np.divide(totals, n_prior, out=np.zeros(len(queries)), where=n_prior > 0)
    else:
        prior = (float(frame.loc[train, target].sum()) - frame.loc[train, target]) / (len(train) - 1)
    for label, columns in {
        "user": ["userId"],
        "station": ["stationId"],
        "pair": ["userId", "stationId"],
    }.items():
        part = frame.loc[train, columns + [target]].copy()
        stats = part.groupby(columns, dropna=False)[target].agg(["sum", "count"])
        if chronological:
            group = events.groupby(columns, dropna=False)
            running = events[[*columns, "end_timestamp"]].assign(
                count=group.cumcount() + 1, total=group[target].cumsum()
            )
            history = pd.merge_asof(
                queries[[*columns, "timestamp"]], running,
                by=columns, left_on="timestamp", right_on="end_timestamp",
                allow_exact_matches=False,
            )[["count", "total"]].fillna(0.0)
            counts = pd.Series(history["count"].to_numpy(), index=queries.index)
            means = pd.Series(
                (history["total"].to_numpy() + alpha * prior) / (history["count"].to_numpy() + alpha),
                index=queries.index,
            )
        else:
            train_lookup = part.join(stats, on=columns)
            counts = train_lookup["count"] - 1
            means = (train_lookup["sum"] - train_lookup[target] + alpha * prior) / (counts + alpha)
        train_output[f"history_{label}_count"] = counts
        train_output[f"history_{label}_mean"] = means
        test_lookup = frame.loc[test, columns].join(stats, on=columns)
        count = test_lookup["count"].fillna(0.0)
        total = test_lookup["sum"].fillna(0.0)
        test_output[f"history_{label}_count"] = count.to_numpy()
        test_output[f"history_{label}_mean"] = (
            (total + alpha * global_mean) / (count + alpha)
        ).to_numpy()
    count_columns = [column for column in train_output if column.endswith("_count")]
    train_output[count_columns] = np.log1p(train_output[count_columns])
    test_output[count_columns] = np.log1p(test_output[count_columns])
    return train_output, test_output


def predict_extra_trees(
    frame: pd.DataFrame,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    personalized: bool,
    history: bool,
    chronological: bool = False,
    test_frame: pd.DataFrame | None = None,
) -> tuple[np.ndarray, int, float]:
    work = frame.copy()
    base_numeric = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "distance_km",
        "managerVehicle",
        "reportedZip",
    ]
    categorical = ["platform", "facilityType", "locationId", "stationId"]
    if personalized:
        categorical.append("userId")
    if history:
        train_history, test_history = history_statistics(frame, train, test, chronological)
        for column in train_history:
            work.loc[train, column] = train_history[column]
            work.loc[test, column] = test_history[column]
        base_numeric += list(train_history.columns)
    model = Pipeline(
        [
            ("preprocess", make_preprocessor(base_numeric, categorical)),
            (
                "regressor",
                ExtraTreesRegressor(
                    n_estimators=TREE_COUNT,
                    min_samples_leaf=2,
                    max_features=1.0,
                    random_state=seed,
                    n_jobs=2,
                ),
            ),
        ]
    )
    columns = base_numeric + categorical
    started = time.perf_counter()
    model.fit(work.loc[train, columns], work.loc[train, "kwhTotal"])
    fit_seconds = time.perf_counter() - started
    evaluation = work.loc[test] if test_frame is None else test_frame.loc[test]
    prediction = np.clip(model.predict(evaluation[columns]), 0.0, None)
    parameters = sum(tree.tree_.node_count for tree in model.named_steps["regressor"].estimators_)
    return prediction, parameters, fit_seconds


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = truth - prediction
    under = np.clip(residual, 0.0, None)
    return {
        "mae_kwh": float(mean_absolute_error(truth, prediction)),
        "rmse_kwh": float(math.sqrt(mean_squared_error(truth, prediction))),
        "r2": float(r2_score(truth, prediction)),
        "wape_pct": 100.0 * float(np.abs(residual).sum() / np.abs(truth).sum()),
        "underforecast_rate_pct": 100.0 * float(np.mean(residual > 0.0)),
        "q95_underforecast_kwh": float(np.quantile(under, 0.95)),
        "q95_absolute_error_kwh": float(np.quantile(np.abs(residual), 0.95)),
    }


def history_counts(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> pd.DataFrame:
    result = pd.DataFrame(index=test)
    for label, columns in {
        "user": ["userId"],
        "station": ["stationId"],
        "pair": ["userId", "stationId"],
    }.items():
        counts = frame.loc[train].groupby(columns, dropna=False).size().rename("count")
        result[f"prior_{label}_sessions"] = (
            frame.loc[test, columns].join(counts, on=columns)["count"].fillna(0).to_numpy()
        )
    return result


def split_diagnostics(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> dict[str, float]:
    train_users = set(frame.loc[train, "userId"])
    train_stations = set(frame.loc[train, "stationId"])
    train_pairs = set(map(tuple, frame.loc[train, ["userId", "stationId"]].to_numpy()))
    test_pairs = list(map(tuple, frame.loc[test, ["userId", "stationId"]].to_numpy()))
    return {
        "n_train": len(train),
        "n_test": len(test),
        "train_unique_pairs": len(train_pairs),
        "test_unseen_user_pct": 100.0 * float(np.mean(~frame.loc[test, "userId"].isin(train_users))),
        "test_unseen_station_pct": 100.0 * float(np.mean(~frame.loc[test, "stationId"].isin(train_stations))),
        "test_unseen_pair_pct": 100.0 * float(np.mean([pair not in train_pairs for pair in test_pairs])),
    }


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "mae_kwh",
        "rmse_kwh",
        "r2",
        "wape_pct",
        "underforecast_rate_pct",
        "q95_underforecast_kwh",
        "q95_absolute_error_kwh",
        "fit_seconds",
        "model_parameters_or_nodes",
        "selected_epochs",
    ]
    group = results.groupby(["protocol", "model"], sort=False)[metric_columns]
    return group.mean().add_suffix("_mean").join(
        group.std(ddof=1).fillna(0.0).add_suffix("_std")
    ).reset_index()


def cold_start_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    part = predictions[predictions["protocol"].eq("chronological")].copy()
    bins = [-1, 0, 4, 19, np.inf]
    labels = ["0", "1--4", "5--19", "$\\geq$20"]
    part["user_history_bin"] = pd.cut(
        part["prior_user_sessions"], bins=bins, labels=labels
    )
    selected = ["ContextExtraTrees", "HistoryExtraTrees", "EdgeMLP", "EnergySAGE"]
    rows = []
    for (model, bucket), group in part[part["model"].isin(selected)].groupby(
        ["model", "user_history_bin"], observed=True
    ):
        rows.append(
            {
                "model": model,
                "user_history_bin": str(bucket),
                "n": len(group),
                "mae_kwh": float(np.mean(np.abs(group["actual_kwh"] - group["predicted_kwh"]))),
                "rmse_kwh": float(
                    np.sqrt(np.mean((group["actual_kwh"] - group["predicted_kwh"]) ** 2))
                ),
            }
        )
    return pd.DataFrame(rows)


def relationship_familiarity_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the fixed future by training-graph familiarity.

    The chronological test rows are identical across seeds. Predictions are
    averaged over seeds before metrics are computed, so neither repeated rows
    nor repeated training runs are treated as new observations.
    """
    part = predictions[predictions["protocol"].eq("chronological")].copy()
    averaged = (
        part.groupby(["row_index", "model"], as_index=False)
        .agg(
            actual_kwh=("actual_kwh", "first"),
            predicted_kwh=("predicted_kwh", "mean"),
            prior_user_sessions=("prior_user_sessions", "first"),
            prior_station_sessions=("prior_station_sessions", "first"),
            prior_pair_sessions=("prior_pair_sessions", "first"),
            seeds_averaged=("seed", "nunique"),
        )
    )
    pair_seen = averaged["prior_pair_sessions"] > 0
    user_seen = averaged["prior_user_sessions"] > 0
    station_seen = averaged["prior_station_sessions"] > 0
    averaged["relationship_stratum"] = np.select(
        [
            pair_seen,
            ~pair_seen & user_seen & station_seen,
            ~user_seen & station_seen,
            user_seen & ~station_seen,
        ],
        [
            "familiar_pair",
            "new_pair_known_nodes",
            "unseen_user_known_station",
            "known_user_unseen_station",
        ],
        default="both_unseen",
    )
    rows = []
    for (model, stratum), group in averaged.groupby(
        ["model", "relationship_stratum"], sort=False
    ):
        error = group["predicted_kwh"] - group["actual_kwh"]
        rows.append(
            {
                "model": model,
                "relationship_stratum": stratum,
                "n_unique_test_sessions": int(len(group)),
                "seeds_averaged": int(group["seeds_averaged"].iloc[0]),
                "mae_kwh": float(np.mean(np.abs(error))),
                "rmse_kwh": float(np.sqrt(np.mean(error**2))),
                "mean_bias_pred_minus_actual_kwh": float(np.mean(error)),
                "q95_underforecast_kwh": float(
                    np.quantile(np.maximum(-error, 0.0), 0.95)
                ),
            }
        )
    return pd.DataFrame(rows)


def target_strata_summary(
    predictions: pd.DataFrame, frame: pd.DataFrame
) -> pd.DataFrame:
    """Post-hoc conditional-error audit using training-target quantiles only."""
    part = predictions[predictions["protocol"].eq("chronological")].copy()
    averaged = (
        part.groupby(["row_index", "model"], as_index=False)
        .agg(
            actual_kwh=("actual_kwh", "first"),
            predicted_kwh=("predicted_kwh", "mean"),
            seeds_averaged=("seed", "nunique"),
        )
    )
    cut = int(math.floor(0.8 * len(frame)))
    q50, q75, q90 = np.quantile(
        frame.loc[: cut - 1, "kwhTotal"].to_numpy(dtype=float), [0.50, 0.75, 0.90]
    )
    labels = ["at_or_below_q50", "q50_to_q75", "q75_to_q90", "above_q90"]
    averaged["training_target_stratum"] = pd.cut(
        averaged["actual_kwh"],
        bins=[-np.inf, q50, q75, q90, np.inf],
        labels=labels,
        include_lowest=True,
    )
    rows = []
    for (model, stratum), group in averaged.groupby(
        ["model", "training_target_stratum"], observed=True, sort=False
    ):
        error = group["predicted_kwh"] - group["actual_kwh"]
        rows.append(
            {
                "model": model,
                "training_target_stratum": str(stratum),
                "n_unique_test_sessions": int(len(group)),
                "seeds_averaged": int(group["seeds_averaged"].iloc[0]),
                "training_q50_kwh": float(q50),
                "training_q75_kwh": float(q75),
                "training_q90_kwh": float(q90),
                "mae_kwh": float(np.mean(np.abs(error))),
                "rmse_kwh": float(np.sqrt(np.mean(error**2))),
                "mean_bias_pred_minus_actual_kwh": float(np.mean(error)),
                "underforecast_rate_pct": float(100.0 * np.mean(error < 0.0)),
                "q95_underforecast_kwh": float(
                    np.quantile(np.maximum(-error, 0.0), 0.95)
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_workplace(args.workplace_data)
    entities = make_entity_index(frame)
    user_index, station_index = endpoint_arrays(frame, entities)
    protocols = ["random_session", "chronological", "unseen_user", "unseen_station"]
    repeats = 1 if args.quick else REPEATS
    max_epochs = 140 if args.quick else 700
    result_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []
    diagnostic_rows: list[dict] = []

    for protocol in protocols:
        for repeat in range(repeats):
            seed = SEED + repeat
            train, test = outer_split(frame, protocol, seed)
            proper, validation = validation_split(frame, train, protocol, seed)
            diagnostic = split_diagnostics(frame, train, test)
            diagnostic.update({"protocol": protocol, "seed": seed})
            diagnostic_rows.append(diagnostic)
            history = history_counts(frame, train, test)
            truth = frame.loc[test, "kwhTotal"].to_numpy(dtype=float)

            model_specs = [
                ("ContextExtraTrees", False, False),
                ("PersonalizedExtraTrees", True, False),
                ("HistoryExtraTrees", False, True),
            ]
            for model_name, personalized, use_history in model_specs:
                prediction, parameters, fit_seconds = predict_extra_trees(
                    frame, train, test, seed, personalized, use_history,
                    chronological=(protocol == "chronological"),
                )
                row = metrics(truth, prediction)
                row.update(
                    {
                        "protocol": protocol,
                        "model": model_name,
                        "seed": seed,
                        "n_train": len(train),
                        "n_test": len(test),
                        "selected_epochs": 0,
                        "fit_seconds": fit_seconds,
                        "model_parameters_or_nodes": parameters,
                    }
                )
                result_rows.append(row)
                pred = pd.DataFrame(
                    {
                        "row_index": test,
                        "timestamp": frame.loc[test, "timestamp"].astype(str).to_numpy(),
                        "actual_kwh": truth,
                        "predicted_kwh": prediction,
                        "protocol": protocol,
                        "model": model_name,
                        "seed": seed,
                    }
                )
                pred = pred.join(history.reset_index(drop=True))
                prediction_rows.append(pred)
                print(protocol, seed, model_name, f"RMSE={row['rmse_kwh']:.3f}", flush=True)

            neural_specs = [
                ("EdgeMLP", False, False, False),
                ("CountSAGE", True, False, False),
                ("EnergySAGE", True, False, True),
                ("ShuffledEnergySAGE", True, True, True),
            ]
            for model_name, use_graph, shuffled, energy_weighted in neural_specs:
                selected_epochs = fit_neural_model(
                    frame,
                    entities,
                    user_index,
                    station_index,
                    proper,
                    validation,
                    seed,
                    use_graph,
                    shuffled,
                    energy_weighted,
                    max_epochs,
                )
                prediction, parameters, fit_seconds = refit_predict_neural(
                    frame,
                    entities,
                    user_index,
                    station_index,
                    train,
                    test,
                    seed,
                    use_graph,
                    shuffled,
                    energy_weighted,
                    selected_epochs,
                )
                row = metrics(truth, prediction)
                row.update(
                    {
                        "protocol": protocol,
                        "model": model_name,
                        "seed": seed,
                        "n_train": len(train),
                        "n_test": len(test),
                        "selected_epochs": selected_epochs,
                        "fit_seconds": fit_seconds,
                        "model_parameters_or_nodes": parameters,
                    }
                )
                result_rows.append(row)
                pred = pd.DataFrame(
                    {
                        "row_index": test,
                        "timestamp": frame.loc[test, "timestamp"].astype(str).to_numpy(),
                        "actual_kwh": truth,
                        "predicted_kwh": prediction,
                        "protocol": protocol,
                        "model": model_name,
                        "seed": seed,
                    }
                )
                pred = pred.join(history.reset_index(drop=True))
                prediction_rows.append(pred)
                print(
                    protocol,
                    seed,
                    model_name,
                    f"epochs={selected_epochs}",
                    f"RMSE={row['rmse_kwh']:.3f}",
                    flush=True,
                )

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    summary = summarize(results)
    diagnostics = pd.DataFrame(diagnostic_rows)
    cold_start = cold_start_summary(predictions)
    relationship_familiarity = relationship_familiarity_summary(predictions)
    target_strata = target_strata_summary(predictions, frame)

    results.to_csv(args.output_dir / "graph_protocol_results.csv", index=False)
    summary.to_csv(args.output_dir / "graph_protocol_summary.csv", index=False)
    predictions.to_csv(args.output_dir / "graph_predictions.csv", index=False)
    diagnostics.to_csv(args.output_dir / "graph_split_diagnostics.csv", index=False)
    cold_start.to_csv(args.output_dir / "cold_start_summary.csv", index=False)
    relationship_familiarity.to_csv(
        args.output_dir / "relationship_familiarity_summary.csv", index=False
    )
    target_strata.to_csv(args.output_dir / "target_strata_summary.csv", index=False)
    manifest = {
        "seed": SEED,
        "repeats": repeats,
        "input": str(args.workplace_data),
        "input_sha256": sha256(args.workplace_data),
        "sessions": len(frame),
        "users": len(entities.users),
        "stations": len(entities.stations),
        "unique_user_station_pairs": int(
            frame[["userId", "stationId"]].drop_duplicates().shape[0]
        ),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
    }
    (args.output_dir / "graph_run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
