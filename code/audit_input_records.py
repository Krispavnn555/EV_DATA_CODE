"""Check record uniqueness and the graph's static-descriptor assumption."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_analysis import load_acn, load_workplace_norms
from temporal import completed_before


def audit(workplace: Path, acn: Path) -> pd.DataFrame:
    datasets = (
        (load_workplace_norms(workplace), "sessionId", "stationId"),
        (load_acn(acn), "source_file", "station_id"),
    )
    records = []
    for dataset, identity, station in datasets:
        frame = dataset.frame.sort_values(["timestamp"], kind="stable")
        cut = len(frame) * 4 // 5
        eligible = completed_before(frame, frame.index[:cut], frame.index[cut:])
        records.append({
            "dataset": dataset.name,
            "n_sessions": len(frame),
            "duplicate_identifiers": frame.duplicated(identity).sum(),
            "duplicate_station_start_end": frame.duplicated(
                [station, "timestamp", "end_timestamp"]
            ).sum(),
            "fixed_future_n": len(frame) - cut,
            "open_labels_at_fixed_origin": cut - len(eligible),
        })
    work = datasets[0][0].frame
    for entity, descriptors in (
        ("userId", ["managerVehicle", "reportedZip"]),
        ("stationId", ["facilityType", "locationId"]),
    ):
        if work.groupby(entity)[descriptors].nunique(dropna=False).gt(1).any().any():
            raise ValueError(f"The static descriptors vary within {entity}")
    return pd.DataFrame.from_records(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workplace-data", type=Path, required=True)
    parser.add_argument("--acn-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.workplace_data, args.acn_summary).to_csv(args.output, index=False)
