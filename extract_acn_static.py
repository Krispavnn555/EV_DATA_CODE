#!/usr/bin/env python3
"""Create a session-level table from the ACN-Data-Static repository.

The upstream repository stores one gzip-compressed CSV per charging session.
This script extracts only non-identifying session summaries. It does not copy or
redistribute the upstream time-series files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


START_RE = re.compile(
    r"^(?P<station>.+)-(?P<start>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:-\d+)?)\.csv\.gz$"
)


def _as_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _summarize(path_text: str, root_text: str, early_minutes: int) -> dict | None:
    path = Path(path_text)
    root = Path(root_text)
    match = START_RE.match(path.name)
    if match is None:
        return None

    rel = path.relative_to(root)
    site_group = rel.parts[0]
    garage = rel.parts[1]
    station = f"{site_group}/{garage}/{match.group('station')}"

    first_timestamp: datetime | None = None
    last_timestamp_text: str | None = None
    early_cutoff: datetime | None = None
    final_energy = math.nan
    initial_energy = math.nan
    early_energy = math.nan
    early_power_sum = 0.0
    early_power_count = 0
    peak_power = math.nan
    rows = 0
    energy_resets = 0
    early_energy_resets = 0
    previous_energy = math.nan
    early_window_open = True

    try:
        with gzip.open(path, "rt", newline="", errors="replace") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if not header or "Energy Delivered (kWh)" not in header:
                return None
            energy_idx = header.index("Energy Delivered (kWh)")
            power_idx = header.index("Power (kW)") if "Power (kW)" in header else None

            for row in reader:
                if not row:
                    continue
                rows += 1
                timestamp_text = row[0]
                if first_timestamp is None:
                    first_timestamp = _parse_iso(timestamp_text)
                    early_cutoff = first_timestamp + timedelta(minutes=early_minutes)
                # Parsing every timestamp would dominate runtime. Parse only
                # while the early feature window remains open; retain the last
                # timestamp as text and parse it once after the scan.
                last_timestamp_text = timestamp_text
                current_timestamp = None
                if early_window_open:
                    current_timestamp = _parse_iso(timestamp_text)
                    if current_timestamp > early_cutoff:
                        early_window_open = False

                energy = _as_float(row[energy_idx]) if energy_idx < len(row) else math.nan
                if math.isfinite(energy):
                    if not math.isfinite(initial_energy):
                        initial_energy = energy
                    if math.isfinite(previous_energy) and energy < previous_energy - 0.05:
                        energy_resets += 1
                        if early_window_open:
                            early_energy_resets += 1
                    previous_energy = energy
                    final_energy = energy if not math.isfinite(final_energy) else max(final_energy, energy)
                    if early_window_open and current_timestamp is not None:
                        early_energy = energy if not math.isfinite(early_energy) else max(early_energy, energy)

                if power_idx is not None and power_idx < len(row):
                    power = _as_float(row[power_idx])
                    if math.isfinite(power):
                        peak_power = power if not math.isfinite(peak_power) else max(peak_power, power)
                        if early_window_open and current_timestamp is not None:
                            early_power_sum += power
                            early_power_count += 1
    except (OSError, UnicodeError, csv.Error, ValueError):
        return None

    if first_timestamp is None or last_timestamp_text is None or not math.isfinite(final_energy):
        return None

    last_timestamp = _parse_iso(last_timestamp_text)
    duration_hours = (last_timestamp - first_timestamp).total_seconds() / 3600.0
    return {
        "source_file": rel.as_posix(),
        "site_group": site_group,
        "garage": garage,
        "station_id": station,
        "start_timestamp": first_timestamp.isoformat(),
        "end_timestamp": last_timestamp.isoformat(),
        "connection_hours": duration_hours,
        "energy_kwh": final_energy,
        "initial_energy_kwh": initial_energy,
        "energy_reset_count": energy_resets,
        "early_energy_reset_count": early_energy_resets,
        f"energy_{early_minutes}min_kwh": early_energy,
        f"mean_power_{early_minutes}min_kw": (
            early_power_sum / early_power_count if early_power_count else math.nan
        ),
        "peak_power_kw": peak_power,
        "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True, help="ACN-Data-Static checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--early-minutes", type=int, default=5)
    args = parser.parse_args()

    root = args.repo / "time series data"
    paths = sorted(root.rglob("*.csv.gz"))
    if not paths:
        raise SystemExit(f"No .csv.gz files found below {root}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(
            pool.map(
                _summarize,
                map(str, paths),
                [str(root)] * len(paths),
                [args.early_minutes] * len(paths),
                chunksize=32,
            )
        )

    frame = pd.DataFrame(row for row in rows if row is not None)
    frame = frame.sort_values(["start_timestamp", "station_id"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame):,} usable sessions to {args.output}")


if __name__ == "__main__":
    main()
