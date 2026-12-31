"""Completion-aware partitions for offline charging-session backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def completed_before(
    frame: pd.DataFrame,
    candidates: np.ndarray,
    next_rows: np.ndarray,
    timestamp: str = "timestamp",
) -> np.ndarray:
    """Keep only training labels already observable at the next block's first arrival."""
    cutoff = frame.loc[next_rows, timestamp].min()
    return candidates[frame.loc[candidates, "end_timestamp"].lt(cutoff).to_numpy()]
