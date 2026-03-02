from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class WindowSpec:
    L: int
    H: int

@dataclass(frozen=True)
class SplitRanges:
    train: tuple[str, str]
    val: tuple[str, str]
    test: tuple[str, str]

def build_time_index(time_values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(time_values))

def build_window_start_indices(times: pd.DatetimeIndex, start: str, end: str, spec: WindowSpec) -> np.ndarray:
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    n = len(times)
    idx = np.arange(n)
    t_min = (spec.L - 1)
    t_max = n - spec.H - 1
    idx = idx[(idx >= t_min) & (idx <= t_max)]
    ok = (times[idx - (spec.L - 1)] >= start_dt) & (times[idx + spec.H] <= end_dt)
    return idx[ok].astype(np.int64)

def build_splits(times: pd.DatetimeIndex, splits: SplitRanges, spec: WindowSpec) -> dict[str, np.ndarray]:
    return {
        "train": build_window_start_indices(times, splits.train[0], splits.train[1], spec),
        "val":   build_window_start_indices(times, splits.val[0], splits.val[1], spec),
        "test":  build_window_start_indices(times, splits.test[0], splits.test[1], spec),
    }
