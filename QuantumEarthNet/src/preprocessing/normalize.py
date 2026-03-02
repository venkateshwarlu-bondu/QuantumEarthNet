from __future__ import annotations
from dataclasses import dataclass
import xarray as xr

@dataclass
class NormStats:
    mean: xr.Dataset
    std: xr.Dataset

def compute_zscore_stats(ds: xr.Dataset, time_slice: slice, var_names: list[str]) -> NormStats:
    sub = ds[var_names].sel(time=time_slice)
    mean = sub.mean(dim="time", skipna=True)
    std = sub.std(dim="time", skipna=True)
    std = std.where(std > 0, 1.0)
    return NormStats(mean=mean, std=std)

def apply_zscore(ds: xr.Dataset, stats: NormStats, var_names: list[str]) -> xr.Dataset:
    out = ds.copy()
    for v in var_names:
        out[v] = (out[v] - stats.mean[v]) / stats.std[v]
    return out
