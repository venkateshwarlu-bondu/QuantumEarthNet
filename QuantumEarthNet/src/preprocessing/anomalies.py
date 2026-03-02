from __future__ import annotations
import xarray as xr

def climatology_dayofyear(ds: xr.Dataset, var_names: list[str], time_slice: slice) -> xr.Dataset:
    sub = ds[var_names].sel(time=time_slice)
    return sub.groupby("time.dayofyear").mean("time", skipna=True)

def apply_dayofyear_anomaly(ds: xr.Dataset, clim: xr.Dataset, var_names: list[str]) -> xr.Dataset:
    out = ds.copy()
    for v in var_names:
        out[v] = out[v].groupby("time.dayofyear") - clim[v]
    return out
