from __future__ import annotations
from pathlib import Path
import yaml
import xarray as xr
import pandas as pd

from src.preprocessing.regrid import make_target_grid, regrid_to_target
from src.preprocessing.normalize import compute_zscore_stats, apply_zscore

def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def open_era5_raw(raw_dir: Path) -> xr.Dataset:
    files = sorted(raw_dir.glob("era5_single_*.nc"))
    if not files:
        raise FileNotFoundError("No ERA5 raw files found. Run scripts/download_era5.py first.")
    ds = xr.open_mfdataset(files, combine="by_coords", parallel=True, chunks={"time": 24 * 30})
    if "latitude" in ds.coords:
        ds = ds.rename({"latitude": "lat"})
    if "longitude" in ds.coords:
        ds = ds.rename({"longitude": "lon"})
    return ds

def era5_hourly_to_daily(ds: xr.Dataset, agg_map: dict) -> xr.Dataset:
    daily_vars = {}
    short_map = {
        "2m_temperature": "t2m",
        "10m_u_component_of_wind": "u10",
        "10m_v_component_of_wind": "v10",
        "total_precipitation": "tp",
    }
    for var, how in agg_map.items():
        name = var if var in ds.data_vars else short_map.get(var, var)
        if name not in ds.data_vars:
            raise KeyError(f"ERA5 variable not found: {var} (resolved: {name})")
        if how == "mean":
            daily_vars[short_map.get(var, name)] = ds[name].resample(time="1D").mean()
        elif how == "sum":
            daily_vars[short_map.get(var, name)] = ds[name].resample(time="1D").sum()
        else:
            raise ValueError(f"Unknown aggregation: {how}")
    daily = xr.Dataset(daily_vars).sortby("time")
    return daily

def open_oisst_raw(raw_dir: Path) -> xr.Dataset:
    files = sorted(raw_dir.glob("*.nc"))
    if not files:
        raise FileNotFoundError("No OISST raw files found in data/raw/oisst/.")
    ds = xr.open_mfdataset(files, combine="by_coords", parallel=True, chunks={"time": 30})
    if "latitude" in ds.coords:
        ds = ds.rename({"latitude": "lat"})
    if "longitude" in ds.coords:
        ds = ds.rename({"longitude": "lon"})
    return ds

def slice_time(ds: xr.Dataset, start: str, end: str) -> xr.Dataset:
    return ds.sel(time=slice(start, end))

def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    interim_dir = Path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    grid_cfg = cfg["grid"]
    target_grid = make_target_grid(
        lat_min=grid_cfg["lat_min"], lat_max=grid_cfg["lat_max"],
        lon_min=grid_cfg["lon_min"], lon_max=grid_cfg["lon_max"],
        dlat=grid_cfg["dlat"], dlon=grid_cfg["dlon"],
    )

    # ERA5
    era5_raw = open_era5_raw(raw_dir / "era5")
    era5_daily = era5_hourly_to_daily(era5_raw, cfg["preprocessing"]["era5_daily_agg"])
    era5_daily_rg = regrid_to_target(era5_daily, target_grid, periodic=grid_cfg["periodic"], method="bilinear")

    tcfg = cfg["time"]
    era5_daily_rg = slice_time(era5_daily_rg, tcfg["train_start"], tcfg["test_end"])

    if cfg["preprocessing"]["normalization"] == "zscore":
        train_slice = slice(pd.to_datetime(tcfg["train_start"]), pd.to_datetime(tcfg["train_end"]))
        var_names = list(era5_daily_rg.data_vars)
        stats = compute_zscore_stats(era5_daily_rg, train_slice, var_names)
        era5_daily_rg = apply_zscore(era5_daily_rg, stats, var_names)
        stats_path = interim_dir / "era5_norm_stats.zarr"
        xr.Dataset({"mean": stats.mean.to_array(), "std": stats.std.to_array()}).to_zarr(stats_path, mode="w")

    era5_out = interim_dir / cfg["output"]["era5_zarr"]
    print(f"Writing ERA5 Zarr: {era5_out}")
    era5_daily_rg.to_zarr(era5_out, mode="w")

    # OISST
    oisst_raw = open_oisst_raw(raw_dir / "oisst")
    if "sst" not in oisst_raw.data_vars:
        raise KeyError("OISST 'sst' variable not found.")
    oisst = oisst_raw[["sst"]].sortby("time")
    oisst_rg = regrid_to_target(oisst, target_grid, periodic=grid_cfg["periodic"], method="bilinear")
    oisst_rg = slice_time(oisst_rg, tcfg["train_start"], tcfg["test_end"])

    if cfg["preprocessing"]["normalization"] == "zscore":
        train_slice = slice(pd.to_datetime(tcfg["train_start"]), pd.to_datetime(tcfg["train_end"]))
        stats_o = compute_zscore_stats(oisst_rg, train_slice, ["sst"])
        oisst_rg = apply_zscore(oisst_rg, stats_o, ["sst"])
        stats_path = interim_dir / "oisst_norm_stats.zarr"
        xr.Dataset({"mean": stats_o.mean.to_array(), "std": stats_o.std.to_array()}).to_zarr(stats_path, mode="w")

    oisst_out = interim_dir / cfg["output"]["oisst_zarr"]
    print(f"Writing OISST Zarr: {oisst_out}")
    oisst_rg.to_zarr(oisst_out, mode="w")

    merged = xr.merge([era5_daily_rg, oisst_rg], join="inner")
    merged_out = interim_dir / cfg["output"]["merged_zarr"]
    print(f"Writing merged Zarr: {merged_out}")
    merged.to_zarr(merged_out, mode="w")
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
