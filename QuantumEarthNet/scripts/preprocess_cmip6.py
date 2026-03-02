from __future__ import annotations
from pathlib import Path
import yaml
import numpy as np
import xarray as xr

from src.preprocessing.regrid import make_target_grid, regrid_to_target

CMIP6_TO_QEN = {
    "tas": "t2m",
    "uas": "u10",
    "vas": "v10",
    "pr":  "tp",
    "tos": "sst",
}

def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def open_cmip6_raw(raw_dir: Path) -> xr.Dataset:
    files = sorted(raw_dir.glob("*.nc"))
    if not files:
        raise FileNotFoundError("No CMIP6 NetCDF files found in data/raw/cmip6/")
    ds = xr.open_mfdataset(files, combine="by_coords", parallel=True, chunks={"time": 365})
    if "latitude" in ds.coords: ds = ds.rename({"latitude": "lat"})
    if "longitude" in ds.coords: ds = ds.rename({"longitude": "lon"})
    return ds

def ensure_lon_0_360(ds: xr.Dataset) -> xr.Dataset:
    if "lon" not in ds.coords:
        return ds
    if np.nanmin(ds["lon"].values) < 0:
        ds = ds.assign_coords(lon=((ds["lon"] + 360) % 360)).sortby("lon")
    return ds

def to_daily(ds: xr.Dataset) -> xr.Dataset:
    # pr: kg m-2 s-1 -> mm/day by *86400; others mean
    out = {}
    for v in ds.data_vars:
        if v == "pr":
            out[v] = ds[v].resample(time="1D").mean() * 86400.0
        else:
            out[v] = ds[v].resample(time="1D").mean()
    return xr.Dataset(out).sortby("time")

def select_and_rename(ds: xr.Dataset) -> xr.Dataset:
    present = [v for v in CMIP6_TO_QEN if v in ds.data_vars]
    if not present:
        raise KeyError(f"No expected CMIP6 vars present. Found: {list(ds.data_vars)}")
    ds = ds[present].rename({v: CMIP6_TO_QEN[v] for v in present})
    return ds

def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"]) / "cmip6"
    interim_dir = Path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    grid_cfg = cfg["grid"]
    target_grid = make_target_grid(
        lat_min=grid_cfg["lat_min"], lat_max=grid_cfg["lat_max"],
        lon_min=grid_cfg["lon_min"], lon_max=grid_cfg["lon_max"],
        dlat=grid_cfg["dlat"], dlon=grid_cfg["dlon"],
    )

    ds = open_cmip6_raw(raw_dir)
    ds = ensure_lon_0_360(ds)
    ds = select_and_rename(ds)
    ds = to_daily(ds)

    tcfg = cfg["time"]
    ds = ds.sel(time=slice(tcfg["train_start"], tcfg["test_end"]))

    ds_rg = regrid_to_target(ds, target_grid, periodic=grid_cfg["periodic"], method="bilinear")

    # Apply ERA5 normalization stats if available
    era5_stats_path = interim_dir / "era5_norm_stats.zarr"
    if era5_stats_path.exists():
        stats = xr.open_zarr(era5_stats_path, consolidated=False)
        mean_arr = stats["mean"]
        std_arr = stats["std"]
        for v in ds_rg.data_vars:
            if "variable" in mean_arr.dims and v in mean_arr["variable"].values:
                m = mean_arr.sel(variable=v)
                s = std_arr.sel(variable=v)
                ds_rg[v] = (ds_rg[v] - m) / xr.where(s > 0, s, 1.0)
            else:
                print(f"[WARN] No ERA5 stats for {v}; leaving as-is.")

    out_path = interim_dir / "cmip6_1deg_daily.zarr"
    print(f"Writing CMIP6 Zarr: {out_path}")
    ds_rg.to_zarr(out_path, mode="w")
    print("CMIP6 preprocessing complete.")

if __name__ == "__main__":
    main()
