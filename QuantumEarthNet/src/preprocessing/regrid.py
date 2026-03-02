from __future__ import annotations
import numpy as np
import xarray as xr

def make_target_grid(lat_min=-89.5, lat_max=89.5, lon_min=0, lon_max=360, dlat=1.0, dlon=1.0) -> xr.Dataset:
    lats = np.arange(lat_min, lat_max + 1e-9, dlat)
    lons = np.arange(lon_min, lon_max, dlon)  # [0, 360)
    return xr.Dataset({"lat": (["lat"], lats), "lon": (["lon"], lons)})

def ensure_lon_0_360(ds: xr.Dataset) -> xr.Dataset:
    if "lon" not in ds.coords:
        return ds
    lon = ds["lon"].values
    if np.nanmin(lon) < 0:
        ds = ds.assign_coords(lon=((ds["lon"] + 360) % 360))
        ds = ds.sortby("lon")
    return ds

def regrid_to_target(ds: xr.Dataset, target_grid: xr.Dataset, periodic: bool = True, method: str = "bilinear") -> xr.Dataset:
    ds = ensure_lon_0_360(ds)
    try:
        import xesmf as xe  # type: ignore
        regridder = xe.Regridder(ds, target_grid, method=method, periodic=periodic, reuse_weights=False)
        out = regridder(ds)
        regridder.clean_weight_file()
        return out
    except Exception as e:
        print(f"[WARN] xESMF not available or failed ({e}); falling back to xarray.interp.")
        return ds.interp(lat=target_grid["lat"], lon=target_grid["lon"], method="linear")
