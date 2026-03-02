from __future__ import annotations
from pathlib import Path
import torch
import xarray as xr
import numpy as np

def main():
    cmip6_zarr = "data/interim/cmip6_1deg_daily.zarr"
    ds = xr.open_zarr(cmip6_zarr, consolidated=False)
    var_order = [v for v in ["t2m", "u10", "v10", "tp", "sst"] if v in ds.data_vars]
    means, stds = [], []
    for v in var_order:
        arr = ds[v].values
        means.append(np.nanmean(arr))
        stds.append(np.nanstd(arr) + 1e-6)
    ref_mean = torch.tensor(means, dtype=torch.float32).view(1,1,1,1,len(var_order))
    ref_std  = torch.tensor(stds, dtype=torch.float32).view(1,1,1,1,len(var_order))
    Path("runs").mkdir(exist_ok=True)
    torch.save({"ref_mean": ref_mean, "ref_std": ref_std, "var_order": var_order}, "runs/cmip6_ref_stats.pt")
    print("Saved runs/cmip6_ref_stats.pt with vars:", var_order)

if __name__ == "__main__":
    main()
