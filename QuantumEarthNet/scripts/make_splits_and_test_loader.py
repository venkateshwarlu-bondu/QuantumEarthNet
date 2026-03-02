from __future__ import annotations
from pathlib import Path
import yaml
import xarray as xr
from torch.utils.data import DataLoader

from src.datasets.windowing import WindowSpec, SplitRanges, build_time_index, build_splits
from src.datasets.qen_dataset import QENDataConfig, QuantumEarthNetDataset

def main():
    cfg = yaml.safe_load(open("configs/default.yaml", "r", encoding="utf-8"))
    zarr_path = str(Path(cfg["paths"]["interim_dir"]) / cfg["output"]["merged_zarr"])
    ds = xr.open_zarr(zarr_path, consolidated=False)
    times = build_time_index(ds["time"].values)
    spec = WindowSpec(L=7, H=7)
    splits = SplitRanges(
        train=(cfg["time"]["train_start"], cfg["time"]["train_end"]),
        val=(cfg["time"]["val_start"], cfg["time"]["val_end"]),
        test=(cfg["time"]["test_start"], cfg["time"]["test_end"]),
    )
    idx = build_splits(times, splits, spec)

    var_order = [v for v in ["t2m", "u10", "v10", "tp", "sst"] if v in ds.data_vars]
    data_cfg = QENDataConfig(
        zarr_path=zarr_path,
        var_order=var_order,
        patch_size=10,
        L=spec.L,
        H=spec.H,
        return_grids=False,
    )
    train_ds = QuantumEarthNetDataset(data_cfg, idx["train"][:32])
    loader = DataLoader(train_ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    print("x_tokens:", batch["x_tokens"].shape)
    print("y_tokens:", batch["y_tokens"].shape)

if __name__ == "__main__":
    main()
