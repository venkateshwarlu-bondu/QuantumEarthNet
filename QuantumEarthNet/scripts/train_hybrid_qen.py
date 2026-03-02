from __future__ import annotations
from pathlib import Path
import yaml
import xarray as xr
import torch
from torch.utils.data import DataLoader

from src.datasets.windowing import WindowSpec, SplitRanges, build_time_index, build_splits
from src.datasets.qen_dataset import QENDataConfig, QuantumEarthNetDataset
from src.models.graph_module import build_grid_edges
from src.models.qlr_quantum import QLRConfig
from src.models.quantumearthnet import QuantumEarthNetHybrid
from src.losses.pred_loss import TokenMAELoss
from src.training.trainer import TrainConfig, train_one_epoch, eval_one_epoch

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
    data_cfg = QENDataConfig(zarr_path=zarr_path, var_order=var_order, patch_size=10, L=spec.L, H=spec.H, return_grids=False)

    train_ds = QuantumEarthNetDataset(data_cfg, idx["train"])
    val_ds = QuantumEarthNetDataset(data_cfg, idx["val"])
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    Hs, Ws = len(ds["lat"]), len(ds["lon"])
    edge_index = build_grid_edges(Hs // 10, Ws // 10, wrap_lon=True)

    token_dim = 10 * 10 * len(var_order)
    qlr_cfg = QLRConfig(qubits=8, depth=3, alpha_init=0.1)
    model = QuantumEarthNetHybrid(token_dim=token_dim, d=128, horizon=spec.H, use_graph=True, use_qlr=True, qlr_cfg=qlr_cfg)

    # Hybrid quantum simulation: CPU
    tcfg = TrainConfig(epochs=2, lr=5e-5, device="cpu")
    device = torch.device("cpu")
    model.to(device)
    edge_index = edge_index.to(device)

    loss_fn = TokenMAELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=1e-4)

    best = float("inf")
    for e in range(1, tcfg.epochs + 1):
        tr = train_one_epoch(lambda x: model(x, edge_index=edge_index), train_loader, loss_fn, opt, tcfg)
        va = eval_one_epoch(lambda x: model(x, edge_index=edge_index), val_loader, loss_fn, tcfg)
        print(f"Epoch {e}: train={tr:.6f} val={va:.6f}")
        if va < best:
            best = va
            Path("runs").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "var_order": var_order, "qlr_cfg": qlr_cfg.__dict__}, "runs/qen_hybrid_best.pt")

    print("Done. Best val:", best)

if __name__ == "__main__":
    main()
