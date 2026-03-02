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
from src.losses.physics_loss import SpatialSmoothnessLoss
from src.losses.consistency_loss import RegimeConsistencyLoss
from src.training.trainer_reg import TrainRegConfig, train_one_epoch_reg, eval_one_epoch_reg

def main():
    cfg = yaml.safe_load(open("configs/default.yaml", "r", encoding="utf-8"))
    zarr_path = str(Path(cfg["paths"]["interim_dir"]) / cfg["output"]["merged_zarr"])
    ds = xr.open_zarr(zarr_path, consolidated=False)

    spec = WindowSpec(L=7, H=7)
    times = build_time_index(ds["time"].values)
    splits = SplitRanges(
        train=(cfg["time"]["train_start"], cfg["time"]["train_end"]),
        val=(cfg["time"]["val_start"], cfg["time"]["val_end"]),
        test=(cfg["time"]["test_start"], cfg["time"]["test_end"]),
    )
    idx = build_splits(times, splits, spec)

    var_order = [v for v in ["t2m", "u10", "v10", "tp", "sst"] if v in ds.data_vars]
    p = 10
    data_cfg = QENDataConfig(zarr_path=zarr_path, var_order=var_order, patch_size=p, L=spec.L, H=spec.H, return_grids=False)

    train_ds = QuantumEarthNetDataset(data_cfg, idx["train"])
    val_ds = QuantumEarthNetDataset(data_cfg, idx["val"])
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    Hs, Ws = len(ds["lat"]), len(ds["lon"])
    edge_index = build_grid_edges(Hs // p, Ws // p, wrap_lon=True).to("cpu")

    token_dim = p * p * len(var_order)
    qlr_cfg = QLRConfig(qubits=8, depth=3, alpha_init=0.1)

    pred_loss = TokenMAELoss()
    phys_loss = SpatialSmoothnessLoss()
    cons_loss = RegimeConsistencyLoss()

    ref_mean = ref_std = None
    stats_file = Path("runs/cmip6_ref_stats.pt")
    if stats_file.exists():
        ck = torch.load(stats_file, map_location="cpu")
        ref_mean, ref_std = ck["ref_mean"], ck["ref_std"]

    variants = [
        ("Full",    dict(use_graph=True,  use_qlr=True,  lambda_phys=0.1, lambda_cons=0.1)),
        ("NoQLR",   dict(use_graph=True,  use_qlr=False, lambda_phys=0.1, lambda_cons=0.1)),
        ("NoGraph", dict(use_graph=False, use_qlr=True,  lambda_phys=0.1, lambda_cons=0.1)),
        ("NoPhys",  dict(use_graph=True,  use_qlr=True,  lambda_phys=0.0, lambda_cons=0.0)),
    ]

    for name, vcfg in variants:
        model = QuantumEarthNetHybrid(
            token_dim=token_dim, d=128, horizon=spec.H,
            use_graph=vcfg["use_graph"], graph_heads=4,
            use_qlr=vcfg["use_qlr"], qlr_cfg=qlr_cfg
        ).to("cpu")

        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
        tcfg = TrainRegConfig(epochs=1, lr=5e-5, device="cpu", lambda_phys=vcfg["lambda_phys"], lambda_cons=vcfg["lambda_cons"])

        def fwd(x):
            return model(x, edge_index=edge_index) if vcfg["use_graph"] else model(x, edge_index=None)

        tr = train_one_epoch_reg(fwd, train_loader, pred_loss, phys_loss, cons_loss, opt, tcfg,
                                 p=p, Hs=Hs, Ws=Ws, C=len(var_order), ref_mean=ref_mean, ref_std=ref_std)
        va = eval_one_epoch_reg(fwd, val_loader, pred_loss, phys_loss, cons_loss, tcfg,
                                p=p, Hs=Hs, Ws=Ws, C=len(var_order), ref_mean=ref_mean, ref_std=ref_std)

        Path("runs/ablations").mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "variant": name, "var_order": var_order}, f"runs/ablations/{name}.pt")
        print(f"{name}: train={tr:.6f} val={va:.6f}")

if __name__ == "__main__":
    main()
