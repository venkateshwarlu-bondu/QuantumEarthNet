from __future__ import annotations
from pathlib import Path
import yaml
import xarray as xr
import torch
import numpy as np

from src.models.graph_module import build_grid_edges
from src.models.qlr_quantum import QLRConfig
from src.models.quantumearthnet import QuantumEarthNetHybrid
from src.evaluation.inference_rollout import RolloutConfig
from src.evaluation.multiscale_forecast import MultiScaleConfig, multiscale_iterative_forecast

def main():
    cfg = yaml.safe_load(open("configs/default.yaml", "r", encoding="utf-8"))
    zarr_path = str(Path(cfg["paths"]["interim_dir"]) / cfg["output"]["merged_zarr"])
    ds = xr.open_zarr(zarr_path, consolidated=False)
    var_order = [v for v in ["t2m", "u10", "v10", "tp", "sst"] if v in ds.data_vars]

    ckpt = torch.load("runs/qen_hybrid_best.pt", map_location="cpu")
    qlr_cfg = QLRConfig(**ckpt.get("qlr_cfg", {"qubits": 8, "depth": 3, "alpha_init": 0.1}))

    p = 10
    token_dim = p * p * len(var_order)
    model = QuantumEarthNetHybrid(token_dim=token_dim, d=128, horizon=7, use_graph=True, use_qlr=True, qlr_cfg=qlr_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    Hs, Ws = len(ds["lat"]), len(ds["lon"])
    edge_index = build_grid_edges(Hs // p, Ws // p, wrap_lon=True)

    L, H = 7, 7
    t0 = len(ds["time"]) - (L + H + 10)
    x_hist = []
    for i in range(L):
        x_hist.append(np.stack([ds[v].isel(time=t0 + i).values for v in var_order], axis=-1).astype(np.float32))
    x_hist = torch.from_numpy(np.stack(x_hist, axis=0))

    device = torch.device("cpu")
    model.to(device)
    edge_index = edge_index.to(device)
    x_hist = x_hist.to(device)

    roll_cfg = RolloutConfig(L=L, H=H, patch_size=p, Hs=Hs, Ws=Ws, C=len(var_order))
    ms_cfg = MultiScaleConfig(beta_short=0.5, beta_medium=0.3, beta_long=0.2)

    preds = multiscale_iterative_forecast(model, x_hist, edge_index, roll_cfg, ms_cfg, device)
    print("Fused preds:", preds.shape)

if __name__ == "__main__":
    main()
