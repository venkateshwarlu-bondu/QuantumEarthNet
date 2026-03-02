from __future__ import annotations
from pathlib import Path
import yaml
import xarray as xr
import torch
import numpy as np

from src.models.graph_module import build_grid_edges
from src.models.qlr_quantum import QLRConfig
from src.models.quantumearthnet import QuantumEarthNetHybrid
from src.preprocessing.patchify import patchify_grid, unpatchify_tokens
from src.losses.metrics import rmse, mae, acc_anomaly

@torch.no_grad()
def predict_direct_grids(model, x_hist_grids, edge_index, p, Hs, Ws, C, device):
    L = x_hist_grids.shape[0]
    x_tokens = [patchify_grid(x_hist_grids[i], p) for i in range(L)]
    x_tokens = torch.from_numpy(np.stack(x_tokens, axis=0)).unsqueeze(0).to(device)
    y_tokens = model(x_tokens, edge_index=edge_index).squeeze(0).cpu().numpy()
    grids = []
    for h in range(y_tokens.shape[0]):
        grids.append(unpatchify_tokens(y_tokens[h], p=p, H=Hs, W=Ws, C=C).astype(np.float32))
    return torch.from_numpy(np.stack(grids, axis=0))

def eval_dataset(ds, var_order, model, edge_index, L, H, p, device, n_samples=30):
    Hs, Ws = len(ds["lat"]), len(ds["lon"])
    C = len(var_order)
    t_max = len(ds["time"]) - (L + H + 1)
    picks = np.linspace(0, max(t_max, 1), num=min(n_samples, max(t_max, 1)), dtype=int)

    rmse_h = torch.zeros(H)
    mae_h  = torch.zeros(H)
    acc_h  = torch.zeros(H)

    for t0 in picks:
        x_hist = []
        y_true = []
        for i in range(L):
            x_hist.append(np.stack([ds[v].isel(time=t0+i).values for v in var_order], axis=-1).astype(np.float32))
        for h in range(1, H+1):
            y_true.append(np.stack([ds[v].isel(time=t0+L-1+h).values for v in var_order], axis=-1).astype(np.float32))
        x_hist = np.stack(x_hist, axis=0)
        y_true = torch.from_numpy(np.stack(y_true, axis=0))
        y_pred = predict_direct_grids(model, x_hist, edge_index, p, Hs, Ws, C, device)

        for h in range(H):
            rmse_h[h] += rmse(y_pred[h], y_true[h]).cpu()
            mae_h[h]  += mae(y_pred[h], y_true[h]).cpu()
            acc_h[h]  += acc_anomaly(y_pred[h], y_true[h]).cpu()

    rmse_h /= len(picks)
    mae_h  /= len(picks)
    acc_h  /= len(picks)
    return rmse_h, mae_h, acc_h

def main():
    cfg = yaml.safe_load(open("configs/default.yaml", "r", encoding="utf-8"))
    p, L, H = 10, 7, 7

    era5_zarr = str(Path(cfg["paths"]["interim_dir"]) / cfg["output"]["merged_zarr"])
    cmip6_zarr = str(Path(cfg["paths"]["interim_dir"]) / "cmip6_1deg_daily.zarr")

    ds_e = xr.open_zarr(era5_zarr, consolidated=False)
    ds_c = xr.open_zarr(cmip6_zarr, consolidated=False)

    var_order = [v for v in ["t2m","u10","v10","tp","sst"] if v in ds_e.data_vars and v in ds_c.data_vars]
    ckpt = torch.load("runs/qen_hybrid_best.pt", map_location="cpu")
    qlr_cfg = QLRConfig(**ckpt.get("qlr_cfg", {"qubits": 8, "depth": 3, "alpha_init": 0.1}))

    token_dim = p * p * len(var_order)
    model = QuantumEarthNetHybrid(token_dim=token_dim, d=128, horizon=H, use_graph=True, use_qlr=True, qlr_cfg=qlr_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    Hs, Ws = len(ds_e["lat"]), len(ds_e["lon"])
    edge_index = build_grid_edges(Hs // p, Ws // p, wrap_lon=True)

    device = torch.device("cpu")
    model.to(device)
    edge_index = edge_index.to(device)

    rmse_e, mae_e, acc_e = eval_dataset(ds_e, var_order, model, edge_index, L, H, p, device)
    rmse_c, mae_c, acc_c = eval_dataset(ds_c, var_order, model, edge_index, L, H, p, device)

    delta_transfer = rmse_c - rmse_e
    print("RMSE ERA5:", rmse_e.numpy())
    print("RMSE CMIP6:", rmse_c.numpy())
    print("Δ_transfer (RMSE):", delta_transfer.numpy())
    print("ACC ERA5:", acc_e.numpy())
    print("ACC CMIP6:", acc_c.numpy())

if __name__ == "__main__":
    main()
