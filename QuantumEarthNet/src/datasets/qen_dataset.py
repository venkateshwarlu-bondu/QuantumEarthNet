from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import xarray as xr
import torch
from torch.utils.data import Dataset
from src.preprocessing.patchify import patchify_grid

@dataclass(frozen=True)
class QENDataConfig:
    zarr_path: str
    var_order: List[str]
    patch_size: int
    L: int
    H: int
    return_grids: bool = True

class QuantumEarthNetDataset(Dataset):
    def __init__(self, cfg: QENDataConfig, start_indices: np.ndarray):
        self.cfg = cfg
        self.start_indices = start_indices
        self.ds = xr.open_zarr(cfg.zarr_path, consolidated=False)

        self.lat = self.ds["lat"].values
        self.lon = self.ds["lon"].values
        self.Hs = len(self.lat)
        self.Ws = len(self.lon)
        self.C = len(cfg.var_order)

        p = cfg.patch_size
        if self.Hs % p != 0 or self.Ws % p != 0:
            raise ValueError(f"lat/lon grid ({self.Hs},{self.Ws}) must be divisible by patch size p={p}.")

        self.N = (self.Hs // p) * (self.Ws // p)
        self.token_dim = p * p * self.C

    def __len__(self) -> int:
        return len(self.start_indices)

    def _get_grid(self, t_idx: int) -> np.ndarray:
        arr = np.stack([self.ds[v].isel(time=t_idx).values for v in self.cfg.var_order], axis=-1)
        return arr.astype(np.float32)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        t = int(self.start_indices[i])

        x_tokens = []
        for tt in range(t - (self.cfg.L - 1), t + 1):
            grid = self._get_grid(tt)
            tokens = patchify_grid(grid, self.cfg.patch_size)
            x_tokens.append(tokens)
        x_tokens = np.stack(x_tokens, axis=0)

        if self.cfg.return_grids:
            y = []
            for tt in range(t + 1, t + 1 + self.cfg.H):
                y.append(self._get_grid(tt))
            y = np.stack(y, axis=0)
            return {
                "x_tokens": torch.from_numpy(x_tokens),
                "y_grid": torch.from_numpy(y),
                "t_index": torch.tensor(t, dtype=torch.int64),
            }
        else:
            y_tokens = []
            for tt in range(t + 1, t + 1 + self.cfg.H):
                grid = self._get_grid(tt)
                y_tokens.append(patchify_grid(grid, self.cfg.patch_size))
            y_tokens = np.stack(y_tokens, axis=0)
            return {
                "x_tokens": torch.from_numpy(x_tokens),
                "y_tokens": torch.from_numpy(y_tokens),
                "t_index": torch.tensor(t, dtype=torch.int64),
            }
