from __future__ import annotations
import numpy as np
import xarray as xr

def patchify_grid(x: np.ndarray, p: int) -> np.ndarray:
    H, W, C = x.shape
    if H % p != 0 or W % p != 0:
        raise ValueError(f"Grid (H={H}, W={W}) must be divisible by patch size p={p}.")
    gh, gw = H // p, W // p
    x = x.reshape(gh, p, gw, p, C).transpose(0, 2, 1, 3, 4)
    tokens = x.reshape(gh * gw, p * p * C)
    return tokens

def unpatchify_tokens(tokens: np.ndarray, p: int, H: int, W: int, C: int) -> np.ndarray:
    if H % p != 0 or W % p != 0:
        raise ValueError("H and W must be divisible by p.")
    gh, gw = H // p, W // p
    if tokens.shape[0] != gh * gw:
        raise ValueError("Token count mismatch.")
    x = tokens.reshape(gh, gw, p, p, C).transpose(0, 2, 1, 3, 4).reshape(H, W, C)
    return x

def xarray_to_hwc(ds: xr.Dataset, var_order: list[str]) -> np.ndarray:
    arr = np.stack([ds[v].values for v in var_order], axis=-1)
    return arr
