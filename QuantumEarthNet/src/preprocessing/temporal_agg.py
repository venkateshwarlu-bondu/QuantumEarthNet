from __future__ import annotations
import torch

def aggregate_sequence(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return x
    squeeze_back = False
    if x.dim() == 4:
        x = x.unsqueeze(0)
        squeeze_back = True
    B, L, Hs, Ws, C = x.shape
    if mode == "mean3":
        if L % 3 != 0:
            raise ValueError("L must be divisible by 3 for mean3 aggregation.")
        x = x.view(B, L // 3, 3, Hs, Ws, C).mean(dim=2)
    elif mode == "mean7":
        x = x.mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unknown aggregation mode: {mode}")
    return x.squeeze(0) if squeeze_back else x

def upsample_sequence(x: torch.Tensor, target_len: int) -> torch.Tensor:
    squeeze_back = False
    if x.dim() == 4:
        x = x.unsqueeze(0)
        squeeze_back = True
    B, H, Hs, Ws, C = x.shape
    if H == target_len:
        return x.squeeze(0) if squeeze_back else x
    reps = target_len // H
    rem = target_len % H
    out = x.repeat_interleave(reps, dim=1)
    if rem > 0:
        out = torch.cat([out, x[:, :rem]], dim=1)
    out = out[:, :target_len]
    return out.squeeze(0) if squeeze_back else out
