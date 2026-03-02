from __future__ import annotations
from dataclasses import dataclass
import torch
import numpy as np
from src.preprocessing.patchify import patchify_grid, unpatchify_tokens

@dataclass(frozen=True)
class RolloutConfig:
    L: int
    H: int
    patch_size: int
    Hs: int
    Ws: int
    C: int

@torch.no_grad()
def rollout_autoregressive(model, x_init_grids: torch.Tensor, edge_index: torch.Tensor | None,
                           cfg: RolloutConfig, device: torch.device) -> torch.Tensor:
    model.eval()
    p = cfg.patch_size
    buffer = [x_init_grids[i].cpu().numpy().astype(np.float32) for i in range(cfg.L)]
    preds = []
    for _k in range(cfg.H):
        x_tokens = [patchify_grid(buffer[i], p) for i in range(cfg.L)]
        x_tokens = torch.from_numpy(np.stack(x_tokens, axis=0)).unsqueeze(0).to(device)  # (1,L,N,Dtok)
        y_tokens = model(x_tokens, edge_index=edge_index)  # (1,H,N,Dtok)
        y1 = y_tokens[:, 0].squeeze(0).cpu().numpy()
        grid_next = unpatchify_tokens(y1, p=p, H=cfg.Hs, W=cfg.Ws, C=cfg.C).astype(np.float32)
        preds.append(grid_next)
        buffer = buffer[1:] + [grid_next]
    return torch.from_numpy(np.stack(preds, axis=0))  # (H,Hs,Ws,C)
