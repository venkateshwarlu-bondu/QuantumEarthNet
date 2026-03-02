from __future__ import annotations
import torch
import numpy as np
from src.preprocessing.patchify import unpatchify_tokens

def tokens_to_grids(y_tokens: torch.Tensor, p: int, Hs: int, Ws: int, C: int) -> torch.Tensor:
    B, H, N, Dtok = y_tokens.shape
    out = []
    y_np = y_tokens.detach().cpu().numpy()
    for b in range(B):
        seq = []
        for h in range(H):
            grid = unpatchify_tokens(y_np[b, h], p=p, H=Hs, W=Ws, C=C).astype(np.float32)
            seq.append(grid)
        out.append(np.stack(seq, axis=0))
    return torch.from_numpy(np.stack(out, axis=0))
