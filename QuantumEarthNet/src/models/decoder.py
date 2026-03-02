from __future__ import annotations
import torch
import torch.nn as nn

class DirectMultiHorizonDecoder(nn.Module):
    def __init__(self, d: int, horizon: int, token_dim: int, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.token_dim = token_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4*d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4*d, horizon * token_dim),
        )

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        B, N, d = Z.shape
        out = self.mlp(Z)  # (B,N,H*Dtok)
        out = out.view(B, N, self.horizon, self.token_dim).permute(0, 2, 1, 3).contiguous()
        return out  # (B,H,N,Dtok)
