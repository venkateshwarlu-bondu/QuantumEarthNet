from __future__ import annotations
import torch
import torch.nn as nn

class TemporalTokenEncoder(nn.Module):
    def __init__(self, token_dim: int, d: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(token_dim, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=4*d, dropout=dropout,
            batch_first=True, activation="gelu"
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x_tokens: torch.Tensor) -> torch.Tensor:
        B, L, N, Dtok = x_tokens.shape
        x = self.proj(x_tokens)  # (B,L,N,d)
        x = x.permute(0, 2, 1, 3).contiguous().view(B * N, L, -1)  # (B*N,L,d)
        x = self.temporal_encoder(x)
        z = self.norm(x[:, -1, :])  # last step
        return z.view(B, N, -1)
