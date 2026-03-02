from __future__ import annotations
import torch
import torch.nn as nn

def build_grid_edges(n_lat_patches: int, n_lon_patches: int, wrap_lon: bool = True) -> torch.Tensor:
    edges = []
    def idx(r, c): return r * n_lon_patches + c
    for r in range(n_lat_patches):
        for c in range(n_lon_patches):
            i = idx(r, c)
            if r > 0:
                edges.append((i, idx(r-1, c)))
            if r < n_lat_patches - 1:
                edges.append((i, idx(r+1, c)))
            if c > 0:
                edges.append((i, idx(r, c-1)))
            elif wrap_lon:
                edges.append((i, idx(r, n_lon_patches-1)))
            if c < n_lon_patches - 1:
                edges.append((i, idx(r, c+1)))
            elif wrap_lon:
                edges.append((i, idx(r, 0)))
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

class SimpleGATLayer(nn.Module):
    def __init__(self, d: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.h = heads
        self.dk = d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, 2 * self.dk))
        nn.init.xavier_uniform_(self.attn)
        self.leaky = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, X: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, N, d = X.shape
        src, dst = edge_index[0], edge_index[1]
        H = self.W(X).view(B, N, self.h, self.dk)
        H_src = H[:, src]
        H_dst = H[:, dst]
        cat = torch.cat([H_src, H_dst], dim=-1)  # (B,E,heads,2dk)
        e = (cat * self.attn.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # (B,E,heads)
        e = self.leaky(e)
        exp_e = torch.exp(e - e.max(dim=1, keepdim=True).values)
        denom = torch.zeros((B, N, self.h), device=X.device, dtype=X.dtype)
        denom.scatter_add_(1, dst.view(1, -1, 1).expand(B, dst.numel(), self.h), exp_e)
        denom = denom + 1e-9
        alpha = exp_e / denom[:, dst, :]
        alpha = self.drop(alpha)
        out = torch.zeros((B, N, self.h, self.dk), device=X.device, dtype=X.dtype)
        msg = alpha.unsqueeze(-1) * H_src
        out.scatter_add_(1, dst.view(1, -1, 1, 1).expand(B, dst.numel(), self.h, self.dk), msg)
        out = out.reshape(B, N, d)
        return self.out_norm(out + X)

class GraphTeleconnectionBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.gat = SimpleGATLayer(d=d, heads=heads, dropout=dropout)

    def forward(self, Z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.gat(Z, edge_index)
