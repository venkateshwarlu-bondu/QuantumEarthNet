from __future__ import annotations
import torch
import torch.nn as nn

class RegimeConsistencyLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, y_grid: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor) -> torch.Tensor:
        mu = y_grid.mean(dim=(0,1,2,3), keepdim=True)
        sd = y_grid.std(dim=(0,1,2,3), keepdim=True) + self.eps
        return (mu - ref_mean).pow(2).mean() + (sd - ref_std).pow(2).mean()
