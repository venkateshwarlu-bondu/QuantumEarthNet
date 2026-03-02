from __future__ import annotations
import torch
import torch.nn as nn

class SpatialSmoothnessLoss(nn.Module):
    def forward(self, y_grid: torch.Tensor) -> torch.Tensor:
        dy = y_grid[:, :, 1:, :, :] - y_grid[:, :, :-1, :, :]
        dx = y_grid[:, :, :, 1:, :] - y_grid[:, :, :, :-1, :]
        return dy.pow(2).mean() + dx.pow(2).mean()
