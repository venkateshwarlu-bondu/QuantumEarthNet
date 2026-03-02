from __future__ import annotations
import torch

def rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))

def mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(y_pred - y_true))

def acc_anomaly(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if y_pred.dim() == 3:
        y_pred = y_pred.unsqueeze(0)
        y_true = y_true.unsqueeze(0)
    yp = y_pred - y_pred.mean(dim=(1,2), keepdim=True)
    yt = y_true - y_true.mean(dim=(1,2), keepdim=True)
    num = (yp * yt).sum(dim=(1,2))
    den = torch.sqrt((yp**2).sum(dim=(1,2)) * (yt**2).sum(dim=(1,2)) + eps)
    return (num / den).mean()
