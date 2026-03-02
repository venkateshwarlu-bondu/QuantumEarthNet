from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader

@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip: float = 1.0

def train_one_epoch(forward_fn, loader: DataLoader, loss_fn, optimizer, cfg: TrainConfig):
    total, n = 0.0, 0
    for batch in loader:
        x = batch["x_tokens"].to(cfg.device)
        y = batch["y_tokens"].to(cfg.device)
        optimizer.zero_grad(set_to_none=True)
        y_pred = forward_fn(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], cfg.grad_clip)
        optimizer.step()
        total += float(loss.item()); n += 1
    return total / max(n, 1)

@torch.no_grad()
def eval_one_epoch(forward_fn, loader: DataLoader, loss_fn, cfg: TrainConfig):
    total, n = 0.0, 0
    for batch in loader:
        x = batch["x_tokens"].to(cfg.device)
        y = batch["y_tokens"].to(cfg.device)
        y_pred = forward_fn(x)
        loss = loss_fn(y_pred, y)
        total += float(loss.item()); n += 1
    return total / max(n, 1)
