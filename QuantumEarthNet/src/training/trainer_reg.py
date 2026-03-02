from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader
from src.preprocessing.token_to_grid import tokens_to_grids

@dataclass
class TrainRegConfig:
    epochs: int = 3
    lr: float = 5e-5
    device: str = "cpu"
    grad_clip: float = 1.0
    lambda_phys: float = 0.1
    lambda_cons: float = 0.1

def train_one_epoch_reg(forward_fn, loader: DataLoader, pred_loss_fn, phys_loss_fn, cons_loss_fn,
                        optimizer, cfg: TrainRegConfig, p: int, Hs: int, Ws: int, C: int,
                        ref_mean: torch.Tensor | None = None, ref_std: torch.Tensor | None = None):
    total, n = 0.0, 0
    for batch in loader:
        x = batch["x_tokens"].to(cfg.device)
        y_true = batch["y_tokens"].to(cfg.device)

        optimizer.zero_grad(set_to_none=True)
        y_pred = forward_fn(x)

        loss_pred = pred_loss_fn(y_pred, y_true)
        y_grid_pred = tokens_to_grids(y_pred, p=p, Hs=Hs, Ws=Ws, C=C).to(cfg.device)
        loss_phys = phys_loss_fn(y_grid_pred)
        loss_cons = cons_loss_fn(y_grid_pred, ref_mean, ref_std) if (ref_mean is not None and ref_std is not None) else torch.tensor(0.0, device=cfg.device)

        loss = loss_pred + cfg.lambda_phys * loss_phys + cfg.lambda_cons * loss_cons
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], cfg.grad_clip)
        optimizer.step()

        total += float(loss.item()); n += 1
    return total / max(n, 1)

@torch.no_grad()
def eval_one_epoch_reg(forward_fn, loader: DataLoader, pred_loss_fn, phys_loss_fn, cons_loss_fn,
                       cfg: TrainRegConfig, p: int, Hs: int, Ws: int, C: int,
                       ref_mean: torch.Tensor | None = None, ref_std: torch.Tensor | None = None):
    total, n = 0.0, 0
    for batch in loader:
        x = batch["x_tokens"].to(cfg.device)
        y_true = batch["y_tokens"].to(cfg.device)
        y_pred = forward_fn(x)

        loss_pred = pred_loss_fn(y_pred, y_true)
        y_grid_pred = tokens_to_grids(y_pred, p=p, Hs=Hs, Ws=Ws, C=C).to(cfg.device)
        loss_phys = phys_loss_fn(y_grid_pred)
        loss_cons = cons_loss_fn(y_grid_pred, ref_mean, ref_std) if (ref_mean is not None and ref_std is not None) else torch.tensor(0.0, device=cfg.device)

        loss = loss_pred + cfg.lambda_phys * loss_phys + cfg.lambda_cons * loss_cons
        total += float(loss.item()); n += 1
    return total / max(n, 1)
