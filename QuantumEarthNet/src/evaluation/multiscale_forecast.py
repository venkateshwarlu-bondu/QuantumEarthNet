from __future__ import annotations
from dataclasses import dataclass
import torch
from src.evaluation.inference_rollout import rollout_autoregressive, RolloutConfig
from src.preprocessing.temporal_agg import aggregate_sequence

@dataclass(frozen=True)
class MultiScaleConfig:
    short_mode: str = "none"
    medium_mode: str = "mean3"
    long_mode: str = "mean7"
    beta_short: float = 0.5
    beta_medium: float = 0.3
    beta_long: float = 0.2

@torch.no_grad()
def multiscale_iterative_forecast(model, x_hist: torch.Tensor, edge_index: torch.Tensor | None,
                                  roll_cfg: RolloutConfig, ms_cfg: MultiScaleConfig,
                                  device: torch.device) -> torch.Tensor:
    model.eval()

    x_short = aggregate_sequence(x_hist, ms_cfg.short_mode)
    cfg_short = RolloutConfig(L=x_short.shape[0], H=roll_cfg.H, patch_size=roll_cfg.patch_size,
                              Hs=roll_cfg.Hs, Ws=roll_cfg.Ws, C=roll_cfg.C)
    p_short = rollout_autoregressive(model, x_short, edge_index, cfg_short, device)

    x_med = aggregate_sequence(x_hist, ms_cfg.medium_mode)
    cfg_med = RolloutConfig(L=x_med.shape[0], H=roll_cfg.H, patch_size=roll_cfg.patch_size,
                            Hs=roll_cfg.Hs, Ws=roll_cfg.Ws, C=roll_cfg.C)
    p_med = rollout_autoregressive(model, x_med, edge_index, cfg_med, device)

    x_long = aggregate_sequence(x_hist, ms_cfg.long_mode)
    cfg_long = RolloutConfig(L=x_long.shape[0], H=roll_cfg.H, patch_size=roll_cfg.patch_size,
                             Hs=roll_cfg.Hs, Ws=roll_cfg.Ws, C=roll_cfg.C)
    p_long = rollout_autoregressive(model, x_long, edge_index, cfg_long, device)

    return ms_cfg.beta_short * p_short + ms_cfg.beta_medium * p_med + ms_cfg.beta_long * p_long
