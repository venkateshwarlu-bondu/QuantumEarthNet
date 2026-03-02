from __future__ import annotations
import torch
import torch.nn as nn

from src.models.encoder import TemporalTokenEncoder
from src.models.decoder import DirectMultiHorizonDecoder
from src.models.graph_module import GraphTeleconnectionBlock
from src.models.qlr_quantum import QuantumLatentRefinement, QLRConfig

class QuantumEarthNetBaseline(nn.Module):
    def __init__(self, token_dim: int, d: int, horizon: int, nhead: int = 4, enc_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = TemporalTokenEncoder(token_dim=token_dim, d=d, nhead=nhead, num_layers=enc_layers, dropout=dropout)
        self.decoder = DirectMultiHorizonDecoder(d=d, horizon=horizon, token_dim=token_dim, dropout=dropout)

    def forward(self, x_tokens: torch.Tensor) -> torch.Tensor:
        Z = self.encoder(x_tokens)
        return self.decoder(Z)

class QuantumEarthNetClassical(nn.Module):
    def __init__(self, token_dim: int, d: int, horizon: int, nhead: int = 4, enc_layers: int = 2, dropout: float = 0.1,
                 use_graph: bool = True, graph_heads: int = 4):
        super().__init__()
        self.encoder = TemporalTokenEncoder(token_dim=token_dim, d=d, nhead=nhead, num_layers=enc_layers, dropout=dropout)
        self.use_graph = use_graph
        self.graph = GraphTeleconnectionBlock(d=d, heads=graph_heads, dropout=dropout) if use_graph else None
        self.decoder = DirectMultiHorizonDecoder(d=d, horizon=horizon, token_dim=token_dim, dropout=dropout)

    def forward(self, x_tokens: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        Z = self.encoder(x_tokens)
        if self.use_graph:
            if edge_index is None:
                raise ValueError("edge_index required when use_graph=True")
            Z = self.graph(Z, edge_index)
        return self.decoder(Z)

class QuantumEarthNetHybrid(nn.Module):
    def __init__(self, token_dim: int, d: int, horizon: int, nhead: int = 4, enc_layers: int = 2, dropout: float = 0.1,
                 use_graph: bool = True, graph_heads: int = 4, use_qlr: bool = True, qlr_cfg: QLRConfig | None = None):
        super().__init__()
        self.encoder = TemporalTokenEncoder(token_dim=token_dim, d=d, nhead=nhead, num_layers=enc_layers, dropout=dropout)
        self.use_graph = use_graph
        self.graph = GraphTeleconnectionBlock(d=d, heads=graph_heads, dropout=dropout) if use_graph else None
        self.use_qlr = use_qlr
        self.qlr = QuantumLatentRefinement(d=d, cfg=qlr_cfg or QLRConfig()) if use_qlr else None
        self.decoder = DirectMultiHorizonDecoder(d=d, horizon=horizon, token_dim=token_dim, dropout=dropout)

    def forward(self, x_tokens: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        Z = self.encoder(x_tokens)
        if self.use_graph:
            if edge_index is None:
                raise ValueError("edge_index required when use_graph=True")
            Z = self.graph(Z, edge_index)
        if self.use_qlr:
            Z = self.qlr(Z)
        return self.decoder(Z)
