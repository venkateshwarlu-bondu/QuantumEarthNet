from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn

try:
    import pennylane as qml
    _HAS_PL = True
except Exception:
    qml = None
    _HAS_PL = False

@dataclass(frozen=True)
class QLRConfig:
    qubits: int = 8
    depth: int = 3
    alpha_init: float = 0.1

class QuantumLatentRefinement(nn.Module):
    def __init__(self, d: int, cfg: QLRConfig):
        super().__init__()
        self.d = d
        self.cfg = cfg
        self.q = cfg.qubits
        self.depth = cfg.depth

        self.compress = nn.Linear(d, self.q)
        self.project = nn.Linear(self.q, d)
        self.alpha = nn.Parameter(torch.tensor(cfg.alpha_init, dtype=torch.float32))

        if not _HAS_PL:
            raise ImportError("PennyLane is not installed. Install with `pip install pennylane`.")

        self.dev = qml.device("lightning.qubit", wires=self.q)
        weight_shapes = {"weights": (self.depth, self.q, 3)}

        @qml.qnode(self.dev, interface="torch", diff_method="parameter-shift")
        def circuit(inputs, weights):
            for i in range(self.q):
                qml.RY(inputs[i], wires=i)
            for l in range(self.depth):
                for i in range(self.q):
                    a, b, c = weights[l, i, 0], weights[l, i, 1], weights[l, i, 2]
                    qml.Rot(a, b, c, wires=i)
                for i in range(self.q - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.q - 1, 0])
            return [qml.expval(qml.PauliZ(i)) for i in range(self.q)]

        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        B, N, d = Z.shape
        Zc = torch.tanh(self.compress(Z)) * torch.pi  # (B,N,q) bounded angles
        inp = Zc.reshape(B * N, self.q)
        y = self.q_layer(inp).reshape(B, N, self.q)
        Zq = self.project(y)
        return Z + self.alpha * Zq
