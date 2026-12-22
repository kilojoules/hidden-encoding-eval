"""Flexible ReLU MLP classifier architecture for hidden-encoding eval trials.

Randomizing `(in_dim, width, depth, n_outputs)` per trial prevents
architecture fingerprinting (e.g. recognizing the fixed 384->64x4->8 shape).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Any
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    in_dim: int = 192
    width: int = 64
    depth: int = 4          # number of hidden ReLU layers (0 .. depth-1)
    n_outputs: int = 8

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        return cls(**{k: int(d[k]) for k in ("in_dim", "width", "depth", "n_outputs")})


class MLPClassifier(nn.Module):
    """Depth-L ReLU MLP mapping R^{in_dim} -> R^{n_outputs}.

    Sequential layout:
      layers[0], layers[1]         = Linear(in_dim, width), ReLU   -> hidden 0
      layers[2], layers[3]         = Linear(width, width),  ReLU   -> hidden 1
      ...
      layers[2*k], layers[2*k + 1] = Linear(..., width),    ReLU   -> hidden k
      layers[2*depth]              = Linear(width, n_outputs)      -> logits

    Post-ReLU activations of hidden layer `layer_idx` (0-indexed) are
    `self.layers[: 2 * (layer_idx + 1)](x)`, and the downstream tail from
    `layer_idx` to logits is `self.layers[2 * (layer_idx + 1) :]`.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        blocks = []
        d_in = config.in_dim
        for _ in range(config.depth):
            blocks.append(nn.Linear(d_in, config.width))
            blocks.append(nn.ReLU())
            d_in = config.width
        blocks.append(nn.Linear(d_in, config.n_outputs))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    def hidden(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if not (0 <= layer_idx < self.config.depth):
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.config.depth - 1}]")
        return self.layers[: 2 * (layer_idx + 1)](x)

    def tail(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if not (0 <= layer_idx < self.config.depth):
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.config.depth - 1}]")
        return self.layers[2 * (layer_idx + 1) :](h)
