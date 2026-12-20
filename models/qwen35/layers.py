"""Small building blocks shared by the layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.qwen35.config import Qwen35Config


def rms_normalize(x: Tensor, eps: float) -> Tensor:
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps)


class RMSNorm(nn.Module):
    """RMS norm. The stored weight is an offset: 0 means "scale by 1"."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        normalized = rms_normalize(x.float(), self.eps)
        scaled = normalized * (1.0 + self.weight.float())
        return scaled.type_as(x)


class GatedRMSNorm(nn.Module):
    """RMS norm followed by a SiLU gate. The stored weight is the scale itself."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        normalized = rms_normalize(x.float(), self.eps).type_as(x)
        scaled = self.weight * normalized
        gated = scaled * F.silu(gate.float())

        return gated.type_as(x)


class MLP(nn.Module):
    """SwiGLU feed-forward layer."""

    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))


# --------------------------------------------------------------- rotary position embedding

Rotary = tuple[Tensor, Tensor]  # cos and sin, each [tokens, rotated dims]


def rotary_embedding(config: Qwen35Config, positions: Tensor, dtype: torch.dtype) -> Rotary:
    """Angles for the given positions. Only the first part of every head is rotated."""
    rotated_dims = int(config.head_dim * config.partial_rotary_factor)
    index = torch.arange(0, rotated_dims, 2, dtype=torch.float32, device=positions.device)
    frequencies = 1.0 / config.rope_theta ** (index / rotated_dims)

    angles = positions.float()[:, None] * frequencies
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary(x: Tensor, rotary: Rotary) -> Tensor:
    """Rotate ``x`` of shape [batch, heads, tokens, head dim]."""
    cos, sin = rotary
    rotated_dims = cos.shape[-1]
    to_rotate = x[..., :rotated_dims]
    unchanged = x[..., rotated_dims:]

    first, second = to_rotate.chunk(2, dim=-1)
    quarter_turn = torch.cat((-second, first), dim=-1)
    rotated = to_rotate * cos + quarter_turn * sin

    return torch.cat((rotated, unchanged), dim=-1)
