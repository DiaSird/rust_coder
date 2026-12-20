"""Softmax attention with shared key/value heads, QK norm and an output gate."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.qwen35.config import Qwen35Config
from models.qwen35.layers import RMSNorm, Rotary, apply_rotary


@dataclass
class AttentionCache:
    """Keys and values of all earlier tokens."""

    key: Tensor | None = None
    value: Tensor | None = None

    def append(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        if self.key is not None and self.value is not None:
            key = torch.cat((self.key, key), dim=2)
            value = torch.cat((self.value, value), dim=2)

        self.key = key
        self.value = value
        return key, value


class Attention(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.queries_per_key = config.num_attention_heads // config.num_key_value_heads

        query_size = config.num_attention_heads * config.head_dim
        key_size = config.num_key_value_heads * config.head_dim

        # q_proj makes the query and the output gate in one go, hence the factor 2.
        self.q_proj = nn.Linear(config.hidden_size, query_size * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, key_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, key_size, bias=False)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=False)

        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

    def forward(
        self,
        x: Tensor,
        rotary: Rotary,
        padding_mask: Tensor | None = None,
        cache: AttentionCache | None = None,
    ) -> Tensor:
        batch, tokens, _ = x.shape

        # Project to [batch, tokens, heads, head dim]
        query_and_gate = self.q_proj(x).view(batch, tokens, -1, self.head_dim * 2)
        query, gate = query_and_gate.chunk(2, dim=-1)
        key = self.k_proj(x).view(batch, tokens, -1, self.head_dim)
        value = self.v_proj(x).view(batch, tokens, -1, self.head_dim)

        # Normalize, then swap to [batch, heads, tokens, head dim]
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)

        query = apply_rotary(query, rotary)
        key = apply_rotary(key, rotary)

        if cache is not None:
            key, value = cache.append(key, value)

        # Each key/value head serves several query heads.
        mask = attention_mask(tokens, key.shape[2], padding_mask, x.device)
        key = key.repeat_interleave(self.queries_per_key, dim=1)
        value = value.repeat_interleave(self.queries_per_key, dim=1)
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)

        output = output.transpose(1, 2).reshape(batch, tokens, -1)
        gate = gate.reshape(batch, tokens, -1)
        return self.o_proj(output * torch.sigmoid(gate))


def attention_mask(
    new_tokens: int, all_tokens: int, padding_mask: Tensor | None, device: torch.device
) -> Tensor:
    """True where a new token (row) may look at a token (column)."""
    cached_tokens = all_tokens - new_tokens
    everything = torch.ones(new_tokens, all_tokens, dtype=torch.bool, device=device)
    mask = everything.tril(diagonal=cached_tokens)[None, None]

    if padding_mask is None:
        return mask

    mask = mask & padding_mask[:, None, None, -all_tokens:]

    # Let every token see itself: a padding token with an empty row would give NaN.
    itself = everything.tril(cached_tokens) & everything.triu(cached_tokens)
    return mask | itself
