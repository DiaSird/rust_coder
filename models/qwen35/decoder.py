"""One decoder layer: a token mixer (one of two kinds) followed by an MLP."""

from __future__ import annotations

from torch import Tensor, nn

from models.qwen35.attention import Attention, AttentionCache
from models.qwen35.config import Qwen35Config
from models.qwen35.gated_delta_net import DeltaNetCache, GatedDeltaNet
from models.qwen35.layers import MLP, RMSNorm, Rotary

LayerCache = AttentionCache | DeltaNetCache


class DecoderLayer(nn.Module):
    def __init__(self, config: Qwen35Config, layer_type: str) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # The attribute names must stay as they are: the weights are stored under them.
        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        elif layer_type == "full_attention":
            self.self_attn = Attention(config)
        else:
            raise ValueError(f"unknown layer type {layer_type!r}")

        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def new_cache(self) -> LayerCache:
        if self.layer_type == "linear_attention":
            return DeltaNetCache()

        return AttentionCache()

    def forward(
        self,
        x: Tensor,
        rotary: Rotary,
        padding_mask: Tensor | None = None,
        cache: LayerCache | None = None,
    ) -> Tensor:
        x = x + self._mix_tokens(self.input_layernorm(x), rotary, padding_mask, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def _mix_tokens(
        self, x: Tensor, rotary: Rotary, padding_mask: Tensor | None, cache: LayerCache | None
    ) -> Tensor:
        if self.layer_type == "linear_attention":
            assert not isinstance(cache, AttentionCache)
            return self.linear_attn(x, padding_mask, cache)

        assert not isinstance(cache, DeltaNetCache)
        return self.self_attn(x, rotary, padding_mask, cache)
