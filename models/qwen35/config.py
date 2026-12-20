"""Model sizes, read from the config.json published with the weights."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields


@dataclass
class Qwen35Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: list[str]  # "linear_attention" or "full_attention" for each layer

    # Softmax attention
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float

    # Linear attention (GatedDeltaNet)
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int

    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    mtp_num_hidden_layers: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping) -> Qwen35Config:
        """Flatten the nested sections of config.json and keep the fields used here."""
        values = dict(raw)
        values.update(values.get("text_config", {}))
        values.update(values.get("rope_parameters", {}))

        names = [field.name for field in fields(cls)]
        return cls(**{name: values[name] for name in names if name in values})
