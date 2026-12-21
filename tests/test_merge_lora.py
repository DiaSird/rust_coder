"""Merging the LoRA into the published weights (serve/merge_lora.py)."""

from __future__ import annotations

import torch

from serve.merge_lora import lora_pairs


def test_training_names_map_to_the_published_names():
    a, b = torch.zeros(2, 4), torch.zeros(4, 2)
    prefix = "model.base_model.model.model.layers.3.mlp.up_proj"
    state = {
        f"{prefix}.lora_A.default.weight": a,
        f"{prefix}.lora_B.default.weight": b,
        "something.else": torch.zeros(1),
    }
    pairs = lora_pairs(state)
    assert list(pairs) == ["model.language_model.layers.3.mlp.up_proj.weight"]
    assert pairs["model.language_model.layers.3.mlp.up_proj.weight"] == (a, b)
