"""Multi-token prediction (MTP): looks one token further ahead than the main model.

The main model predicts token t+1 from the tokens up to t. This head takes the main
model's state at t plus the real token t+1, and predicts token t+2. It can serve as an
extra training signal, or to draft tokens for faster generation.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from models.qwen35.config import Qwen35Config
from models.qwen35.decoder import DecoderLayer
from models.qwen35.layers import RMSNorm, rotary_embedding


class MTP(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.config = config
        self.pre_fc_norm_embedding = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            DecoderLayer(config, "full_attention") for _ in range(config.mtp_num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden: Tensor, next_embedding: Tensor) -> Tensor:
        embedding = self.pre_fc_norm_embedding(next_embedding)
        hidden = self.pre_fc_norm_hidden(hidden)
        x = self.fc(torch.cat((embedding, hidden), dim=-1))

        positions = torch.arange(x.shape[1], device=x.device)
        rotary = rotary_embedding(self.config, positions, x.dtype)
        for layer in self.layers:
            x = layer(x, rotary)

        return self.norm(x)
