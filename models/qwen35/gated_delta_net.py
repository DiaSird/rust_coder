"""Linear attention (GatedDeltaNet): a fixed-size memory that is updated token by token.

Softmax attention keeps every earlier token; this layer keeps one matrix S per head, so
time and memory per token stay constant however long the text gets. For each token t:

    S = S * decay_t                                     forget a little
    S = S + beta_t * key_t * (value_t - S^T key_t)^T    write what S did not know yet
    output_t = S^T query_t                              read
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.qwen35.config import Qwen35Config
from models.qwen35.layers import GatedRMSNorm

CHUNK_SIZE = 64


@dataclass
class DeltaNetCache:
    """What the layer remembers between generation steps."""

    conv_inputs: Tensor | None = None  # last few inputs of the causal convolution
    memory: Tensor | None = None  # S: [batch, value heads, key dim, value dim]


class GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        value_heads = config.linear_num_value_heads
        self.key_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        self.key_size = config.linear_num_key_heads * self.key_dim
        self.value_size = value_heads * self.value_dim
        self.split_sizes = [self.key_size, self.key_size, self.value_size]
        qkv_size = sum(self.split_sizes)

        self.in_proj_qkv = nn.Linear(config.hidden_size, qkv_size, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_size, bias=False)  # gate
        self.in_proj_b = nn.Linear(config.hidden_size, value_heads, bias=False)  # beta
        self.in_proj_a = nn.Linear(config.hidden_size, value_heads, bias=False)  # decay
        self.conv1d = nn.Conv1d(
            in_channels=qkv_size,
            out_channels=qkv_size,
            kernel_size=config.linear_conv_kernel_dim,
            groups=qkv_size,
            bias=False,
        )

        self.dt_bias = nn.Parameter(torch.empty(value_heads))
        self.A_log = nn.Parameter(torch.empty(value_heads))
        self.norm = GatedRMSNorm(self.value_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_size, config.hidden_size, bias=False)

        # Set to False to run the readable `delta_rule` below on the GPU too.
        self.use_fast_kernel = True
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.dt_bias)
        with torch.no_grad():
            self.A_log.uniform_(0.01, 16).log_()

    def forward(
        self,
        x: Tensor,
        padding_mask: Tensor | None = None,
        cache: DeltaNetCache | None = None,
    ) -> Tensor:
        batch, tokens, _ = x.shape
        if padding_mask is not None:
            # Padding must not write anything into the memory.
            x = x * padding_mask[:, -tokens:, None].to(x.dtype)

        # Query, key and value: projection, short causal convolution, SiLU
        qkv = self._causal_conv(self.in_proj_qkv(x), cache)
        query, key, value = F.silu(qkv).split(self.split_sizes, dim=-1)
        query = query.reshape(batch, tokens, -1, self.key_dim)
        key = key.reshape(batch, tokens, -1, self.key_dim)
        value = value.reshape(batch, tokens, -1, self.value_dim)

        # How strongly to write, and how fast to forget (log of the decay, always <= 0)
        beta = torch.sigmoid(self.in_proj_b(x))
        speed = F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        log_decay = -self.A_log.float().exp() * speed

        memory = cache.memory if cache is not None else None
        update = self._choose_delta_rule(x)
        output, memory = update(query, key, value, log_decay, beta, memory)
        if cache is not None:
            cache.memory = memory

        gate = self.in_proj_z(x).view(batch, tokens, -1, self.value_dim)
        output = self.norm(output, gate)

        return self.out_proj(output.reshape(batch, tokens, -1))

    def _causal_conv(self, x: Tensor, cache: DeltaNetCache | None) -> Tensor:
        """Mix each token with the few tokens before it. Shape stays [batch, tokens, size]."""
        x = x.transpose(1, 2)
        history = self.conv1d.kernel_size[0] - 1

        if cache is not None and cache.conv_inputs is not None:
            x = torch.cat((cache.conv_inputs, x), dim=-1)
        else:
            x = F.pad(x, (history, 0))
        if cache is not None:
            cache.conv_inputs = x[..., -history:]

        weight = self.conv1d.weight
        output = F.conv1d(x.to(weight.dtype), weight, groups=self.conv1d.groups)

        return output.to(x.dtype).transpose(1, 2)

    def _choose_delta_rule(self, x: Tensor) -> DeltaRule:
        if self.use_fast_kernel and x.is_cuda and _fla_kernel() is not None:
            return fast_delta_rule
        return delta_rule


# ------------------------------------------------------------------------- the delta rule


class DeltaRule(Protocol):
    """Returns the outputs and the new memory.

    Shapes:
        query, key        [batch, tokens, key heads, key dim]
        value, output     [batch, tokens, value heads, value dim]
        log_decay, beta   [batch, tokens, value heads]
        memory            [batch, value heads, key dim, value dim]
    """

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        log_decay: Tensor,
        beta: Tensor,
        memory: Tensor | None,
    ) -> tuple[Tensor, Tensor]: ...


def delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    memory: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Plain PyTorch version: exact, works anywhere, slower than the GPU kernel.

    Tokens are processed in chunks. Inside a chunk all writes are solved at once (they form
    a triangular system), so the loop runs once per chunk and not once per token.
    """
    input_dtype = value.dtype
    batch, tokens, value_heads, value_dim = value.shape
    key_dim = key.shape[-1]

    query = l2_normalize(query.float()) * key_dim**-0.5
    key = l2_normalize(key.float())

    # One key head serves several value heads.
    repeats = value_heads // key.shape[2]
    query = query.repeat_interleave(repeats, dim=2)
    key = key.repeat_interleave(repeats, dim=2)

    # To [batch, heads, tokens, ...]
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.float().transpose(1, 2)
    log_decay = log_decay.float().transpose(1, 2)
    beta = beta.float().transpose(1, 2).unsqueeze(-1)

    if memory is None:
        memory = value.new_zeros(batch, value_heads, key_dim, value_dim)
    memory = memory.float()

    outputs: list[Tensor] = []
    for start in range(0, tokens, CHUNK_SIZE):
        chunk = slice(start, start + CHUNK_SIZE)
        output, memory = _delta_rule_chunk(
            query[:, :, chunk],
            key[:, :, chunk],
            value[:, :, chunk],
            log_decay[:, :, chunk],
            beta[:, :, chunk],
            memory,
        )
        outputs.append(output)

    all_outputs = torch.cat(outputs, dim=2).transpose(1, 2)
    return all_outputs.to(input_dtype), memory


def _delta_rule_chunk(
    query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, beta: Tensor, memory: Tensor
) -> tuple[Tensor, Tensor]:
    # Decay from the start of the chunk up to each token: [batch, heads, tokens, 1]
    summed = log_decay.cumsum(dim=-1)
    decay_from_start = summed.exp().unsqueeze(-1)

    # Decay between two tokens (row: later, column: earlier): [batch, heads, tokens, tokens]
    # The first tril avoids overflow in exp, the second removes the entries of the future.
    difference = summed.unsqueeze(-1) - summed.unsqueeze(-2)
    decay_between = difference.tril().exp().tril()

    # What each token writes = beta * (value - what the memory already predicts). The memory
    # includes the writes of earlier tokens in this chunk, hence the triangular system.
    known = (key * decay_from_start) @ memory
    overlap = beta * (key @ key.transpose(-1, -2)) * decay_between
    written = torch.linalg.solve_triangular(
        overlap, beta * (value - known), upper=False, unitriangular=True
    )

    # Read: from the memory before this chunk, and from the writes inside it
    from_memory = (query * decay_from_start) @ memory
    from_chunk = ((query @ key.transpose(-1, -2)) * decay_between) @ written

    # Memory after the last token of the chunk
    decay_whole_chunk = decay_from_start[:, :, -1:]
    decay_to_end = decay_between[:, :, -1].unsqueeze(-1)
    new_writes = (key * decay_to_end).transpose(-1, -2) @ written
    return from_memory + from_chunk, memory * decay_whole_chunk + new_writes


def l2_normalize(x: Tensor) -> Tensor:
    squared_length = (x * x).sum(dim=-1, keepdim=True)
    return x * torch.rsqrt(squared_length + 1e-6)


# --------------------------------------------------------------------------- GPU kernel


class FlaKernel(Protocol):
    """The part of flash-linear-attention's `chunk_gated_delta_rule` used here."""

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        *,
        initial_state: Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
    ) -> tuple[Tensor, Tensor]: ...


def _fla_kernel() -> FlaKernel | None:
    try:
        module = importlib.import_module("fla.ops.gated_delta_rule")
    except ImportError:
        return None
    return cast(FlaKernel, module.chunk_gated_delta_rule)


def fast_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    memory: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """The same computation as `delta_rule`, with the flash-linear-attention GPU kernel."""
    kernel = _fla_kernel()
    if kernel is None:
        raise RuntimeError("flash-linear-attention is not installed")
    return kernel(
        query,
        key,
        value,
        log_decay,
        beta,
        initial_state=memory,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
