"""The full model: embedding, decoder layers, output layer and text generation."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from models.qwen35.config import Qwen35Config
from models.qwen35.decoder import DecoderLayer, LayerCache
from models.qwen35.layers import RMSNorm, rotary_embedding
from models.qwen35.mtp import MTP


class Cache:
    """State of every layer, so that generation only processes the new token."""

    def __init__(self, model: Qwen35Model) -> None:
        self.layers: list[LayerCache] = [layer.new_cache() for layer in model.decoder_layers()]
        self.length = 0  # tokens processed so far


class Qwen35Model(nn.Module):
    """Token ids -> final hidden states."""

    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            DecoderLayer(config, layer_type) for layer_type in config.layer_types
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Recompute layers in the backward pass: slower, but needs far less memory.
        self.gradient_checkpointing = False

    def decoder_layers(self) -> Iterator[DecoderLayer]:
        for layer in self.layers:
            assert isinstance(layer, DecoderLayer)
            yield layer

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        cache: Cache | None = None,
    ) -> Tensor:
        """``attention_mask``: 1 for real tokens, 0 for padding; must cover cached tokens."""
        x = self.embed_tokens(input_ids)

        start = cache.length if cache is not None else 0
        positions = torch.arange(start, start + input_ids.shape[1], device=x.device)
        rotary = rotary_embedding(self.config, positions, x.dtype)

        padding_mask = None
        if attention_mask is not None and not bool(attention_mask.all()):
            padding_mask = attention_mask.bool()

        recompute = self.gradient_checkpointing and self.training and cache is None
        for index, layer in enumerate(self.decoder_layers()):
            if recompute:
                output = checkpoint(layer, x, rotary, padding_mask, use_reentrant=False)
                assert isinstance(output, Tensor)
                x = output
            else:
                layer_cache = cache.layers[index] if cache is not None else None
                x = layer(x, rotary, padding_mask, layer_cache)

        if cache is not None:
            cache.length += input_ids.shape[1]

        return self.norm(x)


class Qwen35ForCausalLM(nn.Module):
    """Token ids -> a score for every possible next token."""

    def __init__(self, config: Qwen35Config, with_mtp: bool = False) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen35Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp = MTP(config) if with_mtp else None
        self.is_loaded_in_4bit = False  # PEFT reads this to pick its 4-bit LoRA layer
        self.tie_weights()

    def tie_weights(self) -> None:
        """The output layer shares its weight with the embedding."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        cache: Cache | None = None,
    ) -> Tensor:
        """Logits for every position.

        For training, call ``self.model`` and compute the loss in chunks instead: logits for
        4096 tokens and 248k vocabulary entries do not fit in 6 GB.
        """
        hidden = self.model(input_ids, attention_mask, cache)
        return self.lm_head(hidden)

    def mtp_logits(self, input_ids: Tensor) -> Tensor:
        """Logits of the MTP head: position t scores token t+2. One position shorter."""
        if self.mtp is None:
            raise RuntimeError("the model was built without MTP (with_mtp=True)")

        hidden = self.model(input_ids)[:, :-1]
        next_embedding = self.model.embed_tokens(input_ids[:, 1:])
        return self.lm_head(self.mtp(hidden, next_embedding))

    @torch.no_grad()
    def stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_ids: tuple[int, ...] = (),
        repetition_penalty: float = 1.0,
    ) -> Iterator[int]:
        """Generate for one prompt of shape [1, tokens], yielding one token id at a time."""
        cache = Cache(self.model)
        next_input = input_ids
        seen = input_ids[0]

        for _ in range(max_new_tokens):
            hidden = self.model(next_input, cache=cache)
            logits = self.lm_head(hidden[0, -1])
            if repetition_penalty != 1.0:
                logits = penalize_repetition(logits, seen, repetition_penalty)

            token = sample(logits, temperature, top_p)
            if token in eos_ids:
                return

            yield token
            next_input = input_ids.new_tensor([[token]])
            seen = torch.cat((seen, next_input[0]))

    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_ids: tuple[int, ...] = (),
    ) -> Tensor:
        """Like :meth:`stream`, but returns the prompt and all generated tokens at once."""
        new_tokens = list(self.stream(input_ids, max_new_tokens, temperature, top_p, eos_ids))
        return torch.cat((input_ids, input_ids.new_tensor([new_tokens])), dim=1)


def penalize_repetition(logits: Tensor, seen: Tensor, penalty: float) -> Tensor:
    """Make the tokens that already appeared less likely (penalty > 1)."""
    scores = logits[seen]
    lowered = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits.scatter(0, seen, lowered)


def sample(logits: Tensor, temperature: float, top_p: float) -> int:
    """Pick a token id. Temperature 0 always takes the most likely one."""
    if temperature == 0:
        return int(logits.argmax())

    probabilities = (logits.float() / temperature).softmax(dim=-1)
    probabilities, token_ids = probabilities.sort(descending=True)

    # Keep the most likely tokens until their total reaches top_p.
    total_before = probabilities.cumsum(dim=-1) - probabilities
    probabilities[total_before > top_p] = 0
    choice = torch.multinomial(probabilities, num_samples=1)

    return int(token_ids[choice])
