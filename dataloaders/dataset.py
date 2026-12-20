"""Tokenization for the two training stages (pure functions, easy to test).

CPT (continued pre-training): Rust source files, part of them rearranged into
fill-in-the-middle (FIM) form, concatenated and cut into fixed-length chunks.
SFT: instruction / response pairs in the model's chat format; only the
response tokens are trained (prompt labels are -100).
"""

from __future__ import annotations

import json

import random
import zlib
from typing import Any, Iterable

FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
IGNORE = -100


def has_fim_tokens(tokenizer) -> bool:
    vocab = tokenizer.get_vocab()
    return all(t in vocab for t in FIM_TOKENS)


def apply_fim(text: str, rate: float, rng: random.Random, enabled: bool = True) -> str:
    """Rearrange `text` into PSM order (prefix, suffix, middle) with probability `rate`."""
    if not enabled or len(text) < 64 or rng.random() >= rate:
        return text

    a, b = sorted(rng.sample(range(len(text)), 2))
    pre, mid, suf = text[:a], text[a:b], text[b:]
    return f"{FIM_TOKENS[0]}{pre}{FIM_TOKENS[1]}{suf}{FIM_TOKENS[2]}{mid}"


def pack(token_lists: Iterable[list[int]], seq_len: int) -> list[list[int]]:
    """Concatenate token lists and cut them into chunks of exactly `seq_len` (remainder dropped)."""
    flat: list[int] = []
    for ids in token_lists:
        flat.extend(ids)

    n = (len(flat) // seq_len) * seq_len
    return [flat[i : i + seq_len] for i in range(0, n, seq_len)]


def tokenize_cpt_batch(
    batch: dict[str, list], tokenizer, text_field: str, fim_rate: float, seed: int
) -> dict[str, list]:
    """datasets.map(batched=True) function: text -> token ids (+ EOS), with FIM."""
    rng = random.Random(seed * 1_000_003 + zlib.crc32(batch[text_field][0][:256].encode("utf-8")))
    fim = has_fim_tokens(tokenizer)
    texts = [apply_fim(t, fim_rate, rng, fim) + tokenizer.eos_token for t in batch[text_field]]

    return {"input_ids": tokenizer(texts, add_special_tokens=False)["input_ids"]}


def pack_batch(batch: dict[str, list], seq_len: int) -> dict[str, list]:
    """datasets.map(batched=True) function: token lists -> fixed-length chunks."""
    chunks = pack(batch["input_ids"], seq_len)
    return {"input_ids": chunks}


def sft_example(
    example: dict[str, Any], tokenizer, prompt_field: str, response_field: str, seq_len: int
) -> dict[str, list[int]]:
    """One instruction / response pair -> input_ids and labels (prompt masked).

    An optional ``context`` column holds the messages between the two, for example a wrong
    answer and the compiler error that the response fixes. They are part of the masked prompt.
    Pairs longer than ``seq_len`` come back empty and are filtered out.
    """
    context = example.get("context") or []
    if isinstance(context, str):  # stored as JSON text, so that every row has the same type
        context = json.loads(context) if context else []

    msgs = [{"role": "user", "content": example[prompt_field]}, *context]
    # Same prompt as in serve/chat.py and eval/agent_eval.py: the answer follows an empty
    # thinking block. Without the flag, Qwen3.5 leaves an open "<think>" before the answer.
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tokenizer(example[response_field] + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]

    if len(p_ids) + len(r_ids) > seq_len:
        # A cut-off response would teach the model to stop mid-file; drop the pair instead.
        return {"input_ids": [], "labels": []}

    return {"input_ids": p_ids + r_ids, "labels": [IGNORE] * len(p_ids) + r_ids}


class PadCollator:
    """Right-pad a batch. Without "labels" in the features, labels = input_ids (CPT)."""

    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, feats: list[dict[str, list[int]]]):
        import torch

        length = max(len(f["input_ids"]) for f in feats)
        ids, labels, mask = [], [], []
        for f in feats:
            n = len(f["input_ids"])
            pad = length - n
            ids.append(list(f["input_ids"]) + [self.pad_id] * pad)
            lab = list(f["labels"]) if "labels" in f else list(f["input_ids"])
            labels.append(lab + [IGNORE] * pad)
            mask.append([1] * n + [0] * pad)

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }
