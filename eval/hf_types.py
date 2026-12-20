"""Load the models evaluated in eval/ and give them a usable type.

The type stubs of transformers make ``generate`` uncallable, so the part that is really used
is described here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    import torch
    from torch import BoolTensor, LongTensor, Tensor
    from transformers import PreTrainedTokenizerBase


class GeneratingModel(Protocol):
    @property
    def device(self) -> torch.device: ...

    def generate(self, input_ids: Tensor, **options: object) -> Tensor: ...


def as_generating(model: object) -> GeneratingModel:
    """Check that the model can generate text, and give it a usable type."""
    if not callable(getattr(model, "generate", None)):
        raise TypeError(f"{type(model).__name__} cannot generate text")

    return cast(GeneratingModel, model)


def load_base(name: str, load_in_4bit: bool, trust_remote_code: bool = False) -> GeneratingModel:
    """A published model, or a folder written by `python train.py export`."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = None
    if load_in_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,  # as in training
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        name,
        trust_remote_code=trust_remote_code,
        dtype=torch.bfloat16,
        quantization_config=quant,
        use_kernels=False,  # hub kernels break with this triton build
        device_map="cuda",
    )
    model.eval()
    return as_generating(model)


def load_checkpoint(path: Path, load_in_4bit: bool) -> tuple[GeneratingModel, str]:
    """A training checkpoint (base model + LoRA). Also returns the name of the base model."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from models.lightning_module import load_trained, read_checkpoint

    module = load_trained(read_checkpoint(path), load_in_4bit)
    if not load_in_4bit:
        import torch

        module.to("cuda" if torch.cuda.is_available() else "cpu")

    module.peft.config.use_cache = True  # training turns it off
    return as_generating(module.peft), module.model_name


MAX_LINE = 400  # characters; rustfmt keeps lines near 100


def runaway_stop(tok: PreTrainedTokenizerBase, start: int, max_line: int = MAX_LINE) -> object:
    """Stops an answer whose current line grows past ``max_line`` characters.

    Such a line is a loop (``_or_eof_or_eof...``) that would otherwise run to the token limit.
    """
    import torch
    from transformers import StoppingCriteria

    class RunawayLine(StoppingCriteria):
        def __call__(
            self, input_ids: LongTensor, scores: tuple[Tensor] | None, **_: object
        ) -> BoolTensor:
            done = []
            for row in input_ids:
                # A token has at least one character, so max_line tokens hold the whole line.
                text = str(
                    tok.decode(row[max(start, len(row) - max_line) :], skip_special_tokens=True)
                )
                done.append(len(text.rsplit("\n", 1)[-1]) > max_line)

            return cast("BoolTensor", torch.tensor(done, device=input_ids.device))

    return RunawayLine()


def complete(
    model: GeneratingModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int,
    **options: object,
) -> list[str]:
    """Greedy answers to several prompts at once.

    Shorter prompts are padded on the left. Qwen3.5 ignores the padding in both kinds of
    attention, so the answers do not depend on the batch (tests/test_agent_eval.py).
    """
    import torch

    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    width = max(len(x) for x in ids)
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    if not isinstance(pad, int):
        raise TypeError("the tokenizer has no <|endoftext|> token")

    input_ids = torch.tensor([[pad] * (width - len(x)) + list(x) for x in ids])
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])
    end = tok.convert_tokens_to_ids("<|im_end|>")
    settings: dict[str, object] = {
        "attention_mask": mask.to(model.device),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": pad,
        "eos_token_id": [end, pad] if isinstance(end, int) else pad,
    }
    if "stopping_criteria" not in options:
        from transformers import StoppingCriteriaList

        settings["stopping_criteria"] = StoppingCriteriaList([runaway_stop(tok, width)])

    with torch.no_grad():
        out = model.generate(input_ids.to(model.device), **(settings | options))

    return [str(tok.decode(row[width:], skip_special_tokens=True)) for row in out]
