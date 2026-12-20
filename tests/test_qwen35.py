"""models/qwen35 must compute exactly what the reference (transformers) model computes."""

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest
import torch
from safetensors.torch import save_file

from models.qwen35 import Cache, Qwen35Config, load_pretrained
from models.qwen35.decoder import DecoderLayer
from models.qwen35.gated_delta_net import delta_rule

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

TEXT = {
    "vocab_size": 97,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "mrope_section": [2, 1, 1],
    },
}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A small random reference model, and ours loaded from its saved weights."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    ref = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**TEXT)).float().eval()
    with torch.no_grad():  # norms start at 0 / 1; random values also test how they are used
        for p in ref.parameters():
            if p.ndim == 1:
                p.add_(torch.randn_like(p) * 0.1)

    folder = tmp_path_factory.getbasetemp() / "qwen"
    folder.mkdir()
    state = {k: v.clone().contiguous() for k, v in ref.state_dict().items() if "lm_head" not in k}
    state = {k.replace("model.", "model.language_model.", 1): v for k, v in state.items()}
    save_file(state, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({"text_config": TEXT}))
    ours = load_pretrained(str(folder), device="cpu", dtype=torch.float32)

    return ref, ours.eval()


def test_logits_match_reference(pair):
    ref, ours = pair
    ids = torch.randint(0, 97, (2, 150))  # longer than two 64-token chunks
    with torch.no_grad():
        torch.testing.assert_close(ours(ids), ref(ids).logits, atol=1e-4, rtol=1e-4)


def test_left_padding_matches_reference(pair):
    ref, ours = pair
    ids, mask = torch.randint(0, 97, (2, 20)), torch.ones(2, 20, dtype=torch.long)
    mask[0, :7] = 0

    with torch.no_grad():
        a, b = ours(ids, mask), ref(ids, attention_mask=mask).logits

    torch.testing.assert_close(a[mask.bool()], b[mask.bool()], atol=1e-4, rtol=1e-4)


def test_gradients_match_reference(pair):
    ref, ours = pair
    ids = torch.randint(0, 97, (1, 70))
    ours.model.gradient_checkpointing = True
    ours.train()
    ours(ids).logsumexp(-1).sum().backward()
    ref(ids).logits.logsumexp(-1).sum().backward()
    ours.eval()
    expected = dict(ref.named_parameters())

    for name, p in ours.named_parameters():
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, expected[name].grad, atol=1e-2, rtol=1e-3, msg=name)


def test_cached_steps_match_full_pass(pair):
    _, ours = pair
    ids = torch.randint(0, 97, (1, 90))
    cache = Cache(ours.model)

    with torch.no_grad():
        full = ours(ids)
        parts = [ours(ids[:, :70], cache=cache)]
        parts.append(ours(ids[:, 70:75], cache=cache))
        parts += [ours(ids[:, i : i + 1], cache=cache) for i in range(75, 90)]

    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-4, rtol=1e-4)


def test_generate_matches_reference(pair):
    ref, ours = pair
    ids = torch.randint(0, 97, (1, 10))
    expected = ref.generate(ids, max_new_tokens=12, do_sample=False, eos_token_id=None)
    assert ours.generate(ids, 12).tolist() == expected.tolist()


def test_delta_rule_matches_its_definition():
    """The chunked version against the token-by-token formula in its docstring."""
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 130, 1, 4), torch.randn(1, 130, 1, 4), torch.randn(1, 130, 2, 3)
    decay, beta = -torch.rand(1, 130, 2) * 0.1, torch.rand(1, 130, 2)
    out, state = delta_rule(q, k, v, decay, beta, None)
    qn, kn = (x[0, :, 0] / (x[0, :, 0].pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))

    for h in range(2):
        s = torch.zeros(4, 3)
        for t in range(130):
            s = s * decay[0, t, h].exp()
            s = s + beta[0, t, h] * torch.outer(kn[t], v[0, t, h] - s.T @ kn[t])
            torch.testing.assert_close(out[0, t, h], s.T @ qn[t] / 2, atol=1e-5, rtol=1e-4)

        torch.testing.assert_close(state[0, h], s, atol=1e-5, rtol=1e-4)


def test_loading_rejects_incomplete_checkpoints(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": TEXT}))
    save_file({"model.language_model.norm.weight": torch.zeros(32)}, tmp_path / "m.safetensors")
    with pytest.raises(RuntimeError, match="weights missing"):
        load_pretrained(str(tmp_path), device="cpu")


def test_config_reads_nested_text_part():
    cfg = Qwen35Config.from_dict({"text_config": TEXT})
    assert cfg.rope_theta == 10000.0 and cfg.layer_types[3] == "full_attention"


class Adapter(torch.nn.Module):
    """An added module whose output starts at zero."""

    def __init__(self) -> None:
        super().__init__()
        self.down = torch.nn.Linear(32, 4, bias=False)
        self.up = torch.nn.Linear(4, 32, bias=False)

    def reset_parameters(self) -> None:
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def test_added_module_keeps_pretrained_behaviour(pair, tmp_path_factory, monkeypatch):
    ref, _ = pair
    folder = str(tmp_path_factory.getbasetemp() / "qwen")
    build, run = DecoderLayer.__init__, DecoderLayer.forward

    def init(self, config, layer_type):
        build(self, config, layer_type)
        self.adapter = Adapter()

    def forward(self, x, *args):
        return run(self, x, *args) + self.adapter(x)

    monkeypatch.setattr(DecoderLayer, "__init__", init)
    monkeypatch.setattr(DecoderLayer, "forward", forward)
    with pytest.raises(RuntimeError, match="weights missing"):
        load_pretrained(folder, device="cpu", dtype=torch.float32)

    model = load_pretrained(folder, device="cpu", dtype=torch.float32, new_modules=(".adapter.",))
    ids = torch.randint(0, 97, (1, 20))
    with torch.no_grad():
        torch.testing.assert_close(model(ids), ref(ids).logits, atol=1e-4, rtol=1e-4)

    adapter = model.get_submodule("model.layers.0.adapter")
    assert isinstance(adapter, Adapter)
    assert adapter.down.weight.abs().sum() > 0


@pytest.mark.parametrize("checkpointing", [False, True])
def test_training_module_matches_transformers(pair, tmp_path, checkpointing):
    """The same LoRA checkpoint gives the same loss and gradients in both implementations."""
    from models.lightning_module import RustCoderModule

    pair[0].save_pretrained(tmp_path)
    modules = {}
    for name in ("transformers", "custom"):
        module = RustCoderModule(
            model_name=str(tmp_path),
            implementation=name,
            lora_r=4,
            lora_alpha=8,
            gradient_checkpointing=checkpointing,
        )
        module.configure_model()
        modules[name] = module.float()

    lora = {
        name: torch.randn_like(value) * 0.05
        for name, value in modules["custom"].state_dict().items()
        if "lora_" in name
    }
    ids = torch.randint(0, 97, (2, 24))
    mask = torch.ones_like(ids)
    losses, gradients = {}, {}
    for name, module in modules.items():
        trained = {n for n, p in module.named_parameters() if p.requires_grad}
        assert trained == set(lora), name
        module.load_state_dict(lora, strict=False)

        loss = module(ids, mask, ids)
        loss.backward()
        losses[name] = loss.detach()
        gradients[name] = {n: p.grad for n, p in module.named_parameters() if n in lora}

    torch.testing.assert_close(losses["custom"], losses["transformers"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gradients["custom"], gradients["transformers"], atol=1e-4, rtol=1e-2)


def test_training_module_trains_new_modules(pair, tmp_path, monkeypatch):
    from models.lightning_module import RustCoderModule

    build, run = DecoderLayer.__init__, DecoderLayer.forward

    def init(self, config, layer_type):
        build(self, config, layer_type)
        self.adapter = Adapter()

    pair[0].save_pretrained(tmp_path)
    monkeypatch.setattr(DecoderLayer, "__init__", init)
    monkeypatch.setattr(
        DecoderLayer, "forward", lambda self, x, *args: run(self, x, *args) + self.adapter(x)
    )
    module = RustCoderModule(
        model_name=str(tmp_path), implementation="custom", new_modules=[".adapter."], lora_r=4
    )
    module.configure_model()
    trained = {n for n, p in module.named_parameters() if p.requires_grad}
    added = {n for n in trained if ".adapter." in n}
    assert len(added) == 2 * len(TEXT["layer_types"])
    assert all("lora_" in n for n in trained - added)
    assert not any("lora_" in n for n in added)


def test_repetition_penalty_matches_transformers():
    from transformers import RepetitionPenaltyLogitsProcessor

    from models.qwen35.model import penalize_repetition

    tokens = [3, 7, 3, 49, 0, 12]
    logits = torch.randn(50)
    processor = RepetitionPenaltyLogitsProcessor(1.3)
    expected = processor(torch.LongTensor([tokens]), torch.FloatTensor([logits.tolist()]))[0]
    torch.testing.assert_close(penalize_repetition(logits, torch.tensor(tokens), 1.3), expected)


class _Words:
    """A tokenizer for prompts such as "5 17 3"."""

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        return {"input_ids": [int(word) for word in text.split()]}

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return 0 if token == "<|endoftext|>" else None

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool) -> str:
        words = [str(i) for i in ids.tolist()]
        return " ".join(words[: words.index("0")] if "0" in words else words)


def test_batched_answers_equal_single_ones(pair):
    """eval/ generates several answers at once; the padding must not change them."""
    from eval.hf_types import as_generating, complete

    model, tok = as_generating(pair[0]), cast("PreTrainedTokenizerBase", _Words())
    prompts = ["5 17 3 9 22 41 8 60 12", "7 7 31", "90 2 14 55 6"]
    batch = complete(model, tok, prompts, 12)
    assert batch == [complete(model, tok, [prompt], 12)[0] for prompt in prompts]
    assert len(set(batch)) > 1


def test_a_runaway_line_stops_only_that_answer():
    import torch

    from eval.hf_types import runaway_stop

    tok = cast("PreTrainedTokenizerBase", _Words())
    stop = cast("Callable[..., torch.Tensor]", runaway_stop(tok, start=1, max_line=20))
    looping = torch.tensor([[9] + [11] * 30])  # "11 11 11 ..." without a line break
    short = torch.tensor([[9] + [11] * 3])
    assert stop(looping, None).tolist() == [True]
    assert stop(short, None).tolist() == [False]
