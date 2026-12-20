"""Training pipeline tests (run inside the train container: needs torch / lightning / peft).

The end-to-end test builds a tiny random Qwen2 model and a BPE tokenizer
offline, trains a few LoRA steps on CPU with train.py's LightningCLI, then
exports the merged model and generates from it.
"""

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("peft")

from eval.hf_types import as_generating  # noqa: E402
from dataloaders.dataset import (  # noqa: E402
    FIM_TOKENS,
    IGNORE,
    PadCollator,
    apply_fim,
    pack,
    sft_example,
)

RUST = [
    f"pub fn add_{i}(a: i32, b: i32) -> i32 {{\n    a + b + {i}\n}}\n\n"
    f"#[cfg(test)]\nmod tests {{\n    use super::*;\n    #[test]\n    fn t() {{ assert_eq!(add_{i}(1, 2), {3 + i}); }}\n}}\n"
    for i in range(60)
]


# ---------------------------------------------------------------------------
def test_apply_fim_reorders_and_keeps_content():
    rng = random.Random(0)
    text = RUST[0]
    out = apply_fim(text, 1.0, rng)
    assert out.startswith(FIM_TOKENS[0])
    pre = out[len(FIM_TOKENS[0]) : out.index(FIM_TOKENS[1])]
    suf = out[out.index(FIM_TOKENS[1]) + len(FIM_TOKENS[1]) : out.index(FIM_TOKENS[2])]
    mid = out[out.index(FIM_TOKENS[2]) + len(FIM_TOKENS[2]) :]
    assert pre + mid + suf == text
    assert apply_fim(text, 0.0, rng) == text
    assert apply_fim(text, 1.0, rng, enabled=False) == text


def test_pack_fixed_length_drops_remainder():
    chunks = pack([[1, 2, 3], [4, 5], [6, 7, 8, 9]], 4)
    assert chunks == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_pad_collator_masks_padding_and_prompt():
    batch = PadCollator(0)(
        [
            {"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]},
            {"input_ids": [8], "labels": [8]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE, 6, 7], [8, IGNORE, IGNORE]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    # CPT features have no labels: labels = input_ids
    assert PadCollator(0)([{"input_ids": [1, 2]}])["labels"].tolist() == [[1, 2]]


def test_data_folder_expands_to_files(tmp_path):
    from dataloaders.datamodule import _expand

    (tmp_path / "sub").mkdir()
    (tmp_path / "a.jsonl").write_text("{}\n")
    (tmp_path / "sub" / "b.jsonl").write_text("{}\n")
    (tmp_path / "notes.txt").write_text("x")
    assert [p[len(str(tmp_path)) + 1 :].replace("\\", "/") for p in _expand(str(tmp_path))] == [
        "a.jsonl",
        "sub/b.jsonl",
    ]
    assert _expand("data/x.jsonl") == ["data/x.jsonl"]


# ---------------------------------------------------------------------------
def _tiny_model(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    specials = ["<unk>", "<|endoftext|>", *FIM_TOKENS]
    tk.train_from_iterator(RUST * 3, trainers.BpeTrainer(vocab_size=400, special_tokens=specials))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<|endoftext|>", unk_token="<unk>", pad_token="<|endoftext|>"
    )
    tok.chat_template = "{% for m in messages %}USER: {{ m['content'] }}\n{% endfor %}ASSISTANT: "
    eos_id = tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(eos_id, int)
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
    )
    path = tmp_path / "tiny"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    tok.save_pretrained(path)

    return str(path), tok


def test_sft_prompt_has_a_closed_thinking_block(tmp_path):
    """Training and generation must see the same prompt (serve/chat.py, eval/agent_eval.py)."""
    _, tok = _tiny_model(tmp_path)
    tok.chat_template = (
        "{{ messages[0].content }}"
        "{% if enable_thinking is false %} closed{% else %} open{% endif %}"
    )
    ids = sft_example({"q": "add", "a": "fn"}, tok, "q", "a", 512)["input_ids"]
    expected = tok("add closed", add_special_tokens=False)["input_ids"]
    assert ids[: len(expected)] == expected


def test_sft_example_masks_prompt(tmp_path):
    _, tok = _tiny_model(tmp_path)
    ex = sft_example({"q": "add two numbers", "a": RUST[1]}, tok, "q", "a", 512)
    n_prompt = sum(1 for x in ex["labels"] if x == IGNORE)
    assert n_prompt > 0
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert ex["input_ids"][-1] == tok.eos_token_id


@pytest.mark.parametrize("mode", ["cpt", "sft"])
def test_fit_and_export_end_to_end(tmp_path, mode, capsys):
    import train

    model_dir, _ = _tiny_model(tmp_path)
    data = tmp_path / "data.jsonl"
    with open(data, "w", encoding="utf-8") as f:
        for i, code in enumerate(RUST * 4):  # > 8 micro-batches: resume lands mid-epoch
            f.write(
                json.dumps({"content": code, "instruction": f"write add_{i}", "response": code})
                + "\n"
            )

    root = tmp_path / "run"
    # The real configs pin checkpoint dirpaths under ckpt/; point them at tmp_path.
    config = tmp_path / f"{mode}.yaml"
    text = open("configs/coder_qwen35_4b.yaml", encoding="utf-8").read()
    text = text.replace("ckpt/coder_qwen35_4b", root.as_posix())
    config.write_text(text.replace("mode: sft", f"mode: {mode}"), encoding="utf-8")
    args = [
        "fit",
        "-c",
        str(config),
        "--model.model_name",
        model_dir,
        "--model.load_in_4bit",
        "false",
        "--trainer.precision",
        "bf16-true",
        "--model.optimizer",
        "adamw",
        "--model.lora_r",
        "4",
        "--model.lora_alpha",
        "8",
        "--data.train_files",
        str(data),
        "--data.val_fraction",
        "0.1",
        "--data.seq_len",
        "64" if mode == "cpt" else "512",  # SFT drops pairs longer than seq_len
        "--data.num_workers",
        "0",
        "--data.num_proc",
        "1",
        "--data.cache_dir",
        str(tmp_path / "cache"),
        "--trainer.accelerator",
        "cpu",
        "--trainer.max_steps",
        "4",
        "--trainer.max_epochs",
        "100",  # not -1: Lightning then builds the loader before restoring (resume path)
        "--trainer.accumulate_grad_batches",
        "2",
        "--trainer.val_check_interval",
        "4",
        "--trainer.limit_val_batches",
        "2",
        "--trainer.default_root_dir",
        str(root),
        "--trainer.enable_progress_bar",
        "false",
    ]
    train._cli(args)

    events = [json.loads(line) for line in open(root / "progress.jsonl", encoding="utf-8")]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "begin" and kinds[-1] == "end" and "log" in kinds
    logs = [e for e in events if e["event"] == "log"]
    assert logs[-1]["step"] == 4 and logs[-1]["max_steps"] == 4
    assert all(e["mode"] == mode for e in events)
    assert "loss" in logs[-1] and "learning_rate" in logs[-1]

    last = next(root.rglob("last.ckpt"))
    # Resume must continue mid-epoch, not replay data from batch 0.
    train._cli([*args[:-6], "--trainer.max_steps", "6", *args[-4:], "--ckpt_path", str(last)])
    steps = [json.loads(x).get("step") for x in open(root / "progress.jsonl", encoding="utf-8")]
    assert 6 in steps
    assert "[data] resume: skipping 8 micro-batches" in capsys.readouterr().out

    state = torch.load(last, map_location="cpu", weights_only=False)["state_dict"]
    assert state and all("lora_" in k for k in state), "checkpoint must hold only LoRA weights"

    # The checkpoint can be evaluated directly, and can be the start of a new run.
    from hf_types import load_checkpoint

    generating, base = load_checkpoint(last, load_in_4bit=False)
    assert base == model_dir and callable(generating.generate)

    other = tmp_path / "next"
    args[args.index("--trainer.default_root_dir") + 1] = str(other)
    config.write_text(config.read_text("utf-8").replace(root.as_posix(), other.as_posix()))
    train._cli([*args, "--model.init_from", str(last), "--model.lr", "0"])
    first = torch.load(next(other.rglob("last.ckpt")), map_location="cpu", weights_only=False)
    assert all(torch.equal(first["state_dict"][k], v) for k, v in state.items())

    out = tmp_path / "export"
    train.export(["--ckpt", str(last), "--out", str(out)])
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = AutoModelForCausalLM.from_pretrained(out)
    tok = AutoTokenizer.from_pretrained(out)
    assert not any("lora" in n for n, _ in merged.named_parameters())
    ids = tok("pub fn", return_tensors="pt").input_ids
    gen = as_generating(merged).generate(
        ids, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id
    )
    assert gen.shape[1] > ids.shape[1]


def test_chunked_loss_matches_full_loss(tmp_path):
    from transformers import AutoModelForCausalLM

    from models.lightning_module import chunked_causal_lm_loss

    model_dir, tok = _tiny_model(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    ids = tok(RUST[0] + RUST[1], return_tensors="pt").input_ids
    labels = ids.clone()
    labels[:, :5] = IGNORE
    full = model(input_ids=ids, labels=labels).loss
    hidden = model.get_decoder()(input_ids=ids).last_hidden_state
    output_layer = model.get_output_embeddings()
    assert output_layer is not None
    weight = output_layer.weight

    for chunk in (1, 7, 1024):
        assert torch.allclose(
            chunked_causal_lm_loss(hidden, labels, weight, chunk), full, atol=1e-5
        )


def test_resumable_sampler_skips_then_reshuffles():
    from dataloaders.datamodule import ResumableSampler

    full = list(ResumableSampler(10, seed=1))
    state = iter([(0, 4), (1, 0)])
    s = ResumableSampler(10, seed=1, progress=lambda: next(state))
    assert len(s) == 10 and list(s) == full[4:]
    second = list(s)  # next epoch: full, different order, no skip
    assert sorted(second) == list(range(10)) and second != full
