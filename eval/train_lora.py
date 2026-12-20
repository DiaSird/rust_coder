"""
Rust特化 LoRA 学習スクリプト（継続事前学習 CPT / SFT 兼用）
対象: RTX 3060 6GB, Qwen3.5-0.8B-Base などの小型モデル

使い方:
  # 1) 継続事前学習（Rustコードを詰めて学習 + FIM）
  python train_lora.py --mode cpt --data rust_corpus.jsonl --text_field content --out ckpt/cpt

  # 2) SFT（instruction / response 形式）
  python train_lora.py --mode sft --data sft.jsonl --base ckpt/cpt-merged --out ckpt/sft

必要: torch, transformers, peft, datasets, bitsandbytes
      Qwen3.5 系は Gated DeltaNet 用に flash-linear-attention / causal-conv1d を入れると高速
注意: この雛形は未実行です。最初は --max_steps 20 で動作とVRAMを確認してください。
"""

import argparse
import json
import os
import random
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cpt", "sft"], required=True)
    p.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--data", required=True, help="jsonl ファイル or HF データセット名")
    p.add_argument("--text_field", default="content")
    p.add_argument("--prompt_field", default="instruction")
    p.add_argument("--response_field", default="response")
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--fim_rate", type=float, default=0.5)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--grad_accum", type=int, default=32)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--out", required=True)

    return p.parse_args()


def load_any(path):
    if path.endswith(".jsonl") or path.endswith(".json"):
        return load_dataset("json", data_files=path, split="train")

    return load_dataset(path, split="train")


def apply_fim(text, tok, rate):
    """コードを prefix/middle/suffix に分割して PSM 形式に並べ替える（補完能力用）"""
    if random.random() > rate or len(text) < 64:
        return text
    if any(t not in tok.get_vocab() for t in FIM_TOKENS):
        return text  # FIMトークンが無いモデルでは何もしない

    a, b = sorted(random.sample(range(len(text)), 2))
    pre, mid, suf = text[:a], text[a:b], text[b:]
    return f"{FIM_TOKENS[0]}{pre}{FIM_TOKENS[1]}{suf}{FIM_TOKENS[2]}{mid}"


def build_cpt(ds, tok, args):
    def tokenize(batch):
        texts = [apply_fim(t, tok, args.fim_rate) + tok.eos_token for t in batch[args.text_field]]
        return tok(texts, add_special_tokens=False)

    ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names, num_proc=4)

    def pack(batch):  # 連結して seq_len ごとに切る（パディング無駄ゼロ）
        ids = sum(batch["input_ids"], [])
        n = (len(ids) // args.seq_len) * args.seq_len
        chunks = [ids[i : i + args.seq_len] for i in range(0, n, args.seq_len)]

        return {"input_ids": chunks, "labels": [c[:] for c in chunks]}

    return ds.map(pack, batched=True, remove_columns=ds.column_names, batch_size=2000)


def build_sft(ds, tok, args):
    def fmt(ex):
        msgs = [{"role": "user", "content": ex[args.prompt_field]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tok(ex[args.response_field] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + r_ids)[: args.seq_len]
        labels = ([-100] * len(p_ids) + r_ids)[: args.seq_len]  # 指示部分は損失に入れない

        return {"input_ids": ids, "labels": labels}

    return ds.map(fmt, remove_columns=ds.column_names, num_proc=4)


class ProgressCallback(TrainerCallback):
    """<out>/progress.jsonl に学習状況を追記する（src/dashboard.py が読む）"""

    def __init__(self, out_dir, mode):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "progress.jsonl")
        self.mode = mode
        self.t0 = time.time()

    def _write(self, row):
        row.update(time=time.time(), elapsed=time.time() - self.t0, mode=self.mode)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def on_train_begin(self, args, state, control, **kw):
        self._write({"event": "begin", "step": state.global_step, "max_steps": state.max_steps})

    def on_log(self, args, state, control, logs=None, **kw):
        row = {
            "event": "log",
            "step": state.global_step,
            "max_steps": state.max_steps,
            "epoch": state.epoch,
        }
        row.update({k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))})
        if torch.cuda.is_available():
            row["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30

        self._write(row)

    def on_save(self, args, state, control, **kw):
        self._write({"event": "save", "step": state.global_step, "max_steps": state.max_steps})

    def on_train_end(self, args, state, control, **kw):
        self._write({"event": "end", "step": state.global_step, "max_steps": state.max_steps})


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        L = max(len(f["input_ids"]) for f in feats)
        ids = [f["input_ids"] + [self.pad_id] * (L - len(f["input_ids"])) for f in feats]
        lab = [f["labels"] + [-100] * (L - len(f["labels"])) for f in feats]
        att = [[1] * len(f["input_ids"]) + [0] * (L - len(f["input_ids"])) for f in feats]

        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(att),
        }


def main():
    args = parse_args()
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Qwen3.5 は視覚エンコーダ付きで公開されている。CausalLM で読めない場合は
    # モデルカードの指示に従いテキスト部分だけを読み込むこと。
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        target_modules="all-linear",  # 埋め込み(248k語彙)は凍結してVRAM節約
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_any(args.data)
    if args.mode == "cpt":
        train = build_cpt(ds, tok, args)
        collator = DataCollatorForLanguageModeling(tok, mlm=False)
        lr = args.lr or 2e-4
    else:
        train = build_sft(ds, tok, args)
        collator = PadCollator(tok.pad_token_id)
        lr = args.lr or 1e-4

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,  # 実効 32×4096 ≒ 13万トークン/step
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        dataloader_num_workers=2,
        report_to="none",
    )
    Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        data_collator=collator,
        callbacks=[ProgressCallback(args.out, args.mode)],
    ).train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    # 次段階へ進む前に merge_and_unload() で統合したモデルを保存しておくと扱いやすい


if __name__ == "__main__":
    main()
