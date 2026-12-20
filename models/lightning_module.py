"""LightningModule: LoRA fine-tuning of a small causal LM for Rust (CPT and SFT).

Design (docs/design.md, section 4, for a 6 GB GPU):
  - LoRA on all linear layers (r / alpha = 64 / 128); embeddings frozen
    (the ~250k-token vocabulary would cost too much memory).
  - bf16 weights (`trainer.precision: bf16-true`), gradient checkpointing.
  - Paged AdamW 8-bit (bitsandbytes), falls back to AdamW without it.
  - Cosine schedule with linear warm-up (warmup_ratio of all optimizer steps).
  - The vocabulary projection + loss run in chunks (`loss_chunk_size`), so the
    [seq_len, vocab] logits never exist at once.

Checkpoints hold only the trainable (LoRA) weights plus the optimizer state;
the base model is reloaded from `model_name`. `python train.py export` merges
the LoRA weights into the base model and saves a Hugging Face model folder
that eval/eval_multiple.py and the next training stage can load.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from peft import PeftModel
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig
from torch import nn
from torch.optim import Optimizer
from torch.utils.checkpoint import checkpoint
from transformers import BitsAndBytesConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast

from models.qwen35.model import Qwen35ForCausalLM

IGNORE_INDEX = -100


def _ce_sum(hidden: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Summed next-token cross-entropy of one chunk (logits are fp32 only inside)."""
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )


def chunked_causal_lm_loss(
    hidden: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Mean next-token loss without materializing [seq, vocab] logits.

    With a ~250k vocabulary, full logits of 4096 tokens take ~2 GB in bf16 and
    ~4 GB in fp32 for the loss. Each chunk's logits are recomputed in the
    backward pass (activation checkpointing), so only one chunk exists at a time.
    """
    hidden = hidden[:, :-1]
    target = labels[:, 1:]
    count = (target != IGNORE_INDEX).sum()
    total = hidden.new_zeros((), dtype=torch.float32)

    for start in range(0, hidden.size(1), chunk_size):
        part = checkpoint(
            _ce_sum,
            hidden[:, start : start + chunk_size],
            target[:, start : start + chunk_size],
            weight,
            use_reentrant=False,
        )
        assert isinstance(part, torch.Tensor)
        total = total + part

    return total / count.clamp(min=1)


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def load_trained(
    checkpoint: Mapping[str, Any], load_in_4bit: bool, implementation: str | None = None
) -> RustCoderModule:
    """The trained model of a checkpoint, ready to generate text."""
    hparams = {k: v for k, v in checkpoint["hyper_parameters"].items() if not k.startswith("_")}
    hparams |= {"gradient_checkpointing": False, "load_in_4bit": load_in_4bit, "init_from": None}
    if implementation:
        hparams["implementation"] = implementation

    module = RustCoderModule(**hparams)
    module.configure_model()
    module.load_trained_weights(checkpoint["state_dict"])
    module.peft.eval()
    return module


class RustCoderModule(pl.LightningModule):
    """
    Args:
        model_name: Hugging Face model id or local folder (a merged checkpoint
            of the previous stage, e.g. outputs/export/cpt).
        lora_r, lora_alpha, lora_dropout: LoRA settings.
        target_modules: "all-linear" or a list of module names.
        gradient_checkpointing: Recompute activations in the backward pass.
        attn_implementation: "sdpa" (default) or "eager" / "flash_attention_2".
        implementation: "transformers", or "custom" for our own models/qwen35 (Qwen3.5
            only). Both use the same weight names, so LoRA checkpoints fit either one.
        new_modules: Only with "custom": parts of the names of modules you added to
            models/qwen35, e.g. [".my_adapter."]. They are trained along with the LoRA.
        init_from: Checkpoint of an earlier run whose LoRA weights are the starting point of
            this one (new optimizer, step 0). To continue an interrupted run, use
            ``--ckpt_path`` instead.
        load_in_4bit: QLoRA. Load the frozen base in bitsandbytes NF4 (for the 4B
            coder on a 6 GB GPU). Use with ``trainer.precision: bf16-mixed``.
        use_kernels: Let transformers swap in Hugging Face Hub kernels. Off by
            default: with the image's triton they fail to import.
        lr: Peak learning rate (CPT 2e-4 / SFT 1e-4).
        weight_decay: AdamW weight decay.
        warmup_ratio: Linear warm-up as a share of all optimizer steps.
        min_lr_ratio: Cosine decay floor as a share of lr.
        optimizer: "paged_adamw_8bit" or "adamw".
        betas: Adam betas.
        loss_chunk_size: Tokens per chunk of the vocabulary projection + loss
            (memory: chunk x vocab logits instead of seq_len x vocab).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-4B",
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.0,
        target_modules: str | list[str] = "all-linear",
        gradient_checkpointing: bool = True,
        attn_implementation: str = "sdpa",
        use_kernels: bool = False,
        lr: float = 2e-4,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.03,
        min_lr_ratio: float = 0.1,
        optimizer: str = "paged_adamw_8bit",
        betas: tuple[float, float] = (0.9, 0.95),
        loss_chunk_size: int = 256,
        load_in_4bit: bool = False,
        implementation: str = "transformers",
        new_modules: list[str] | None = None,
        init_from: str | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.gradient_checkpointing = gradient_checkpointing
        self.attn_implementation = attn_implementation
        self.use_kernels = use_kernels
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.min_lr_ratio = min_lr_ratio
        self.optimizer_name = optimizer
        self.betas = (float(betas[0]), float(betas[1]))
        self.loss_chunk_size = loss_chunk_size
        self.load_in_4bit = load_in_4bit
        self.implementation = implementation
        self.new_modules = tuple(new_modules or ())
        self.init_from = init_from
        # Checkpoints store only LoRA weights; the frozen base comes from model_name.
        self.strict_loading = False
        self.model: PeftModel | None = None

    # ------------------------------------------------------------------
    def configure_model(self) -> None:
        """Build the network (called by Lightning before fit / on first use)."""
        if self.model is not None:
            return

        if self.implementation == "custom":
            peft_model = self._build_custom()
        elif self.implementation == "transformers":
            peft_model = self._build_transformers()
        else:
            raise ValueError(f"unknown implementation {self.implementation!r}")

        # HF loads in eval mode; Lightning keeps module modes, and gradient
        # checkpointing is skipped unless the module is in training mode.
        peft_model.train()
        self.model = peft_model
        if self.init_from:
            self.load_trained_weights(read_checkpoint(self.init_from)["state_dict"])
            print(f"[model] starting from the weights of {self.init_from}", flush=True)

        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_model.parameters())
        print(
            f"[model] trainable {trainable / 1e6:.1f}M / {total / 1e6:.1f}M parameters",
            flush=True,
        )

    def load_trained_weights(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load the LoRA weights of a checkpoint; fails when some are missing."""
        if missing := [k for k in self.state_dict() if "lora_" in k and k not in state]:
            raise RuntimeError(f"the checkpoint does not match the model: no {missing[0]}")

        self.load_state_dict(state, strict=False)

    def _build_custom(self) -> PeftModel:
        """Our own model code (models/qwen35) with LoRA on top."""
        from peft import LoraConfig

        from models.qwen35 import load_pretrained

        base = load_pretrained(
            self.model_name,
            device=f"cuda:{torch.cuda.current_device()}" if self.load_in_4bit else "cpu",
            load_in_4bit=self.load_in_4bit,
            new_modules=self.new_modules,
        )
        base.model.gradient_checkpointing = self.gradient_checkpointing

        # PEFT knows "all-linear" only for transformers models, so list the layers here.
        targets = self.target_modules
        if targets == "all-linear":
            targets = [
                name
                for name, module in base.named_modules()
                if isinstance(module, nn.Linear)
                and module is not base.lm_head
                and not self._is_new(name + ".")
            ]

        lora = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=targets,
        )
        # PEFT's type hints only mention transformers models; any nn.Module works.
        peft_model = PeftModel(cast(PreTrainedModel, base), lora)

        for name, parameter in peft_model.named_parameters():
            if self._is_new(name):
                parameter.requires_grad_(True)

        return peft_model

    def _is_new(self, name: str) -> bool:
        return any(part in name for part in self.new_modules)

    def _build_transformers(self) -> PeftModel:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        if self.new_modules:
            raise ValueError('new_modules needs implementation: "custom"')

        # Qwen3.5 is published with a vision encoder; AutoModelForCausalLM loads
        # the text part. Adjust here if a model card requires another class.
        base = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16,
            attn_implementation=self.attn_implementation,
            use_kernels=self.use_kernels,
            quantization_config=self._quant_config(),
            device_map={"": torch.cuda.current_device()} if self.load_in_4bit else None,
        )
        if not isinstance(base, PreTrainedModel):
            raise TypeError(f"{self.model_name} did not load as a PreTrainedModel")

        base.config.use_cache = False
        if self.gradient_checkpointing:
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            base.enable_input_require_grads()

        lora = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.target_modules,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base, lora)
        assert isinstance(peft_model, PeftModel)
        return peft_model

    def _quant_config(self) -> BitsAndBytesConfig | None:
        if not self.load_in_4bit:
            return None

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    @property
    def peft(self) -> PeftModel:
        if self.model is None:
            raise RuntimeError("configure_model() has not been called")

        return self.model

    def custom_model(self) -> Qwen35ForCausalLM | None:
        """The models/qwen35 model, or None when transformers is used."""
        base: nn.Module = self.peft.get_base_model()
        return base if isinstance(base, Qwen35ForCausalLM) else None

    def _causal_lm(self) -> PreTrainedModel:
        base = self.peft.get_base_model()
        if not isinstance(base, PreTrainedModel):
            raise TypeError(f"unexpected base model type {type(base).__name__}")

        return base

    # ------------------------------------------------------------------
    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Language-model loss (mean over label tokens)."""
        custom = self.custom_model()
        if custom is not None:
            hidden = custom.model(input_ids, attention_mask)
            return chunked_causal_lm_loss(
                hidden, labels, custom.lm_head.weight, self.loss_chunk_size
            )

        causal_lm = self._causal_lm()
        decoder = causal_lm.get_decoder()
        if not isinstance(decoder, nn.Module):
            raise TypeError("model has no decoder module")

        out = decoder(input_ids=input_ids, attention_mask=attention_mask)
        if not isinstance(out, BaseModelOutputWithPast) or out.last_hidden_state is None:
            raise TypeError(f"unexpected decoder output {type(out).__name__}")

        head = causal_lm.get_output_embeddings()
        if not isinstance(head, nn.Linear):
            raise TypeError("model has no linear output projection")

        return chunked_causal_lm_loss(
            out.last_hidden_state, labels, head.weight, self.loss_chunk_size
        )

    def _optimizer(self) -> Optimizer:
        opt = self.optimizers(use_pl_optimizer=False)
        if isinstance(opt, list):
            opt = opt[0]

        assert isinstance(opt, Optimizer)
        return opt

    def training_step(self, batch: Mapping[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss = self(batch["input_ids"], batch["attention_mask"], batch["labels"])
        tokens = (batch["labels"] != IGNORE_INDEX).sum()
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        self.log("train/tokens", tokens.float(), on_step=True, on_epoch=False, reduce_fx="sum")
        lr = float(self._optimizer().param_groups[0]["lr"])
        self.log("train/lr", lr, on_step=True, on_epoch=False)

        return loss

    def validation_step(self, batch: Mapping[str, torch.Tensor], batch_idx: int) -> None:
        loss = self(batch["input_ids"], batch["attention_mask"], batch["labels"])
        self.log("val/loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

    def on_validation_epoch_end(self) -> None:
        loss = self.trainer.callback_metrics.get("val/loss")
        if loss is not None:
            self.log("val/ppl", torch.exp(loss.float().clamp(max=20)))

    # ------------------------------------------------------------------
    def _make_optimizer(self, params: list[nn.Parameter]) -> Optimizer:
        if self.optimizer_name == "paged_adamw_8bit":
            try:
                from bitsandbytes.optim.adamw import PagedAdamW8bit
            except ImportError:
                print("[optim] bitsandbytes not installed: using torch AdamW", flush=True)
            else:
                return PagedAdamW8bit(
                    params, lr=self.lr, betas=self.betas, weight_decay=self.weight_decay
                )
        elif self.optimizer_name != "adamw":
            raise ValueError(f"unknown optimizer {self.optimizer_name!r}")

        return torch.optim.AdamW(
            params, lr=self.lr, betas=self.betas, weight_decay=self.weight_decay
        )

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        params = [p for p in self.peft.parameters() if p.requires_grad]
        opt = self._make_optimizer(params)

        total = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup = int(total * self.warmup_ratio)
        floor = self.min_lr_ratio

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(warmup, 1)

            progress = min((step - warmup) / max(total - warmup, 1), 1.0)
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    # ------------------------------------------------------------------
    def on_save_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Keep only trainable weights: ~100 MB of LoRA instead of the whole base model."""
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        state = checkpoint["state_dict"]
        assert isinstance(state, dict)
        checkpoint["state_dict"] = {k: v for k, v in state.items() if k in trainable}

    def export_merged(self, out_dir: str, tokenizer_name: str | None = None) -> None:
        """Merge LoRA into the base weights and save a Hugging Face model folder."""
        from transformers import AutoTokenizer

        merged = self.peft.merge_and_unload()
        if not isinstance(merged, PreTrainedModel):
            raise TypeError(f"merged model is {type(merged).__name__}, not a PreTrainedModel")

        merged.config.use_cache = True
        merged.save_pretrained(out_dir, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or self.model_name)
        tokenizer.save_pretrained(out_dir)
