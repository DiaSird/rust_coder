"""Training entry point (LightningCLI).

Usage:
    python train.py fit -c configs/coder_qwen35_4b.yaml
    python train.py fit -c configs/coder_qwen35_4b.yaml --trainer.max_steps 20   # smoke test

Resume an interrupted run (LoRA weights, optimizer and step are restored):
    python train.py fit -c <same config.yaml> --ckpt_path <run>/checkpoints/last.ckpt
Ctrl+C saves <checkpoints>/interrupted.ckpt before exiting (see utils/callbacks.py).

Only download and tokenize the data (cached), without training:
    python train.py cache -c configs/coder_qwen35_4b.yaml

Merge the LoRA weights of a checkpoint into the base model (Hugging Face folder),
for evaluation (eval/eval_multiple.py --model <out>) or as the next stage's base:
    python train.py export --ckpt <.ckpt> --out outputs/export/coder
(The LoRA settings and base model are read from the checkpoint; --model_name
replaces the base model path, e.g. when it was trained on another machine.)
"""

from __future__ import annotations

import argparse
import io
import sys

import torch
from pytorch_lightning.cli import LightningCLI, SaveConfigCallback

from dataloaders import RustCodeDataModule
from models import RustCoderModule
from utils.callbacks import GpuMemoryGuard, GracefulStop, ValidationOptional
from utils.gpu import limit_vram


class RustCoderCLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        # The data module tokenizes with the model's tokenizer.
        parser.link_arguments("model.model_name", "data.tokenizer_name")


def _cli(args: list[str] | None = None, run: bool = True) -> RustCoderCLI:
    return RustCoderCLI(
        RustCoderModule,
        RustCodeDataModule,
        args=args,
        run=run,
        save_config_kwargs={"overwrite": True},
        # Added on top of the callbacks listed in the YAML.
        trainer_defaults={"callbacks": [GracefulStop(), ValidationOptional(), GpuMemoryGuard()]},
        save_config_callback=SaveConfigCallback if run else None,
    )


def main() -> None:
    # Windows consoles may default to cp932; the progress bar needs UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")

    torch.set_float32_matmul_precision("high")
    # VRAM budget from RUST_CODER_MAX_VRAM_GB (compose.yaml: 5 GB of the 6 GB GPU).
    limit_vram()
    if len(sys.argv) > 1 and sys.argv[1] == "cache":
        build_cache(sys.argv[2:])
        return

    if len(sys.argv) > 1 and sys.argv[1] == "export":
        export(sys.argv[2:])
        return

    _cli()


def build_cache(args: list[str]) -> None:
    """Parse the same config as `fit` and run only the data preparation."""
    dm = _cli(args, run=False).datamodule
    dm.prepare_data()
    dm.setup("fit")
    print(
        f"[cache] ready: {len(dm.train_dataset)} training examples, "
        f"{len(dm.val_dataset) if dm.val_dataset is not None else 0} validation examples",
        flush=True,
    )


def export(argv: list[str]) -> None:
    """Load a checkpoint's LoRA weights and save the merged model."""
    ap = argparse.ArgumentParser(prog="train.py export")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--model_name", default=None, help="override the base model saved in the checkpoint"
    )
    a = ap.parse_args(argv)

    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)

    # LightningCLI adds private keys such as "_instantiator"; keep the module's own arguments.
    hparams = {k: v for k, v in ckpt["hyper_parameters"].items() if not k.startswith("_")}
    if a.model_name:
        hparams["model_name"] = a.model_name

    # Both implementations use the same weight names; transformers writes the HF folder.
    hparams["implementation"] = "transformers"
    hparams["new_modules"] = None

    module = RustCoderModule(**hparams)
    module.configure_model()

    state = ckpt["state_dict"]
    missing_lora = [k for k in module.state_dict() if "lora_" in k and k not in state]
    if missing_lora:
        sys.exit(
            f"[export] checkpoint has no LoRA weights for {len(missing_lora)} tensors "
            f"(e.g. {missing_lora[0]}): base model and checkpoint do not match"
        )

    unknown = sorted(set(state) - set(module.state_dict()))
    if unknown:
        sys.exit(
            f"[export] {len(unknown)} trained weights (e.g. {unknown[0]}) belong to modules "
            "added in models/qwen35; a Hugging Face folder cannot hold them"
        )

    module.load_state_dict(state, strict=False)
    module.export_merged(a.out)
    print(f"[export] merged model saved to {a.out}", flush=True)


# The guard is required on Windows: DataLoader workers re-import this file.
if __name__ == "__main__":
    main()
