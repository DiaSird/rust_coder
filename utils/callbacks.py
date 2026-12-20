"""Training callbacks that make long runs safe to interrupt, resume and monitor."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

INTERRUPTED_NAME = "interrupted.ckpt"


class GracefulStop(pl.Callback):
    """Save a checkpoint and stop cleanly instead of losing progress.

    Triggers:
      - Ctrl+C (KeyboardInterrupt) in the terminal.
      - A "stop file" appearing: set RUST_CODER_STOP_FILE to a path and create
        that file to request a stop (useful for a container running detached).

    Resume with:
        python train.py fit -c <config.yaml> --ckpt_path <.../interrupted.ckpt>
    """

    ENV_VAR = "RUST_CODER_STOP_FILE"

    def __init__(self, check_every_n_steps: int = 5) -> None:
        self.check_every_n_steps = check_every_n_steps
        stop_file = os.environ.get(self.ENV_VAR)
        self.stop_file = Path(stop_file) if stop_file else None

    @staticmethod
    def checkpoint_path(trainer: pl.Trainer) -> Path:
        callback = trainer.checkpoint_callback
        if isinstance(callback, ModelCheckpoint) and callback.dirpath:
            return Path(callback.dirpath) / INTERRUPTED_NAME

        return Path(trainer.default_root_dir) / "checkpoints" / INTERRUPTED_NAME

    def save(self, trainer: pl.Trainer) -> None:
        path = self.checkpoint_path(trainer)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(path))
        print(f"[GracefulStop] saved {path} at step {trainer.global_step}", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self.stop_file is None or trainer.global_step % self.check_every_n_steps:
            return

        if self.stop_file.exists():
            self.stop_file.unlink(missing_ok=True)
            self.save(trainer)
            trainer.should_stop = True

    def on_exception(self, trainer, pl_module, exception: BaseException) -> None:
        if isinstance(exception, KeyboardInterrupt) and trainer.global_step > 0:
            self.save(trainer)


class ValidationOptional(pl.Callback):
    """Keep checkpointing working when the run has no validation set.

    A ModelCheckpoint that monitors "val/..." never finds its metric without
    validation; it is switched to "keep the newest checkpoint" instead.
    """

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if stage != "fit" or getattr(datamodule, "val_dataset", True) is not None:
            return

        for callback in trainer.checkpoint_callbacks:
            if not isinstance(callback, ModelCheckpoint):
                continue

            monitor = callback.monitor
            if monitor and monitor.startswith("val"):
                print(
                    f"[ValidationOptional] no validation set: ModelCheckpoint(monitor={monitor!r})"
                    " now keeps the newest checkpoint instead",
                    flush=True,
                )
                callback.monitor = None
                callback.save_top_k = 1
                callback._save_on_train_epoch_end = True


class GpuMemoryGuard(pl.Callback):
    """Log peak GPU memory and warn once when it nears the GPU size.

    On Windows the NVIDIA driver spills allocations beyond the GPU memory to
    system RAM instead of raising out-of-memory, and steps become many times
    slower. Lower data.seq_len or model.lora_r when this warning appears.
    """

    def __init__(self, warn_fraction: float = 0.92, log_every_n_steps: int = 10) -> None:
        self.warn_fraction = warn_fraction
        self.log_every_n_steps = log_every_n_steps
        self.warned = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        import torch

        if not torch.cuda.is_available() or pl_module.device.type != "cuda":
            return
        if batch_idx % self.log_every_n_steps and batch_idx > 20:
            return

        device = pl_module.device
        total = torch.cuda.get_device_properties(device).total_memory
        peak = torch.cuda.max_memory_reserved(device)
        pl_module.log("gpu/peak_reserved_gb", peak / 2**30, on_step=True, on_epoch=False)

        if not self.warned and peak > self.warn_fraction * total:
            self.warned = True
            print(
                f"[gpu] peak reserved memory {peak / 2**30:.2f} GB of {total / 2**30:.2f} GB. "
                "If steps are slow, memory is spilling to system RAM: lower data.seq_len "
                "or model.lora_r.",
                flush=True,
            )


class ProgressLog(pl.Callback):
    """Append training progress to <default_root_dir>/progress.jsonl.

    eval/dashboard.py reads ckpt/**/progress.jsonl and shows step, loss,
    learning rate, VRAM and the remaining time.
    """

    def __init__(self, mode: str = "cpt", every_n_steps: int = 1) -> None:
        self.mode = mode
        self.every_n_steps = every_n_steps
        self.path: Path | None = None
        self.t0 = time.time()
        self.last_step = -1

    def _write(self, trainer: pl.Trainer, row: dict) -> None:
        if not trainer.is_global_zero or self.path is None:
            return

        now = time.time()
        row.update(
            time=now,
            elapsed=now - self.t0,
            mode=self.mode,
            step=trainer.global_step,
            max_steps=self._max_steps(trainer),
            epoch=trainer.current_epoch,
        )
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def _max_steps(trainer: pl.Trainer) -> int:
        if trainer.max_steps and trainer.max_steps > 0:
            return int(trainer.max_steps)

        try:
            return int(trainer.estimated_stepping_batches)
        except Exception:
            return 0

    def on_train_start(self, trainer, pl_module) -> None:
        root = Path(trainer.default_root_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "progress.jsonl"
        self.t0 = time.time()
        self._write(trainer, {"event": "begin"})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = trainer.global_step
        # global_step counts optimizer steps; with gradient accumulation it stays
        # the same for several batches, so write once per new step.
        if step == self.last_step or step % self.every_n_steps:
            return

        self.last_step = step
        metrics = trainer.callback_metrics
        row: dict[str, str | float] = {"event": "log"}

        for key, name in (
            ("train/loss", "loss"),
            ("train/lr", "learning_rate"),
            ("train/tokens", "tokens"),
        ):
            if key in metrics:
                row[name] = float(metrics[key])

        try:
            import torch

            if torch.cuda.is_available():
                row["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
        except Exception:
            pass

        self._write(trainer, row)

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return

        metrics = trainer.callback_metrics
        row: dict[str, str | float] = {"event": "val"}
        if "val/loss" in metrics:
            row["val_loss"] = float(metrics["val/loss"])

        self._write(trainer, row)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        self._write(trainer, {"event": "save"})

    def on_exception(self, trainer, pl_module, exception: BaseException) -> None:
        self.failed = type(exception).__name__

    def teardown(self, trainer, pl_module, stage: str) -> None:
        # Runs after the last checkpoint save. "end" = finished normally;
        # "stopped" = interrupted (Ctrl+C) or crashed.
        if stage != "fit" or self.path is None:
            return

        failed = getattr(self, "failed", None)
        self._write(trainer, {"event": "stopped", "reason": failed} if failed else {"event": "end"})
