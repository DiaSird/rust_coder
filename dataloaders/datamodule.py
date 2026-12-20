"""LightningDataModule: Rust code (CPT) or instruction pairs (SFT) -> token batches."""

from __future__ import annotations

import glob
from collections.abc import Callable, Iterator
import os
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Sampler

from dataloaders.dataset import PadCollator, pack_batch, sft_example, tokenize_cpt_batch

DATA_EXTS = (".parquet", ".jsonl", ".json")


def _expand(path: str) -> list[str]:
    """A folder or glob in data/ (e.g. from `python -m utils.download`) -> its data files.

    "data/x/data/train-*.parquet" selects one split of a downloaded dataset.
    """
    if any(c in path for c in "*?["):
        matches = sorted(glob.glob(path, recursive=True))
        if not matches:
            raise FileNotFoundError(f"no files match {path}")

        return matches

    if not os.path.isdir(path):
        return [path]

    found = sorted(
        str(p) for p in Path(path).rglob("*") if p.suffix in DATA_EXTS and ".cache" not in p.parts
    )
    parquet = [f for f in found if f.endswith(".parquet")]
    if not found:
        raise FileNotFoundError(f"no .parquet / .jsonl / .json files in {path}")

    return parquet or found  # do not mix formats: parquet wins when present


class ResumableSampler(Sampler[int]):
    """Seeded shuffle that skips the micro-batches a resumed run already used.

    Lightning restarts a plain DataLoader from batch 0 on resume, so every crash
    retry would replay the head of the data. The order depends only on
    ``seed + epoch``. ``progress`` returns (epoch, micro-batches to skip); it is
    read in ``__iter__`` because Lightning may build the loader before it restores
    the checkpoint's loop state (e.g. to count steps when max_epochs is set).
    ``__len__`` stays the full size so Lightning's batch counters line up.
    """

    def __init__(
        self,
        size: int,
        seed: int,
        batch_size: int = 1,
        progress: Callable[[], tuple[int, int]] | None = None,
    ):
        self.size, self.seed, self.batch_size, self.progress = size, seed, batch_size, progress
        self._epoch = 0

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[int]:
        epoch, done = self.progress() if self.progress is not None else (self._epoch, 0)
        self._epoch = epoch + 1
        g = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(self.size, generator=g).tolist()
        skip = done * self.batch_size % max(self.size, 1)

        if skip:
            print(f"[data] resume: skipping {done} micro-batches of epoch {epoch}", flush=True)

        return iter(order[skip:])


@dataclass(frozen=True)
class DataConfig:
    """Typed view of RustCodeDataModule's hyperparameters (same names and defaults)."""

    mode: str
    train_files: str | list[str]
    val_files: str | list[str] | None
    val_fraction: float
    hf_config: str | None
    hf_split: str
    text_field: str
    prompt_field: str
    response_field: str
    seq_len: int
    fim_rate: float
    max_examples: int | None
    batch_size: int
    num_workers: int
    num_proc: int
    seed: int
    cache_dir: str
    tokenizer_name: str


class RustCodeDataModule(pl.LightningDataModule):
    """
    Args:
        mode: "cpt" (continued pre-training on code) or "sft" (instruction tuning).
        train_files: Files or folders in the workspace data/ (.parquet / .jsonl /
            .json; see `python -m utils.download`), or a Hugging Face dataset name.
        val_files: Same, for validation. None: hold out `val_fraction` of train.
        val_fraction: Share of the training data used for validation when
            val_files is None (0 disables validation).
        hf_config / hf_split: Config and split when train_files is a HF dataset.
        text_field: Code column (CPT).
        prompt_field / response_field: Instruction and answer columns (SFT).
        seq_len: Tokens per example (CPT: packed chunk length; SFT: max length).
        fim_rate: Share of CPT files rearranged into fill-in-the-middle form
            (only when the tokenizer has FIM tokens).
        max_examples: Use only the first N raw rows (smoke tests).
        cache_dir: Where tokenized datasets are cached (inside data/, mounted
            from the workspace, so the cache survives container restarts).
        tokenizer_name: Linked from model.model_name by train.py.
    """

    def __init__(
        self,
        mode: str = "cpt",
        train_files: str | list[str] = "data/rust_corpus.jsonl",
        val_files: str | list[str] | None = None,
        val_fraction: float = 0.005,
        hf_config: str | None = None,
        hf_split: str = "train",
        text_field: str = "content",
        prompt_field: str = "instruction",
        response_field: str = "response",
        seq_len: int = 4096,
        fim_rate: float = 0.5,
        max_examples: int | None = None,
        batch_size: int = 1,
        num_workers: int = 2,
        num_proc: int = 4,
        seed: int = 42,
        cache_dir: str = "data/.cache/datasets",
        tokenizer_name: str = "Qwen/Qwen3.5-0.8B-Base",
    ) -> None:
        super().__init__()
        if mode not in ("cpt", "sft"):
            raise ValueError(f"mode must be 'cpt' or 'sft', got {mode!r}")

        self.save_hyperparameters()
        # LightningCLI adds private keys such as `_instantiator`; keep only real arguments.
        names = {f.name for f in fields(DataConfig)}
        self.cfg = DataConfig(**{k: v for k, v in self.hparams.items() if k in names})
        self.tokenizer = None
        self.train_dataset = None
        self.val_dataset = None

    # ------------------------------------------------------------------
    def _tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.cfg.tokenizer_name)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            self.tokenizer = tok

        return self.tokenizer

    def _load(self, files):
        from datasets import load_dataset

        h = self.cfg
        files = [files] if isinstance(files, str) else list(files)
        files = [f for x in files for f in _expand(x)]

        if files and all(f.endswith(".parquet") for f in files):
            ds = load_dataset("parquet", data_files=files, split="train", cache_dir=h.cache_dir)
        elif all(f.endswith((".jsonl", ".json")) for f in files):
            ds = load_dataset("json", data_files=files, split="train", cache_dir=h.cache_dir)
        elif len(files) == 1:
            ds = load_dataset(files[0], h.hf_config, split=h.hf_split, cache_dir=h.cache_dir)
        else:
            raise ValueError(
                "Mix of HF dataset names / multiple names is not supported: " + repr(files)
            )

        if h.max_examples:
            ds = ds.select(range(min(h.max_examples, len(ds))))

        return ds

    def _process(self, ds):
        h = self.cfg
        tok = self._tokenizer()
        num_proc = h.num_proc if len(ds) >= 1000 else None

        if h.mode == "cpt":
            ds = ds.map(
                partial(
                    tokenize_cpt_batch,
                    tokenizer=tok,
                    text_field=h.text_field,
                    fim_rate=h.fim_rate,
                    seed=h.seed,
                ),
                batched=True,
                remove_columns=ds.column_names,
                num_proc=num_proc,
                desc="tokenize",
            )
            # Packing has no num_proc: chunks cross file boundaries within a map batch.
            return ds.map(
                partial(pack_batch, seq_len=h.seq_len),
                batched=True,
                batch_size=2000,
                remove_columns=ds.column_names,
                desc="pack",
            )

        ds = ds.map(
            partial(
                sft_example,
                tokenizer=tok,
                prompt_field=h.prompt_field,
                response_field=h.response_field,
                seq_len=h.seq_len,
            ),
            remove_columns=ds.column_names,
            num_proc=num_proc,
            desc="tokenize",
        )
        # Drop pairs longer than seq_len (sft_example returns them empty).
        return ds.filter(lambda ex: any(x != -100 for x in ex["labels"]), desc="filter")

    # ------------------------------------------------------------------
    def prepare_data(self) -> None:
        """Download and tokenize once (results are cached by `datasets`)."""
        os.makedirs(self.cfg.cache_dir, exist_ok=True)
        self._process(self._load(self.cfg.train_files))
        if self.cfg.val_files:
            self._process(self._load(self.cfg.val_files))

    def setup(self, stage: str | None = None) -> None:
        if self.train_dataset is not None:
            return

        h = self.cfg
        train = self._process(self._load(h.train_files))
        if h.val_files:
            val = self._process(self._load(h.val_files))
        elif h.val_fraction > 0 and len(train) >= 20:
            split = train.train_test_split(test_size=h.val_fraction, seed=h.seed)
            train, val = split["train"], split["test"]
        else:
            val = None

        self.train_dataset = train
        self.val_dataset = val if val is not None and len(val) > 0 else None

    def _consumed(self) -> tuple[int, int]:
        """(epoch, micro-batches already used in it); non-zero only right after a restore."""
        trainer = self.trainer
        if trainer is None:
            return 0, 0

        done = trainer.fit_loop.epoch_loop.batch_progress.current.completed
        # After an end-of-epoch checkpoint the counter still holds the finished epoch.
        mid_epoch = 0 < done < trainer.num_training_batches
        if not (trainer.fit_loop.restarting and mid_epoch):
            done = 0

        return trainer.current_epoch, done

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        h = self.cfg
        sampler = None
        if shuffle:
            sampler = ResumableSampler(len(ds), h.seed, h.batch_size, self._consumed)

        return DataLoader(
            ds,
            batch_size=h.batch_size,
            sampler=sampler,
            num_workers=h.num_workers,
            collate_fn=PadCollator(self._tokenizer().pad_token_id),
            pin_memory=True,
            persistent_workers=h.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        if self.val_dataset is None:
            return []

        return self._loader(self.val_dataset, shuffle=False)
