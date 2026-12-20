"""Download Hugging Face datasets into the workspace data/ folder.

Datasets live in the workspace (git-ignored data/), not inside the container:
compose.yaml mounts ./data at /workspace/data, so the files survive image
rebuilds and are shared by every container.

Usage:
    python -m utils.download Fortytwo-Network/Strandset-Rust-v1
    python -m utils.download ammarnasr/the-stack-rust-clean --include "*.parquet"
    python -m utils.download saurabh5/rlvr-code-data-Rust --out data/rlvr-rust

Then point a config at the folder, e.g. `--data.train_files data/Strandset-Rust-v1`
(the DataModule reads every .parquet / .jsonl / .json file in it).
A token (gated / private datasets) is read from HF_TOKEN (.env, git-ignored).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def download(
    repo_id: str,
    out: str | None = None,
    include: list[str] | None = None,
    revision: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    target = Path(out) if out else ROOT / "data" / repo_id.split("/")[-1]
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=target,
        allow_patterns=include or None,
        revision=revision,
        token=os.environ.get("HF_TOKEN") or None,
    )
    files = [p for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts]
    size = sum(p.stat().st_size for p in files)
    print(
        f"[download] {repo_id} -> {target}  ({len(files)} files, {size / 2**30:.2f} GiB)",
        flush=True,
    )

    return target


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m utils.download")
    ap.add_argument("repo_id", help="Hugging Face dataset id")
    ap.add_argument("--out", default=None, help="default: data/<dataset name>")
    ap.add_argument(
        "--include", action="append", default=None, help="glob, repeatable (e.g. '*.parquet')"
    )
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    download(a.repo_id, a.out, a.include, a.revision)


if __name__ == "__main__":
    main()
