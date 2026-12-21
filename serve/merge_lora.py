"""Merge the LoRA of a training checkpoint into the published weights, one tensor at a time.

The result is a Hugging Face folder (config, tokenizer, safetensors) that llama.cpp can convert
to GGUF (serve/llamacpp.md). Only one tensor is in memory at a time and the output is written
in shards of about 1 GB, so the merge needs little RAM and no GPU.

    python serve/merge_lora.py --ckpt ckpt/.../000165-0.343.ckpt --out /cache/merged/round1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

SHARD_BYTES = 1 << 30
_LORA = re.compile(r"^model\.base_model\.model\.model\.(.+)\.lora_([AB])\.default\.weight$")


def snapshot(model_name: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_name, local_files_only=True))


def lora_pairs(state: dict[str, object]) -> dict[str, tuple[object, object]]:
    """Base weight name -> (A, B). Training keys use the text-only model's names."""
    parts: dict[str, dict[str, object]] = {}
    for key, value in state.items():
        match = _LORA.match(key)
        if match is not None:
            target = f"model.language_model.{match.group(1)}.weight"
            parts.setdefault(target, {})[match.group(2)] = value

    return {name: (ab["A"], ab["B"]) for name, ab in parts.items()}


def merge(ckpt: Path, out: Path) -> int:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    hparams = checkpoint["hyper_parameters"]
    scale = hparams["lora_alpha"] / hparams["lora_r"]
    pairs = lora_pairs(checkpoint["state_dict"])
    base = snapshot(hparams["model_name"])

    out.mkdir(parents=True, exist_ok=True)
    for path in base.iterdir():
        if not path.name.startswith("model.safetensors"):
            shutil.copyfile(path, out / path.name)  # config, tokenizer, template

    index = json.loads((base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    size = merged = 0

    def flush() -> None:
        nonlocal shard, size
        name = f"model-{len(set(weight_map.values())) + 1:05d}.safetensors"
        save_file(shard, str(out / name), metadata={"format": "pt"})
        weight_map.update({key: name for key in shard})
        shard, size = {}, 0

    for file in sorted(set(index["weight_map"].values())):
        with safe_open(str(base / file), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in pairs:
                    a, b = pairs.pop(key)
                    delta = (b.float() @ a.float()) * scale  # type: ignore[union-attr]
                    tensor = (tensor.float() + delta).to(tensor.dtype)
                    merged += 1

                shard[key] = tensor.contiguous()
                size += tensor.numel() * tensor.element_size()
                if size >= SHARD_BYTES:
                    flush()

    if shard:
        flush()
    if pairs:
        raise RuntimeError(
            f"{len(pairs)} LoRA weights have no base weight, e.g. {next(iter(pairs))}"
        )

    total = sum((out / name).stat().st_size for name in set(weight_map.values()))
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return merged


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge a LoRA checkpoint into the base weights.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    print(f"merged {merge(args.ckpt, args.out)} weights -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
