"""Load the published Qwen3.5 weights, unchanged or quantised to 4 bits.

Every text weight must find its place: loading stops with an error if one is missing or
left over. Only the vision part (and MTP, unless asked for) is skipped on purpose.

Adding your own module
    1. Create it in the model code and give it a ``reset_parameters`` method.
    2. Let its output start at zero (e.g. zero the last layer), so that the pretrained
       behaviour is unchanged until training moves it.
    3. Pass a part of its parameter names in ``new_modules``, e.g. ``(".my_adapter.",)``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor, nn

from models.qwen35.config import Qwen35Config
from models.qwen35.model import Qwen35ForCausalLM

# exp(A_log) loses accuracy in bf16; the published file stores it in fp32 as well.
KEEP_FLOAT32 = ("A_log",)


def load_pretrained(
    name_or_path: str,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    load_in_4bit: bool = False,
    with_mtp: bool = False,
    new_modules: tuple[str, ...] = (),
) -> Qwen35ForCausalLM:
    """Build the model from a folder or a Hugging Face name, e.g. "Qwen/Qwen3.5-4B"."""
    folder = _find_folder(name_or_path)
    raw_config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    # "meta" tensors have a shape but no memory; the real values are filled in below.
    with torch.device("meta"):
        model = Qwen35ForCausalLM(Qwen35Config.from_dict(raw_config), with_mtp)

    if load_in_4bit:
        _use_4bit_layers(model, dtype, new_modules)
        model.is_loaded_in_4bit = True

    expected = set()
    for name, _ in model.named_parameters():
        if not _is_new(name, new_modules):
            expected.add(name)

    unknown = []
    for name, value in _read_weights(folder, with_mtp):
        if name in expected:
            _set_parameter(model, name, value, device, dtype)
            expected.remove(name)
        else:
            unknown.append(name)

    if expected or unknown:
        raise RuntimeError(
            f"{name_or_path}: {len(expected)} weights missing {sorted(expected)[:3]}, "
            f"{len(unknown)} not used {unknown[:3]}"
        )

    _initialize_new_modules(model, new_modules, device)
    model.tie_weights()
    return model


def _find_folder(name_or_path: str) -> Path:
    folder = Path(name_or_path)
    if folder.is_dir():
        return folder

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors"]))


def _read_weights(folder: Path, with_mtp: bool) -> Iterator[tuple[str, Tensor]]:
    """Yield (our parameter name, value) one at a time to keep memory use low."""
    from safetensors import safe_open

    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as weights:
            for key in weights.keys():
                if key.startswith("model.visual."):
                    continue
                if key.startswith("mtp.") and not with_mtp:
                    continue

                name = key.replace("model.language_model.", "model.", 1)
                yield name, weights.get_tensor(key)


def _set_parameter(
    model: nn.Module, name: str, value: Tensor, device: str, dtype: torch.dtype
) -> None:
    module_name, _, parameter_name = name.rpartition(".")
    module = model.get_submodule(module_name)
    placeholder = module.get_parameter(parameter_name)

    if placeholder.shape != value.shape:
        raise RuntimeError(
            f"{name}: shape {tuple(value.shape)} in the file, {tuple(placeholder.shape)} expected"
        )

    value = value.to(torch.float32 if parameter_name in KEEP_FLOAT32 else dtype)
    if _is_4bit(module):
        new_parameter = _quantize(value, device)
    else:
        new_parameter = nn.Parameter(value.to(device))

    setattr(module, parameter_name, new_parameter)


# ------------------------------------------------------------------------------ 4-bit


def _use_4bit_layers(model: Qwen35ForCausalLM, dtype: torch.dtype, new: tuple[str, ...]) -> None:
    """Replace every pretrained nn.Linear, except the output layer, with a 4-bit one."""
    from bitsandbytes.nn.modules import Linear4bit

    linear_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module is not model.lm_head:
            if not _is_new(name + ".", new):
                linear_layers.append((name, module))

    for name, linear in linear_layers:
        parent_name, _, child_name = name.rpartition(".")
        replacement = Linear4bit(
            linear.in_features,
            linear.out_features,
            bias=False,
            compute_dtype=dtype,
            quant_type="nf4",
            device="meta",
        )
        setattr(model.get_submodule(parent_name), child_name, replacement)


def _is_4bit(module: nn.Module) -> bool:
    return type(module).__name__ == "Linear4bit"


class _MakeParams4bit(Protocol):
    """How `Params4bit` is called here (type checkers only see nn.Parameter's arguments)."""

    def __call__(self, data: Tensor, *, requires_grad: bool, quant_type: str) -> Tensor: ...


def _quantize(value: Tensor, device: str) -> nn.Parameter:
    from bitsandbytes.nn.modules import Params4bit

    make_parameter = cast(_MakeParams4bit, Params4bit)
    parameter = make_parameter(value, requires_grad=False, quant_type="nf4")

    # bitsandbytes does the actual quantisation when the tensor is moved to the GPU.
    quantized = parameter.to(device)
    assert isinstance(quantized, nn.Parameter)
    return quantized


# ------------------------------------------------------------------------ new modules


def _is_new(parameter_name: str, new_modules: tuple[str, ...]) -> bool:
    return any(part in parameter_name for part in new_modules)


def _initialize_new_modules(model: nn.Module, new_modules: tuple[str, ...], device: str) -> None:
    """Give memory and starting values to the modules that the published file lacks."""
    if not new_modules:
        return

    added = []
    for name, module in model.named_modules():
        if _is_new(name + ".", new_modules):
            added.append((name, module))

    # Children first, so that a parent can override the values of its children.
    for name, module in reversed(added):
        reset = getattr(module, "reset_parameters", None)
        has_own_parameters = any(True for _ in module.parameters(recurse=False))

        if has_own_parameters:
            if reset is None:
                raise RuntimeError(f"{name} needs a reset_parameters method")

            module.to_empty(device=device, recurse=False)

        if reset is not None:
            reset()
