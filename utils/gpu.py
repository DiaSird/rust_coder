"""Keep training within a VRAM budget so other applications keep some GPU memory.

RUST_CODER_MAX_VRAM_GB (compose.yaml: 5) caps the whole process. PyTorch's
caching allocator is limited to that budget minus the CUDA context and kernel
memory, which the allocator does not see (`context_gb`, ~0.5 GB). An
allocation beyond the cap raises torch.OutOfMemoryError instead of taking
memory from other applications.
"""

from __future__ import annotations

import os

ENV_VAR = "RUST_CODER_MAX_VRAM_GB"
DEFAULT_CONTEXT_GB = 0.5


def limit_vram(max_gb: float | None = None, context_gb: float = DEFAULT_CONTEXT_GB) -> float | None:
    """Cap PyTorch's GPU memory. Returns the allocator limit in GB (None: no GPU / no cap)."""
    import torch

    if max_gb is None:
        value = os.environ.get(ENV_VAR, "").strip()
        if not value:
            return None

        max_gb = float(value)

    if not torch.cuda.is_available():
        return None

    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    allocator_gb = max(max_gb - context_gb, 0.5)
    fraction = min(allocator_gb / total_gb, 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(
        f"[gpu] VRAM cap {max_gb:.1f} GB of {total_gb:.1f} GB "
        f"(PyTorch allocator {allocator_gb:.1f} GB + ~{context_gb:.1f} GB CUDA context)",
        flush=True,
    )

    return allocator_gb
