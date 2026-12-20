"""Type of the Hugging Face models used in eval/.

The type stubs of transformers make ``generate`` uncallable, so the part that is really used
is described here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    import torch
    from torch import Tensor


class GeneratingModel(Protocol):
    @property
    def device(self) -> torch.device: ...

    def generate(self, input_ids: Tensor, **options: object) -> Tensor: ...


def as_generating(model: object) -> GeneratingModel:
    """Check that the model can generate text, and give it a usable type."""
    if not callable(getattr(model, "generate", None)):
        raise TypeError(f"{type(model).__name__} cannot generate text")

    return cast(GeneratingModel, model)
