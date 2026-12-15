"""Structural inputs to the measurement engine."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor


class PrototypeModel(Protocol):
    """Provide one activation plane per prototype, aligned to the input tensor.

    Columns of the assignment tensor correspond to evaluation IDs 1 through C.
    Maps are floating-point, finite and nonnegative. Models choose how to
    compute and align them; the engine does not rescale or normalize them.
    """

    @property
    def prototype_class_identity(self) -> "Tensor":
        """Return the [prototype, class] assignment matrix."""
        ...

    def prototype_activations(self, x: "Tensor") -> "Tensor":
        """Map [batch, channels, height, width] to [batch, prototype, height, width]."""
        ...
