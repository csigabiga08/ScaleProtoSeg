"""Structural inputs to the measurement engine."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Optional, Protocol, Sequence

import numpy as np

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


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: "Tensor"
    semantic: np.ndarray
    parts: Optional[np.ndarray]
    part_centroids: Optional[Mapping[tuple, np.ndarray]] = None
    background_part_centroids: Optional[Mapping[tuple, np.ndarray]] = None


class PartDataset(Protocol):
    """Samples have aligned [C,H,W] tensors and [H,W] evaluation annotations."""

    @property
    def class_labels(self) -> Mapping[int, str]:
        """Map one-based evaluation class IDs to labels; zero denotes ignored."""
        ...

    @property
    def max_parts(self) -> int: ...

    @property
    def sample_ids(self) -> Sequence[str]: ...

    def __iter__(self):
        """Yield Sample instances in sample_ids order."""
        ...


class Metric(Protocol):
    """Run-specific metric behavior used by the generic measurement engine.

    Metric instances hold observation state and should be created for each run.
    The engine validates and selects prototypes, iterates samples, computes
    activation batches for each input variant and returns the aggregate result.
    """

    def prepare(self, assignments, selected, dataset, device):
        """Initialize state; assignments is a boolean [prototype, class] array."""
        ...

    def accepts(self, sample):
        """Return whether a sample has the annotations this metric needs."""
        ...

    def input_variants(self, image):
        """Return nonempty, shape-preserving [C,H,W] tensors on the image device."""
        ...

    def observe(self, sample, semantic, ids, maps, assignments, excluded_class_ids):
        """Accumulate a batch; maps contains one {prototype ID: [H,W]} dict per variant."""
        ...

    def summarize(self):
        """Return (observation list, score numerator, score denominator)."""
        ...
