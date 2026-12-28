# Metrics and dataset adapters

`protometrics` evaluates prototype-based segmentation models using built-in or
custom metrics. It is included in the `prototype-interpretability-metrics`
distribution alongside `protocatalog`.

## Installation

Python 3.9 or later is required. From the `interpretability_metrics` directory
containing `pyproject.toml`, install the metric engine:

```bash
python -m pip install -e '.[metrics]'
```

For the reference dataset adapters below, include the `datasets` extra:
`python -m pip install -e '.[metrics,datasets]'`.

## Run a measurement


Create a model and dataset that satisfy the contracts below, then pass them
with a configured metric to `protometrics.engine.measure`. This complete example
uses an in-memory sample:

```python
import numpy as np
import torch

from protometrics.engine import measure
from protometrics.interfaces import Sample
from protometrics.metrics import ConsistencyMetric


class Model:
    prototype_class_identity = torch.tensor([[1]])

    def prototype_activations(self, image):
        return image[:, :1]


class Dataset:
    class_labels = {1: "object"}
    max_parts = 1
    sample_ids = ["sample-1"]

    def __iter__(self):
        yield Sample(
            sample_id="sample-1",
            image=torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]),
            semantic=np.ones((2, 2), dtype=np.int64),
            parts=np.ones((2, 2), dtype=np.int64),
        )


result = measure(ConsistencyMetric(quantile=0.5, threshold=0.8), Model(), Dataset())
print(result.value, result.numerator, result.denominator)
print(result.observations)
```

`measure` returns a `MetricResult` with `value`, `numerator`, `denominator`,
`observations`, `selected_prototype_ids`, and `candidates`. The score is `None`
when its denominator is zero. Each built-in metric observation is a row
identified by `sample_id`, `class_id`, `prototype_id`, and `repetition`
(currently `0`). The metric-specific fields are described below.
Optional arguments select the evaluation device, prototype IDs, and excluded
evaluation class IDs:

```python
result = measure(
    ConsistencyMetric(quantile=0.8, threshold=0.8),
    Model(),
    Dataset(),
    device="cpu",
    prototype_ids=[0],
    excluded_class_ids=[],
)
```

Prepare the model for evaluation and place its parameters on the selected
device before calling `measure`. Create a fresh metric object for each run.

## Built-in metrics

The classes in `protometrics.metrics` can be instantiated directly. `MetricName`
provides their string identifiers for `create_metric`, for example
`create_metric(MetricName.CONSISTENCY, quantile=0.8)`.

### Consistency (`ConsistencyMetric`)

- **Identifier:** `consistency`
- **Parameters:** `quantile=0.8`, `threshold=0.8`
- **Observation:** part-presence values (`part_<id>`) for one sample, class,
  and prototype.

This metric measures how consistently prototypes activate on semantic parts.
For each image, it thresholds a prototype's activations at a within-class
quantile and records whether each part has a component centroid in the active
region. Unavailable parts are recorded as `None`.

For each observed class/prototype pair, the metric averages each part's
presence over available observations. A pair is consistent when at least one
mean is strictly above `threshold`. The score is the fraction of observed pairs
that are consistent.

![Consistency example: part hits form observation rows, which are averaged per part and compared with a threshold.](../../docs/consistency.svg)

### Stability (`StabilityMetric`)

- **Identifier:** `stability`
- **Parameters:** `quantile=0.8`, `std_dev=0.2`, `seed=0`
- **Observation:** clean (`part_<id>`) and noisy (`noisy_part_<id>`)
  part-presence values for one sample, class, and prototype.

This metric measures whether part-presence vectors remain the same after input
perturbation. It adds seeded Gaussian noise to each image, then compares the
clean and noisy vectors for each observed sample/class/prototype. Part presence
uses the within-class activation quantile and part-component centroids;
unavailable parts are recorded as zero.

The score is the fraction of observations whose clean and noisy vectors match
in every part. `std_dev` sets the noise standard deviation.

![Stability example: clean and noisy part-presence vectors are compared for each observation.](../../docs/stability.svg)

### Imprecise activations (`ImpreciseActivationsMetric`)

- **Identifier:** `imprecise_activations`
- **Parameters:** No metric-specific parameters
- **Observation:** inside/outside activation sums and pixel counts, plus the
  image-level imprecise-activation score, for one sample and prototype.

This metric measures activation outside each prototype's assigned semantic
class. For each image and prototype, it computes mean activation inside and
outside that class over valid semantic pixels. The image score is
`outside_mean / (inside_mean + outside_mean)` when the denominator is nonzero.

The metric averages defined image scores per prototype, then averages those
prototype scores. Each prototype must be assigned to exactly one semantic
class.

![Imprecise activation example: inside and outside sums and counts produce an image score, then prototype means are averaged.](../../docs/imprecise-activations.svg)

## Model, dataset, and metric contracts

### Model

A `PrototypeModel` supplies:

- `prototype_class_identity`: a `[prototype, class]` tensor whose columns
  correspond to evaluation class IDs `1..C`.
- `prototype_activations(image)`: finite, nonnegative activation maps shaped
  `[batch, prototype, H, W]`, aligned with the input tensor.

An optional `prototype_activation_batches(image, prototype_ids)` method yields
`(ids, maps)` batches in the requested prototype-ID order. Each map batch has
shape `[batch, len(ids), H, W]`. The engine evaluates these batches incrementally.

### Dataset

A `PartDataset` provides `class_labels` as consecutive one-based IDs,
`max_parts`, `sample_ids`, and an iterator of `Sample` objects. Each sample
contains:

- `sample_id` and a preprocessed image tensor shaped `[C, H, W]`.
- An aligned integer semantic array shaped `[H, W]`; ID `0` is ignored.
- An aligned integer part-ID array or `None`. Part IDs are class-local; positive
  IDs are bounded by `max_parts`.
- Optional `part_centroids` and `background_part_centroids`, keyed by
  `(evaluation_class_id, part_id)` and containing `(x, y)` coordinates.

Precomputed centroid maps allow an adapter to preserve individual component
centroids under a canonical part ID. If background centroids are requested for
precomputed parts, provide `background_part_centroids` as well.

### Custom metrics

Implement `protometrics.interfaces.Metric` to define a new measurement.
`prepare` initializes run state, `accepts` selects usable samples,
`input_variants` supplies images for activation, `observe` accumulates each
activation batch, and `summarize` returns observations, numerator, and
denominator. See the protocol's docstrings for argument shapes.

## Reference dataset adapters

`protometrics.datasets.reference` provides `PascalPartDataset` and
`CityscapesPartDataset`. Both accept a root directory, a preprocessing function
returning a spatially aligned `[C, H, W]` tensor, and an optional `split`
(default `val`). Their expected layout is:

```text
root/
  all_images.json                  # maps split names to sample IDs
  img_with_margin_0/<split>/<sample-id>.png
  annotations/<split>/<sample-id>.npy
  annotations_PIDS/<split>/<sample-id>.npy
  annotations_SIDS/<split>/<sample-id>.npy
```

The SID arrays support semantic/part filtering. `ExperimentalOptions` controls
`official_parts_only`, `require_semantic_match`, and
`include_background_centroid`; the defaults enable the applicable dataset
filter and use foreground centroids. Pass the same options to the adapter and
metric. Pascal also supports `merge_left_right=True`, which uses a canonical
part ID while retaining separately computed component centroids. Missing part
files yield `parts=None`, supporting semantic-only measurements.

