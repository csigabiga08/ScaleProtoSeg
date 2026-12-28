# Prototype interpretability measurements

`prototype-interpretability-metrics` provides two Python packages:

- **`protometrics`** evaluates prototype-based segmentation models and provides
  reference dataset adapters and analysis functions.
- **`protocatalog`** registers models and datasets, stores measurement bundles,
  launches consumer-provided runners, and offers a Streamlit catalog browser.

## Installation

Python 3.9 or later is required. From the directory containing `pyproject.toml`:

```bash
python -m pip install -e '.[metrics,catalog,datasets]'
```

Choose the extras for your workflow:

| Extra | Purpose |
| --- | --- |
| `metrics` | Metric engine, PyTorch, OpenCV, and analysis dependencies |
| `datasets` | Reference image and annotation adapters |
| `catalog` | Catalog CLI, registries, and bundle operations |
| `ui` | Streamlit catalog browser |

For example, install `.[ui]` in a catalog browser environment, or combine
`metrics`, `datasets`, and `catalog` in an evaluation environment.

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

### Built-in metrics

The classes in `protometrics.metrics` can be instantiated directly. `MetricName`
provides their string identifiers for `create_metric`, for example
`create_metric(MetricName.CONSISTENCY, quantile=0.8)`.

#### Consistency (`ConsistencyMetric`)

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

![Consistency example: part hits form observation rows, which are averaged per part and compared with a threshold.](docs/consistency.svg)

#### Stability (`StabilityMetric`)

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

![Stability example: clean and noisy part-presence vectors are compared for each observation.](docs/stability.svg)

#### Imprecise activations (`ImpreciseActivationsMetric`)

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

![Imprecise activation example: inside and outside sums and counts produce an image score, then prototype means are averaged.](docs/imprecise-activations.svg)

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

## Catalog and runner

### Configure the catalog

Set `MEASUREMENT_CATALOG_ROOT` to an existing writable directory. The catalog
creates its `measurements/` directory within that root.

```bash
export MEASUREMENT_CATALOG_ROOT=/absolute/path/to/catalog
python -m protocatalog.cli architectures
python -m protocatalog.cli list-models
python -m protocatalog.cli list-datasets
```

Register a checkpoint using an architecture configuration JSON file and,
optionally, a runner configuration JSON file. The `architectures` command
prints available schemas. The example uses the `ProtoSeg` schema:

```json
{"stage": "push"}
```

Save that object as `model-config.json`. A runner configuration contains an
argument vector and working directory, for example:

```json
{"argv": ["/absolute/path/to/python", "/absolute/path/to/runner.py"],
 "cwd": "/absolute/path/to/working-directory"}
```

Save it as `runner.json`, then register a model and dataset:

```bash
python -m protocatalog.cli register-model --name example \
  --architecture ProtoSeg --config model-config.json --dataset pascal \
  --checkpoint /absolute/path/to/checkpoint --runner runner.json
python -m protocatalog.cli register-dataset --name pascal --version v1 \
  --adapter pascal --path /absolute/path/to/data \
  --manifest /absolute/path/to/data/all_images.json
```

The dataset manifest is optional. Its recorded hash identifies the manifest
file; choose a manifest that identifies the dataset contents when needed.
Attach or update a registered model's runner with
`python -m protocatalog.cli set-runner example runner.json`.

### Run a registered consumer

The catalog invokes the registered runner as a subprocess. It passes a JSON
object on standard input:

```json
{"model": "MODEL_ID", "dataset": "DATASET_ID",
 "metric": "consistency", "parameters": {"quantile": 0.8}}
```

The runner loads the registered inputs, performs the measurement, writes a
completed catalog bundle, and prints `{"bundle": "/absolute/path/to/bundle"}`
as its final standard-output line. The catalog checks the bundle's status,
model, dataset, metric, and supplied parameters.

For a Python runner, `protocatalog.models.find_model` and
`protocatalog.datasets.find_dataset` resolve registrations; `verify=True`
checks their registered files. `protocatalog.output.MetricOutput` writes the
bundle:

1. Construct it with the registered model reference and checkpoint, dataset
   name, metric, parameters, and a protocol declaring `observation_columns`.
2. Record the dataset registration with `update_dataset_metadata`, including
   its `registration_id`. Record candidates and selected prototypes with
   `set_candidates` and `set_selected_prototype_ids`.
3. Add each result row with `add_observation`, then call `finish` with the score,
   numerator, and denominator. Call `fail` with the exception if the run fails.

The resulting `path` is the bundle path returned by the runner. Observation
rows have `sample_id`, `class_id`, `prototype_id`, and `repetition` keys, plus
the columns declared in the protocol.

```bash
python -m protocatalog.cli launch --model example --dataset pascal/v1 \
  --metric consistency --parameters '{"quantile": 0.8}'
```

The runner executes with the catalog user's privileges. Register trusted
commands and keep secrets out of runner arguments and metadata.

For Slurm, set `CATALOG_PYTHON` to the catalog environment's Python and submit
the installed `protocatalog/launch.slurm` script with the same `launch`
arguments:

```bash
export CATALOG_PYTHON=/absolute/path/to/catalog-python
sbatch /path/to/installed/protocatalog/launch.slurm \
  --model example --dataset pascal/v1 \
  --metric consistency --parameters '{"quantile": 0.8}'
```

### Browse and validate results

Each measurement has a UUID directory containing `result.json` and
`observations.csv`; optional derived summaries live under `derived/`.
Metadata records the metric, protocol, parameters, model and dataset identity,
score, execution, and artifact hashes. Consumers may add implementation
provenance to the protocol. Compare protocols and dataset provenance when
interpreting measurements.

```bash
python -m protocatalog.cli list
python -m protocatalog.cli validate MEASUREMENT_ID
```

Launch the Streamlit browser from the installed package:

```bash
python -m streamlit run "$(python -c 'import importlib.util; print(importlib.util.find_spec("protocatalog.app").origin)')"
```

The browser supports model and dataset registration, runner configuration,
measurement browsing and comparison, and Slurm submission of registered
consumer jobs. Portable submissions use receipts and runner fingerprints to
help manage duplicate jobs and runner changes.
