# Prototype interpretability measurements

This directory is the extraction boundary: one distribution contains
`protometrics` (measurement algorithms, structural interfaces and reference
dataset adapters) and `protocatalog` (registry, bundle storage, analysis and
orchestration). Neither imports ScaleProtoSeg. The model repository owns model
loading, preprocessing, prototype selection and its runner. Existing
`segmentation.catalog` imports remain compatibility aliases.

## Install

From the ScaleProtoSeg repository root, in the intended environment:

```bash
python -m pip install -e './interpretability_metrics[metrics,catalog,datasets]'
```

Use the `ui` extra for Streamlit. The catalog browser can use a separate
environment without PyTorch: install `./interpretability_metrics[ui]`.
The consumer environment must also have this model repository's dependencies.
After installing the measurement and catalog extras, run the portable tests
with `python -m pytest interpretability_metrics/tests`. Consumer-specific
checkpoint and legacy-parity tests remain in the model repository.

## Model and dataset contracts

`protometrics.engine.measure` accepts an already-loaded model and a dataset.
`PrototypeModel` is a structural protocol: no inheritance from `nn.Module` is
required. Its `prototype_class_identity` is a `[prototype, class]` tensor.
`prototype_activations(x)` returns finite nonnegative `[batch, prototype, H, W]`
maps aligned to the input tensor. The consumer controls activation conversion,
epsilon, interpolation, selected prototype IDs, device placement and evaluation
mode. There is no grouping API. Model-specific grouping can instead produce the
`prototype_ids` passed to `measure`.

`measure` accepts a configured, run-specific object implementing the
`protometrics.interfaces.Metric` hooks, so additional metrics do not require
changes to the engine. Built-in identifiers are defined by
`protometrics.metrics.MetricName` and can be resolved to objects with
`protometrics.metrics.create_metric`. Create a fresh object for each run.

An optional `prototype_activation_batches(x, prototype_ids)` method can yield
`(ids, maps)` batches in the requested ID order. This avoids materializing all
full-resolution maps; the ordinary full-map method remains sufficient. The
ScaleProtoSeg consumer uses batches of eight with the existing logarithmic
similarity computed with PyTorch and nearest-neighbor interpolation. Protocol
version 2 uses PyTorch for all metrics; version 1 used NumPy for part metrics.
Floating-point differences can change part hits near an activation quantile.

`PartDataset` provides one-based class labels, `max_parts`, `sample_ids`, and
iterable `Sample` objects. Each sample has an ID, a preprocessed `[C,H,W]`
tensor, aligned semantic IDs (`0` means ignored), and a part-ID array or
`None`. Consumer preprocessing must preserve annotation alignment. Part IDs are
class-local. For merged part labels, adapters may provide canonical-keyed
`part_centroids` and optional legacy `background_part_centroids`; this preserves
independently computed source-part centroids even when left/right masks touch.

`protometrics.datasets.reference.PascalPartDataset` and `CityscapesPartDataset`
read the existing preprocessed directory layout and take the model's
preprocessing function. The default revised protocol filters unofficial Cityscapes
parts, requires Pascal semantic agreement and excludes background centroids.
Pascal left/right merging is an adapter option. Temporary
`ExperimentalOptions` can reproduce original filtering and centroid settings;
do not treat different options as comparable measurements.

## Run a ScaleProtoSeg measurement

Set `MEASUREMENT_CATALOG_ROOT` to an existing writable directory and register a
checkpoint as described in `segmentation/catalog/README.md`. Optionally register
a dataset installation:

```bash
python -m protocatalog.cli register-dataset --name pascal --version v1 \
  --adapter pascal --path /absolute/path/to/data --manifest /absolute/path/to/data/all_images.json
python -m segmentation.measure consistency --model REGISTERED_MODEL \
  --data-type pascal --dataset pascal/v1 --quantile 0.8
```

The reference path contains `all_images.json`, `img_with_margin_0/<split>/`,
`annotations/<split>/`, `annotations_PIDS/<split>/` and, for revised runs,
`annotations_SIDS/<split>/`. Without `--dataset`, the consumer uses the
existing `DATA_PATH_PASCAL`/`DATA_PATH_CITY` settings. Optional manifest hashing
checks that file only; it is **not** a hash of the complete dataset. Use a
manifest that identifies the dataset contents if full reproducibility is needed.
Existing measurements are not rewritten.

The CLI also supports `stability`, `imprecise_activations`, `--device`,
`--grouping-model`, and `--merge-left-right-parts`. The generic engine has
no model- or dataset-loading dependency and can be called directly by another
consumer. Its result includes the score, numerator, denominator, observations,
selected prototypes and candidate IDs.

## Catalog-launched runs

The catalog runs a consumer command as a subprocess; it does not import the
model implementation. Configure the runner of an existing registration with a
JSON file containing an argument vector and working directory, for example:

```json
{"argv": ["/absolute/path/to/.venv/bin/python", "-m", "segmentation.measure_runner"],
 "cwd": "/absolute/path/to/ScaleProtoSeg"}
```

```bash
python -m protocatalog.cli set-runner REGISTERED_MODEL runner.json
python -m protocatalog.cli launch --model REGISTERED_MODEL --dataset pascal/v1 \
  --metric consistency --parameters '{"quantile": 0.8}'
```

The catalog writes a JSON job specification to the runner's standard input;
the runner prints `{"bundle": "/absolute/path/to/measurement"}` as its last
stdout line. The catalog verifies the resulting completed bundle and its
registered model, dataset, metric and explicitly supplied parameters. A consumer
must record supplied parameters in `result.json` under `parameters`.
Runner commands execute with the
catalog user's privileges; register only trusted commands and do not put
secrets in their arguments or metadata. On Slurm, submit the same catalog
command with the generic wrapper:

```bash
export CATALOG_PYTHON=/absolute/path/to/catalog-python
sbatch interpretability_metrics/src/protocatalog/launch.slurm \
  --model REGISTERED_MODEL --dataset pascal/v1 --metric consistency
```

The catalog's Coverage tab also has a **Run a registered portable consumer**
section. It submits a Slurm job using the registered runner, pins its command
fingerprint and creates a receipt to block accidental duplicate submissions.
Review uncertain or failed receipts before manually retrying.

New portable runs record the package and protocol versions, source fingerprints,
activation convention, epsilon, dataset registration when supplied, model
checkpoint hash and execution metadata. Compare protocols and dataset provenance
before comparing scores. The existing Hydra/Slurm entry points and Coverage
matrix retain the historical implementation and flags for article experiments;
use the portable section or entry point above for the revised defaults. Both write
the same bundle format. Legacy results lack the new implementation metadata and
remain readable.
