# Catalog and runner

`protocatalog` registers models and datasets, launches consumer-provided
measurement runners, and stores and browses results. It is included in the
`prototype-interpretability-metrics` distribution alongside `protometrics`.

## Installation

Python 3.9 or later is required. From the `interpretability_metrics` directory
containing `pyproject.toml`, install the catalog:

```bash
python -m pip install -e '.[catalog]'
```

To use the Streamlit browser, install `.[catalog,ui]` instead. A measurement
runner may need its own dependencies, such as the `metrics` and `datasets`
extras.

## Configure the catalog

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

## Run a registered consumer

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

## Browse and validate results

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
