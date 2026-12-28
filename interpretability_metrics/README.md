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

## Guides

- [Metrics, model and dataset contracts, and reference adapters](src/protometrics/README.md)
- [Catalog configuration, runners, and browsing results](src/protocatalog/README.md)
