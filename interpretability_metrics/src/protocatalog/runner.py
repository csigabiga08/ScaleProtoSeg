"""Launch a registered consumer as a subprocess using a JSON stdin contract."""

import json
import os
import subprocess
from pathlib import Path

from protocatalog import CatalogError, load_measurement
from protocatalog.datasets import find_dataset
from protocatalog.models import find_model


def launch(root, *, model, dataset, metric, parameters=None, timeout=None):
    root = Path(root).resolve()
    registered_model = find_model(model, root, verify=True)
    registered_dataset = find_dataset(dataset, root, verify=True)
    runner = registered_model.get("runner")
    if not runner:
        raise CatalogError("Registered model has no runner command")
    spec = {
        "model": registered_model["model_id"],
        "dataset": registered_dataset["dataset_id"],
        "metric": metric,
        "parameters": parameters or {},
    }
    try:
        result = subprocess.run(
            runner["argv"],
            cwd=runner["cwd"],
            env={**os.environ, "MEASUREMENT_CATALOG_ROOT": str(root)},
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        response = json.loads(result.stdout.strip().splitlines()[-1])
        bundle = Path(response["bundle"]).resolve()
    except subprocess.CalledProcessError as error:
        raise CatalogError(f"Runner exited with status {error.returncode}: {error.stderr[-2000:]}") from error
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as error:
        raise CatalogError(f"Runner failed or returned an invalid response: {error}") from error
    if bundle.parent != root / "measurements":
        raise CatalogError("Runner returned a bundle outside the catalog")
    record = load_measurement(bundle)
    if (
        record["status"] != "complete"
        or record["metric"] != metric
        or record["model"].get("registration_id") != registered_model["model_id"]
        or record["dataset"].get("registration_id") != registered_dataset["dataset_id"]
    ):
        raise CatalogError("Runner returned a measurement with mismatched inputs")
    return bundle
