"""Launch a registered model runner as a subprocess using a JSON stdin contract."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from protocatalog import CatalogError, load_measurement
from protocatalog.datasets import find_dataset
from protocatalog.models import find_model


def runner_fingerprint(runner):
    payload = json.dumps(runner, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def launch(root, *, model, dataset, metric, parameters=None, timeout=None, expected_runner_sha256=None):
    root = Path(root).resolve()
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise CatalogError("Runner parameters must be a JSON object")
    try:
        json.dumps(parameters, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise CatalogError("Runner parameters must contain finite JSON values") from error
    registered_model = find_model(model, root, verify=True)
    registered_dataset = find_dataset(dataset, root, verify=True)
    runner = registered_model.get("runner")
    if not runner:
        raise CatalogError("Registered model has no runner command")
    if expected_runner_sha256 is not None and runner_fingerprint(runner) != expected_runner_sha256:
        raise CatalogError("Registered runner changed since submission")
    spec = {
        "model": registered_model["model_id"],
        "dataset": registered_dataset["dataset_id"],
        "metric": metric,
        "parameters": parameters,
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
    if any(key not in record["parameters"] or record["parameters"][key] != value for key, value in parameters.items()):
        raise CatalogError("Runner returned a measurement with mismatched parameters")
    return bundle
