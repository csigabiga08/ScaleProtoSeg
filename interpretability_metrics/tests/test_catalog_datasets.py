import sys

import pytest
from protocatalog import CatalogError
from protocatalog.architectures import ARCHITECTURES, register_architecture
from protocatalog.datasets import find_dataset, list_datasets, register_dataset
from protocatalog.models import find_model, register_model, set_runner
from protocatalog.output import MetricOutput
from protocatalog.runner import launch
from pydantic import BaseModel


def test_dataset_registration_and_manifest_verification(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    manifest = data / "manifest.json"
    manifest.write_text("first")
    registered = register_dataset(
        root=root, name="pascal", version="v1", adapter="pascal", path=data, manifest=manifest
    )
    assert find_dataset("pascal/v1", root, verify=True) == registered
    assert list_datasets(root) == [registered]
    with pytest.raises(CatalogError, match="already registered"):
        register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=data)
    manifest.write_text("changed")
    with pytest.raises(CatalogError, match="manifest changed"):
        find_dataset(registered["dataset_id"], root, verify=True)


def test_plugin_registration_is_only_required_when_registering(tmp_path):
    class Schema(BaseModel):
        stage: str
        width: int

    register_architecture("ExternalModel", 1, Schema)
    try:
        checkpoint = tmp_path / "model.pth"
        checkpoint.write_bytes(b"checkpoint")
        record = register_model(
            root=tmp_path,
            name="model",
            architecture="ExternalModel",
            config={"stage": "push", "width": 4},
            dataset="pascal",
            checkpoint=checkpoint,
        )
        del ARCHITECTURES[("ExternalModel", 1)]
        assert find_model(record["model_id"], tmp_path) == record
    finally:
        ARCHITECTURES.pop(("ExternalModel", 1), None)


def test_catalog_launches_registered_runner_and_verifies_bundle(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    data = tmp_path / "data"
    data.mkdir()
    dataset = register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=data)
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")
    output_path = root / "response.txt"
    runner = {
        "argv": [
            sys.executable,
            "-c",
            "import sys; sys.stdin.read(); print(open(sys.argv[1]).read())",
            str(output_path),
        ],
        "cwd": str(tmp_path),
    }
    model = register_model(
        root=root,
        name="model",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="pascal",
        checkpoint=checkpoint,
    )
    model = set_runner(model["model_id"], runner, root)
    output = MetricOutput(
        "consistency",
        checkpoint,
        "pascal",
        model_name="model",
        training_phase="push",
        model_ref=model["model_id"],
        protocol={"observation_columns": ["part_1"]},
    )
    output.update_dataset_metadata(registration_id=dataset["dataset_id"])
    output.finish(None, numerator=0, denominator=0)
    import json

    output_path.write_text(json.dumps({"bundle": str(output.path)}))
    assert launch(root, model=model["model_id"], dataset=dataset["dataset_id"], metric="consistency") == output.path
    with pytest.raises(CatalogError, match="mismatched"):
        launch(root, model=model["model_id"], dataset=dataset["dataset_id"], metric="stability")
    with pytest.raises(CatalogError, match="mismatched parameters"):
        launch(
            root,
            model=model["model_id"],
            dataset=dataset["dataset_id"],
            metric="consistency",
            parameters={"quantile": 0.4},
        )
