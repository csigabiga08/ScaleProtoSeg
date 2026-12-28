import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

from protocatalog.datasets import list_datasets, register_dataset
from protocatalog.models import find_model, list_models, register_model

APP = Path(__file__).resolve().parents[1] / "segmentation/catalog/app.py"


@pytest.mark.skipif(AppTest is None, reason="Install the catalog UI dependencies")
def test_ui_can_register_dataset(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    data = tmp_path / "data"
    data.mkdir()
    manifest = data / "manifest.json"
    manifest.write_text("{}")

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.text_input(key="dataset_name").set_value("pascal")
    app.text_input(key="dataset_version").set_value("v1")
    app.text_input(key="dataset_path").set_value(str(data))
    app.text_input(key="dataset_manifest").set_value(str(manifest))
    app.button(key="register_dataset_submit").click().run()

    assert not app.exception
    (dataset,) = list_datasets(root)
    assert (dataset["name"], dataset["version"], dataset["adapter"]) == ("pascal", "v1", "pascal")
    assert dataset["manifest"]["path"] == str(manifest.resolve())


@pytest.mark.skipif(AppTest is None, reason="Install the catalog UI dependencies")
def test_ui_can_register_model_with_runner(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.text_input(key="new_model_name").set_value("fixture")
    app.text_input(key="new_model_checkpoint").set_value(str(checkpoint))
    app.text_area(key="new_model_runner_argv").set_value(json.dumps([sys.executable, "-m", "consumer"]))
    app.text_input(key="new_model_runner_cwd").set_value(str(tmp_path))
    app.button(key="register_model_submit").click().run()

    assert not app.exception
    (model,) = list_models(root)
    assert model["runner"] == {"argv": [sys.executable, "-m", "consumer"], "cwd": str(tmp_path)}


@pytest.mark.skipif(AppTest is None, reason="Install the catalog UI dependencies")
def test_ui_can_attach_runner_to_registered_model(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")
    model = register_model(
        root=root,
        name="fixture",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="pascal",
        checkpoint=checkpoint,
    )

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.text_area(key=f"configured_runner_argv_{model['model_id']}").set_value(
        json.dumps([sys.executable, "-m", "consumer"])
    )
    app.text_input(key=f"configured_runner_cwd_{model['model_id']}").set_value(str(tmp_path))
    app.button(key="configure_runner_submit").click().run()

    assert not app.exception
    registered = find_model(model["model_id"], root)
    assert registered["runner"] == {"argv": [sys.executable, "-m", "consumer"], "cwd": str(tmp_path)}


@pytest.mark.skipif(AppTest is None, reason="Install the catalog UI dependencies")
def test_coverage_can_submit_registered_runner(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    data = tmp_path / "data"
    data.mkdir()
    dataset = register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=data)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")
    model = register_model(
        root=root,
        name="fixture",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="pascal",
        checkpoint=checkpoint,
        runner={"argv": [sys.executable, "-m", "runner"], "cwd": str(tmp_path)},
    )
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    app.text_area(key="runner_parameters").set_value('{"quantile": 0.9}')
    with patch(
        "protocatalog.jobs.submit_registered_runner_job",
        return_value={"job_id": "123", "node": "host"},
    ) as submit:
        app.button(key="submit_registered_runner_job").click().run()
    assert not app.exception
    assert submit.call_args.args[:4] == (model["model_id"], dataset["dataset_id"], "consistency", {"quantile": 0.9})
    assert any("123" in message.value for message in app.success)
