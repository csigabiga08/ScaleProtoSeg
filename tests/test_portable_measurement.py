import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from portable_model_fixture import FixtureModel
from protocatalog.datasets import register_dataset
from protocatalog.runner import launch
from protometrics import metrics
from protometrics.datasets import cityscapes_parts, pascal_parts

from segmentation import measure_runner
from segmentation.analysis.metrics.protocol import ConsistencyRunSpec
from segmentation.catalog import load_observations, sha256_file
from segmentation.catalog.models import register_model
from segmentation.measure import run


@pytest.mark.parametrize(
    ("kind", "semantic_id", "sid", "class_index", "num_classes", "adapter"),
    [
        ("pascal", 1, 1, 1, 21, "PascalPartDataset"),
        ("cityscapes", 18, 24, 11, 19, "CityscapesPartDataset"),
    ],
)
def test_portable_consumer_writes_valid_catalog_bundle(
    tmp_path, monkeypatch, kind, semantic_id, sid, class_index, num_classes, adapter
):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"fixture")
    registered = register_model(
        root=root,
        name="test",
        architecture="ProtoSeg",
        dataset=kind,
        config={"stage": "push"},
        checkpoint=checkpoint,
    )
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    np.save(tmp_path / "annotations/val/a.npy", np.full((2, 2), semantic_id, dtype=np.uint8))
    np.save(tmp_path / "annotations_PIDS/val/a.npy", np.ones((2, 2), dtype=np.uint8))
    np.save(tmp_path / "annotations_SIDS/val/a.npy", np.full((2, 2), sid, dtype=np.uint8))
    Image.new("RGB", (2, 2)).save(tmp_path / "img_with_margin_0/val/a.png")

    class Model:
        epsilon = 0.0001
        prototype_class_identity = torch.nn.functional.one_hot(torch.tensor([class_index]), num_classes)

        def to(self, device):
            return self

        def eval(self):
            return self

        def prototype_distances(self, image):
            return torch.tensor([[[[0.1, 10.0], [10.0, 10.0]]]])

    monkeypatch.setattr("segmentation.measure.load_model_checkpoint", lambda path: Model())
    monkeypatch.setitem(__import__("segmentation.measure", fromlist=["data_path"]).data_path, kind, str(tmp_path))
    dataset = register_dataset(root=root, name=kind, version="v1", adapter=kind, path=tmp_path)
    run_input = ConsistencyRunSpec(
        model=registered["model_id"],
        dataset_kind=kind,
        quantile=0.0,
        require_semantic_match=kind == "pascal",
        official_parts_only=kind == "cityscapes",
        exclude_background_centroid=True,
    )
    path = run(run_input, "consistency", device="cpu", dataset_reference=dataset["dataset_id"])
    record, rows = load_observations(path)
    assert record["status"] == "complete"
    assert record["protocol"]["implementation"]["protocol_version"] == 2
    assert record["protocol"]["implementation"]["activation"] == "log_similarity_torch"
    assert len(record["protocol"]["implementation"]["source_sha256"]["engine"]) == 64
    assert record["protocol"]["implementation"]["source_sha256"]["metric"] == sha256_file(metrics.__file__)[0]
    assert record["protocol"]["implementation"]["dataset_adapter"] == f"protometrics.datasets.reference.{adapter}"
    taxonomy = pascal_parts if kind == "pascal" else cityscapes_parts
    assert (
        record["protocol"]["implementation"]["source_sha256"]["dataset_taxonomy"] == sha256_file(taxonomy.__file__)[0]
    )
    assert record["protocol"]["parts"]["require_semantic_match"] == (kind == "pascal")
    assert record["protocol"]["parts"]["official_parts_only"] == (kind == "cityscapes")
    assert record["dataset"]["registration_id"] == dataset["dataset_id"]
    assert "dataset_kind" not in record["parameters"]
    assert "data_type" not in record["parameters"]
    assert len(rows) == 1 and rows[0]["prototype_id"] == "0"


@pytest.mark.parametrize("field", ["model", "dataset", "data_type", "dataset_kind"])
def test_runner_parameters_cannot_replace_registered_inputs(monkeypatch, field):
    monkeypatch.setattr(measure_runner, "find_dataset", lambda *args, **kwargs: {"adapter": "pascal"})
    spec = {"model": "chosen", "dataset": "pascal/v1", "metric": "consistency", "parameters": {field: "other"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(spec)))
    with pytest.raises(ValueError, match="cannot replace"):
        measure_runner.main()


@pytest.mark.parametrize(
    ("metric", "parameters", "score"),
    [
        ("consistency", {"quantile": 0.0}, 1),
        ("stability", {"quantile": 0.0}, 1),
        ("imprecise_activations", {}, 0),
    ],
)
def test_catalog_launch_runs_consumer_in_subprocess(tmp_path, monkeypatch, metric, parameters, score):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    semantic = np.ones((2, 2), dtype=np.uint8)
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS"):
        np.save(tmp_path / dirname / "val" / "a.npy", semantic)
    Image.new("RGB", (2, 2)).save(tmp_path / "img_with_margin_0/val/a.png")
    dataset = register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=tmp_path)
    checkpoint = tmp_path / "model.pth"
    torch.save(FixtureModel(), checkpoint)
    runner = {"argv": [sys.executable, "-m", "segmentation.measure_runner"], "cwd": str(Path(__file__).parents[1])}
    model = register_model(
        root=root,
        name="fixture",
        architecture="ProtoSeg",
        dataset="pascal",
        config={"stage": "push"},
        checkpoint=checkpoint,
        runner=runner,
    )
    bundle = launch(root, model=model["model_id"], dataset=dataset["dataset_id"], metric=metric, parameters=parameters)
    record, rows = load_observations(bundle)
    assert record["scores"][metric]["value"] == score
    assert record["execution"]["runner"] == runner
    assert record["dataset"]["registration_id"] == dataset["dataset_id"]
    assert len(rows) == 1


@pytest.mark.parametrize("metric", ["consistency", "stability", "imprecise_activations"])
def test_measure_cli_translates_data_type_to_dataset_kind(monkeypatch, metric, capsys):
    from segmentation import measure

    calls = []
    monkeypatch.setattr(sys, "argv", ["measure", metric, "--model", "chosen", "--data-type", "cityscapes"])
    monkeypatch.setattr(measure, "run", lambda spec, metric, **kwargs: calls.append((spec, metric)) or "bundle")
    measure.main()

    assert capsys.readouterr().out.strip() == "bundle"
    assert calls[0][0].dataset_kind == "cityscapes"
    assert calls[0][1] == metric
