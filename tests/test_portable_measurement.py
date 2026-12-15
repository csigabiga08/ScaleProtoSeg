import json

import numpy as np
import torch
from PIL import Image

from segmentation.analysis.metrics.protocol import ConsistencyRunInput
from segmentation.catalog import load_observations
from segmentation.catalog.models import register_model
from protocatalog.datasets import register_dataset
from segmentation.measure import run


def test_portable_consumer_writes_valid_catalog_bundle(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"fixture")
    registered = register_model(
        root=root,
        name="test",
        architecture="ProtoSeg",
        dataset="pascal",
        config={"stage": "push"},
        checkpoint=checkpoint,
    )
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    semantic = np.ones((2, 2), dtype=np.uint8)
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS"):
        np.save(tmp_path / dirname / "val" / "a.npy", semantic)
    Image.new("RGB", (2, 2)).save(tmp_path / "img_with_margin_0/val/a.png")

    class Model:
        epsilon = 0.0001
        prototype_class_identity = torch.nn.functional.one_hot(torch.tensor([1]), 21)

        def to(self, device):
            return self

        def eval(self):
            return self

        def prototype_distances(self, image):
            return torch.tensor([[[[0.1, 10.0], [10.0, 10.0]]]])

    monkeypatch.setattr("segmentation.measure.load_model_checkpoint", lambda path: Model())
    monkeypatch.setitem(__import__("segmentation.measure", fromlist=["data_path"]).data_path, "pascal", str(tmp_path))
    dataset = register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=tmp_path)
    run_input = ConsistencyRunInput(
        model=registered["model_id"],
        data_type="pascal",
        quantile=0.0,
        require_semantic_match=True,
        exclude_background_centroid=True,
    )
    path = run(run_input, "consistency", device="cpu", dataset_reference=dataset["dataset_id"])
    record, rows = load_observations(path)
    assert record["status"] == "complete"
    assert record["protocol"]["implementation"]["protocol_version"] == 1
    assert len(record["protocol"]["implementation"]["source_sha256"]["engine"]) == 64
    assert record["protocol"]["parts"]["require_semantic_match"]
    assert record["dataset"]["registration_id"] == dataset["dataset_id"]
    assert len(rows) == 1 and rows[0]["prototype_id"] == "0"
