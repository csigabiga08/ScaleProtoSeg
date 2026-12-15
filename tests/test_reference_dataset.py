import json

import numpy as np
import pytest
import torch
from PIL import Image

from protometrics.datasets.reference import CITY_MAP, PASCAL_MAP, ReferencePartDataset
from protometrics.engine import measure
from segmentation.analysis.metrics import helpers
from segmentation.constants import CITYSCAPES_19_EVAL_CATEGORIES, PASCAL_ID_MAPPING


def test_reference_mappings_match_consumer():
    assert CITY_MAP == CITYSCAPES_19_EVAL_CATEGORIES
    assert PASCAL_MAP == PASCAL_ID_MAPPING


def test_reference_pascal_filters_and_merges(tmp_path):
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    semantic = np.array([[8, 8, 8]], dtype=np.uint8)
    np.save(tmp_path / "annotations/val/a.npy", semantic)
    np.save(tmp_path / "annotations_SIDS/val/a.npy", np.array([[8, 8, 7]]))
    np.save(tmp_path / "annotations_PIDS/val/a.npy", np.array([[2, 3, 2]]))
    Image.new("RGB", (3, 1)).save(tmp_path / "img_with_margin_0/val/a.png")
    dataset = ReferencePartDataset(
        tmp_path,
        "pascal",
        lambda image: torch.zeros(3, image.height, image.width),
        merge_left_right=True,
    )
    sample = next(iter(dataset))
    assert sample.sample_id == "a"
    np.testing.assert_array_equal(sample.semantic, [[9, 9, 9]])
    np.testing.assert_array_equal(sample.parts, [[2, 3, 0]])
    np.testing.assert_array_equal(sample.part_centroids[(9, 2)], [[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="alignment"):
        next(iter(ReferencePartDataset(tmp_path, "pascal", lambda image: torch.zeros(3, 2, 2))))


def test_merged_parts_preserve_legacy_independent_centroids(tmp_path, monkeypatch):
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    np.save(tmp_path / "annotations/val/a.npy", [[8, 8, 8]])
    np.save(tmp_path / "annotations_SIDS/val/a.npy", [[8, 8, 8]])
    np.save(tmp_path / "annotations_PIDS/val/a.npy", [[2, 3, 0]])
    Image.new("RGB", (3, 1)).save(tmp_path / "img_with_margin_0/val/a.png")
    image = torch.zeros(3, 1, 3)
    dataset = ReferencePartDataset(tmp_path, "pascal", lambda _: image, merge_left_right=True)
    sample = next(iter(dataset))

    class Model:
        prototype_class_identity = torch.nn.functional.one_hot(torch.tensor([8]), 21)
        epsilon = 0.0001

        def prototype_activations(self, x):
            return torch.tensor([[[[0.0, 1.0, 0.0]]]])

        def conv_features(self, x):
            return None

        def forward_from_conv_features(self, features):
            return None, torch.tensor([[[[10.0, 0.1, 10.0]]]])

    monkeypatch.setattr(helpers, "to_normalized_tensor", lambda _: image)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    _, legacy = helpers.part_intersect(
        Image.new("RGB", (3, 1)),
        sample.semantic,
        sample.parts,
        Model(),
        {8: "cat"},
        "a",
        0.0,
        max_parts=24,
        missing_parts_nan=True,
        exclude_background_centroid=True,
        merge_left_right_parts=True,
    )
    result = measure("consistency", Model(), dataset, quantile=0.0)
    assert legacy[0][2] == result.observations[0]["part_2"] == 1
    assert np.isnan(legacy[0][3]) and result.observations[0]["part_3"] is None
