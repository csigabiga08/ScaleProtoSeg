import json

import numpy as np
import pytest
import torch
from PIL import Image
from protometrics.datasets.reference import (
    CityscapesPartDataset,
    PascalPartDataset,
    ReferencePartDataset,
)
from protometrics.options import ExperimentalOptions


def _write_sample(root, semantic, parts=None, sids=None):
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (root / dirname / "val").mkdir(parents=True)
    (root / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    semantic = np.array(semantic)
    np.save(root / "annotations/val/a.npy", semantic)
    if parts is not None:
        np.save(root / "annotations_PIDS/val/a.npy", parts)
    if sids is not None:
        np.save(root / "annotations_SIDS/val/a.npy", sids)
    Image.new("RGB", (semantic.shape[1], semantic.shape[0])).save(root / "img_with_margin_0/val/a.png")


def _preprocess(image):
    return torch.zeros(3, image.height, image.width)


def test_reference_pascal_filters_and_merges(tmp_path):
    for dirname in ("annotations", "annotations_PIDS", "annotations_SIDS", "img_with_margin_0"):
        (tmp_path / dirname / "val").mkdir(parents=True)
    (tmp_path / "all_images.json").write_text(json.dumps({"val": ["a"]}))
    semantic = np.array([[8, 8, 8]], dtype=np.uint8)
    np.save(tmp_path / "annotations/val/a.npy", semantic)
    np.save(tmp_path / "annotations_SIDS/val/a.npy", np.array([[8, 8, 7]]))
    np.save(tmp_path / "annotations_PIDS/val/a.npy", np.array([[2, 3, 2]]))
    Image.new("RGB", (3, 1)).save(tmp_path / "img_with_margin_0/val/a.png")
    dataset = PascalPartDataset(
        tmp_path,
        lambda image: torch.zeros(3, image.height, image.width),
        merge_left_right=True,
    )
    sample = next(iter(dataset))
    assert sample.sample_id == "a"
    np.testing.assert_array_equal(sample.semantic, [[9, 9, 9]])
    np.testing.assert_array_equal(sample.parts, [[2, 3, 0]])
    np.testing.assert_array_equal(sample.part_centroids[(9, 2)], [[0, 0], [1, 0]])
    assert len(sample.background_part_centroids[(9, 2)]) == 2
    with pytest.raises(ValueError, match="alignment"):
        next(iter(ReferencePartDataset(tmp_path, "pascal", lambda image: torch.zeros(3, 2, 2))))


def test_cityscapes_filters_official_parts_and_maps_semantics(tmp_path):
    _write_sample(tmp_path, [[18, 18, 20]], [[4, 5, 5]], [[24, 24, 26]])
    sample = next(iter(CityscapesPartDataset(tmp_path, _preprocess)))
    np.testing.assert_array_equal(sample.semantic, [[12, 12, 14]])
    np.testing.assert_array_equal(sample.parts, [[4, -1, 5]])
    assert sample.part_centroids is None


@pytest.mark.parametrize(
    ("dataset_class", "semantic", "options"),
    [
        (PascalPartDataset, [[8, 8]], ExperimentalOptions(require_semantic_match=False)),
        (CityscapesPartDataset, [[18, 18]], ExperimentalOptions(official_parts_only=False)),
    ],
)
def test_disabled_filter_does_not_require_sids(tmp_path, dataset_class, semantic, options):
    _write_sample(tmp_path, semantic, [[2, 5]])
    sample = next(iter(dataset_class(tmp_path, _preprocess, experimental=options)))
    np.testing.assert_array_equal(sample.parts, [[2, 5]])


@pytest.mark.parametrize(("dataset_class", "semantic"), [(PascalPartDataset, [[8]]), (CityscapesPartDataset, [[18]])])
def test_missing_parts_does_not_require_sids(tmp_path, dataset_class, semantic):
    _write_sample(tmp_path, semantic)
    sample = next(iter(dataset_class(tmp_path, _preprocess)))
    assert sample.parts is None
    assert sample.part_centroids is None
    assert sample.background_part_centroids is None


@pytest.mark.parametrize(
    ("dataset_class", "semantic"), [(PascalPartDataset, [[8, 8]]), (CityscapesPartDataset, [[18, 18]])]
)
def test_enabled_filter_checks_sid_shape(tmp_path, dataset_class, semantic):
    _write_sample(tmp_path, semantic, [[1, 1]], [[8]])
    with pytest.raises(ValueError, match="SID and semantic annotation sizes differ"):
        next(iter(dataset_class(tmp_path, _preprocess)))


def test_legacy_factory_and_cityscapes_merge_validation(tmp_path):
    _write_sample(tmp_path, [[18]])
    assert isinstance(ReferencePartDataset(tmp_path, "cityscapes", _preprocess), CityscapesPartDataset)
    with pytest.raises(ValueError, match="only defined for Pascal"):
        CityscapesPartDataset(tmp_path, _preprocess, merge_left_right=True)
    with pytest.raises(ValueError, match="Unknown reference dataset"):
        ReferencePartDataset(tmp_path, "unknown", _preprocess)
