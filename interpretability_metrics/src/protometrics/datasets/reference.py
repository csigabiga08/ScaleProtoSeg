"""Reference adapters for preprocessed Pascal and Cityscapes validation data."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from protometrics.datasets.cityscapes_parts import filter_official_parts
from protometrics.datasets.pascal_parts import PASCAL_LEFT_RIGHT_PAIRS
from protometrics.interfaces import Sample
from protometrics.options import ExperimentalOptions

PASCAL_LABELS = (
    "__background__",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)
CITY_LABELS = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)
CITY_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 0,
    4: 0,
    5: 3,
    6: 4,
    7: 5,
    8: 0,
    9: 0,
    10: 0,
    11: 6,
    12: 0,
    13: 7,
    14: 8,
    15: 9,
    16: 10,
    17: 11,
    18: 12,
    19: 13,
    20: 14,
    21: 15,
    22: 16,
    23: 0,
    24: 0,
    25: 17,
    26: 18,
    27: 19,
    28: 0,
}
PASCAL_MAP = {255: 0, **{i: i + 1 for i in range(21)}}


class ReferencePartDataset:
    """Read the repository's preprocessed images, semantics and panoptic parts.

    ``preprocess`` must preserve spatial alignment and return a [C,H,W] tensor.
    Missing part files produce ``parts=None`` so semantic-only metrics can run.
    """

    def __init__(
        self,
        root,
        kind,
        preprocess,
        *,
        split="val",
        experimental=ExperimentalOptions(),
        merge_left_right=False,
    ):
        if kind not in ("pascal", "cityscapes"):
            raise ValueError(f"Unknown reference dataset: {kind}")
        if merge_left_right and kind != "pascal":
            raise ValueError("Left/right merging is only defined for Pascal")
        self.root, self.kind, self.preprocess, self.split = Path(root), kind, preprocess, split
        self.official_parts = experimental.official_parts_only
        self.semantic_match = experimental.require_semantic_match
        self.merge_left_right = merge_left_right
        self.class_labels = dict(enumerate(PASCAL_LABELS if kind == "pascal" else CITY_LABELS, 1))
        self.semantic_ids = PASCAL_MAP if kind == "pascal" else CITY_MAP
        self.max_parts = 24 if kind == "pascal" else 5
        with (self.root / "all_images.json").open(encoding="utf-8") as stream:
            self.sample_ids = json.load(stream)[split]

    def __iter__(self):
        for sample_id in self.sample_ids:
            semantic = np.load(self.root / "annotations" / self.split / f"{sample_id}.npy")
            if semantic.ndim == 3:
                semantic = semantic[:, :, 0]
            mapped = np.full(semantic.shape, -1, dtype=np.int64)
            for source, target in self.semantic_ids.items():
                mapped[semantic == source] = target
            if np.any(mapped < 0):
                raise ValueError(f"Unmapped semantic labels for {sample_id}")
            path = self.root / "annotations_PIDS" / self.split / f"{sample_id}.npy"
            parts = np.load(path) if path.is_file() else None
            part_centroids = None
            background_centroids = None
            if parts is not None:
                if parts.shape != semantic.shape:
                    raise ValueError(f"Part and semantic annotation sizes differ for {sample_id}")
                if (self.kind == "cityscapes" and self.official_parts) or (
                    self.kind == "pascal" and self.semantic_match
                ):
                    sids = np.load(self.root / "annotations_SIDS" / self.split / f"{sample_id}.npy")
                    if sids.shape != semantic.shape:
                        raise ValueError(f"SID and semantic annotation sizes differ for {sample_id}")
                    if self.kind == "cityscapes":
                        parts = filter_official_parts(sids, parts)
                    else:
                        valid = (sids == semantic) & (sids >= 1) & (sids <= 20) & (parts > 0)
                        parts = np.where(valid, parts, 0)
                if self.merge_left_right:
                    part_centroids = {}
                    background_centroids = {}
                    for class_id, label in self.class_labels.items():
                        reverse = {right: left for left, right in PASCAL_LEFT_RIGHT_PAIRS.get(label, ())}
                        for part_id in np.unique(parts[mapped == class_id]):
                            if part_id <= 0:
                                continue
                            binary = ((mapped == class_id) & (parts == part_id)).astype(np.uint8)
                            _, _, _, points = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
                            key = (class_id, reverse.get(part_id, int(part_id)))
                            part_centroids.setdefault(key, []).extend(np.round(points[1:]).astype(int))
                            background_centroids.setdefault(key, []).extend(np.round(points[:1]).astype(int))
            with Image.open(self.root / "img_with_margin_0" / self.split / f"{sample_id}.png") as source:
                image = self.preprocess(source.convert("RGB"))
            if tuple(image.shape[-2:]) != semantic.shape:
                raise ValueError(f"Preprocessing must preserve annotation alignment for {sample_id}")
            yield Sample(str(sample_id), image, mapped, parts, part_centroids, background_centroids)
