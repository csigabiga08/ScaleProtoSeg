"""Reference adapters for preprocessed Pascal and Cityscapes validation data."""

import json
from abc import ABC, abstractmethod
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


class ReferencePartDatasetBase(ABC):
    """Read the shared preprocessed images, semantics and panoptic parts layout.

    ``preprocess`` must preserve spatial alignment and return a [C,H,W] tensor.
    Missing part files produce ``parts=None`` so semantic-only metrics can run.
    """

    def __init__(
        self,
        root,
        preprocess,
        *,
        split="val",
        experimental=ExperimentalOptions(),
        merge_left_right=False,
    ):
        self.root, self.preprocess, self.split = Path(root), preprocess, split
        self.official_parts = experimental.official_parts_only
        self.semantic_match = experimental.require_semantic_match
        self.merge_left_right = merge_left_right
        self.class_labels = dict(enumerate(self.labels, 1))
        with (self.root / "all_images.json").open(encoding="utf-8") as stream:
            self.sample_ids = json.load(stream)[split]

    def _load_sids(self, sample_id, semantic):
        sids = np.load(self.root / "annotations_SIDS" / self.split / f"{sample_id}.npy")
        if sids.shape != semantic.shape:
            raise ValueError(f"SID and semantic annotation sizes differ for {sample_id}")
        return sids

    @abstractmethod
    def _prepare_parts(self, sample_id, semantic, mapped, parts):
        """Return the parts and optional foreground/background centroid maps."""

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
                parts, part_centroids, background_centroids = self._prepare_parts(sample_id, semantic, mapped, parts)
            with Image.open(self.root / "img_with_margin_0" / self.split / f"{sample_id}.png") as source:
                image = self.preprocess(source.convert("RGB"))
            if tuple(image.shape[-2:]) != semantic.shape:
                raise ValueError(f"Preprocessing must preserve annotation alignment for {sample_id}")
            yield Sample(str(sample_id), image, mapped, parts, part_centroids, background_centroids)


class PascalPartDataset(ReferencePartDatasetBase):
    """Reference Pascal VOC part annotations with optional left/right merging."""

    kind = "pascal"
    labels = PASCAL_LABELS
    semantic_ids = PASCAL_MAP
    max_parts = 24

    def __init__(self, root, preprocess, *, split="val", experimental=ExperimentalOptions(), merge_left_right=False):
        super().__init__(root, preprocess, split=split, experimental=experimental, merge_left_right=merge_left_right)

    def _prepare_parts(self, sample_id, semantic, mapped, parts):
        if self.semantic_match:
            sids = self._load_sids(sample_id, semantic)
            valid = (sids == semantic) & (sids >= 1) & (sids <= 20) & (parts > 0)
            parts = np.where(valid, parts, 0)
        if not self.merge_left_right:
            return parts, None, None
        part_centroids, background_centroids = {}, {}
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
        return parts, part_centroids, background_centroids


class CityscapesPartDataset(ReferencePartDatasetBase):
    """Reference Cityscapes part annotations using the official taxonomy."""

    kind = "cityscapes"
    labels = CITY_LABELS
    semantic_ids = CITY_MAP
    max_parts = 5

    def __init__(self, root, preprocess, *, split="val", experimental=ExperimentalOptions(), merge_left_right=False):
        if merge_left_right:
            raise ValueError("Left/right merging is only defined for Pascal")
        super().__init__(root, preprocess, split=split, experimental=experimental, merge_left_right=merge_left_right)

    def _prepare_parts(self, sample_id, semantic, mapped, parts):
        if self.official_parts:
            parts = filter_official_parts(self._load_sids(sample_id, semantic), parts)
        return parts, None, None


def ReferencePartDataset(
    root, kind, preprocess, *, split="val", experimental=ExperimentalOptions(), merge_left_right=False
):
    """Construct a reference adapter using the original dataset-kind interface."""
    adapters = {"pascal": PascalPartDataset, "cityscapes": CityscapesPartDataset}
    try:
        adapter = adapters[kind]
    except KeyError as error:
        raise ValueError(f"Unknown reference dataset: {kind}") from error
    return adapter(root, preprocess, split=split, experimental=experimental, merge_left_right=merge_left_right)
