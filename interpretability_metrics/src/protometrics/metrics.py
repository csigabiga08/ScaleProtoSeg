"""Built-in metric implementations and name resolution."""

import math
from enum import Enum

import numpy as np
from protometrics.options import ExperimentalOptions


class MetricName(str, Enum):
    CONSISTENCY = "consistency"
    STABILITY = "stability"
    IMPRECISE_ACTIVATIONS = "imprecise_activations"


def _presence(
    maps, semantic, parts, class_id, proto_ids, quantile, max_parts, missing, options, precomputed=None, background=None
):
    import cv2
    import torch
    from protometrics.equivariance import quantile_map

    class_mask = semantic == class_id
    masked_parts = np.where(class_mask, parts, 0)
    if precomputed is not None:
        centroids = {part: list(points) for (cls, part), points in precomputed.items() if cls == class_id}
        if options.include_background_centroid:
            if background is None:
                raise ValueError("Legacy background centroids are not available")
            for (cls, part), points in background.items():
                if cls == class_id:
                    centroids.setdefault(part, []).extend(points)
    else:
        centroids = {}
        for part_id in np.unique(masked_parts):
            if part_id <= 0:
                continue
            _, _, _, points = cv2.connectedComponentsWithStats(
                (masked_parts == part_id).astype(np.uint8), 8, cv2.CV_32S
            )
            if not options.include_background_centroid:
                points = points[1:]
            centroids[int(part_id)] = np.round(points).astype(int)
    if not centroids:
        return []
    rows = []
    for proto_id in proto_ids:
        active = quantile_map(
            torch.from_numpy(maps[proto_id][None]), quantile, class_mask=torch.from_numpy(class_mask)
        ).numpy()[:, :, 0]
        hits = [missing] * (max_parts + 1)
        for part_id, points in centroids.items():
            hits[part_id] = int(any(active[y, x] for x, y in points))
        rows.append((proto_id, hits))
    return rows


class _BuiltinMetric:
    def __init__(self, *, quantile=0.8, threshold=0.8, std_dev=0.2, seed=0, experimental=ExperimentalOptions()):
        if not 0 <= quantile <= 1 or not 0 <= threshold <= 1 or not math.isfinite(std_dev) or std_dev < 0:
            raise ValueError("Invalid metric parameters")
        self.quantile, self.threshold, self.std_dev = quantile, threshold, std_dev
        self.seed, self.experimental = seed, experimental

    def prepare(self, assignments, selected, dataset, device):
        self.observations = []
        self.max_parts = dataset.max_parts

    def accepts(self, sample):
        return True

    def input_variants(self, image):
        return (image,)


class _PartMetric(_BuiltinMetric):
    missing = None

    def accepts(self, sample):
        return sample.parts is not None

    def observe(self, sample, semantic, ids, maps, assignments, excluded_class_ids):
        for class_id in np.unique(semantic):
            if not class_id or class_id in excluded_class_ids:
                continue
            class_protos = [proto for proto in ids if assignments[proto, class_id - 1]]
            presence_args = (
                semantic,
                sample.parts,
                class_id,
                class_protos,
                self.quantile,
                self.max_parts,
                self.missing,
                self.experimental,
                sample.part_centroids,
                sample.background_part_centroids,
            )
            clean = _presence(maps[0], *presence_args)
            noisy = dict(_presence(maps[1], *presence_args)) if len(maps) > 1 else {}
            for proto, hits in clean:
                row = dict(sample_id=sample.sample_id, class_id=int(class_id), prototype_id=proto, repetition=0)
                row.update({f"part_{i}": value for i, value in enumerate(hits)})
                if noisy:
                    row.update({f"noisy_part_{i}": value for i, value in enumerate(noisy[proto])})
                self.observations.append(row)


class ConsistencyMetric(_PartMetric):
    def summarize(self):
        if self.observations:
            from protometrics.part_activations import (
                consistent_prototypes,
                mean_part_activations,
            )

            columns = [f"part_{i}" for i in range(self.max_parts + 1)]
            flags = consistent_prototypes(mean_part_activations(self.observations, columns), self.threshold)
            return self.observations, float(flags.sum()), len(flags)
        return self.observations, 0.0, 0


class StabilityMetric(_PartMetric):
    missing = 0

    def prepare(self, assignments, selected, dataset, device):
        import torch

        super().prepare(assignments, selected, dataset, device)
        self.noise = torch.Generator(device=device).manual_seed(self.seed)

    def input_variants(self, image):
        import torch

        perturbed = image + self.std_dev * torch.randn(
            image.shape, generator=self.noise, device=image.device, dtype=image.dtype
        )
        return image, perturbed

    def summarize(self):
        numerator = float(
            sum(
                all(row[f"part_{i}"] == row[f"noisy_part_{i}"] for i in range(self.max_parts + 1))
                for row in self.observations
            )
        )
        return self.observations, numerator, len(self.observations)


class ImpreciseActivationsMetric(_BuiltinMetric):
    def prepare(self, assignments, selected, dataset, device):
        super().prepare(assignments, selected, dataset, device)
        if not np.all(assignments.sum(axis=1) == 1):
            raise ValueError("Imprecise activations require one class assignment per prototype")
        self.prototype_scores = {proto: [] for proto in selected}

    def observe(self, sample, semantic, ids, maps, assignments, excluded_class_ids):
        valid = semantic > 0
        for proto in ids:
            class_id = int(np.flatnonzero(assignments[proto])[0]) + 1
            inside = semantic == class_id
            outside = valid & ~inside
            counts = (int(inside.sum()), int(outside.sum()))
            sums = (
                float(maps[0][proto][inside].sum(dtype=np.float64)),
                float(maps[0][proto][outside].sum(dtype=np.float64)),
            )
            means = [s / n if n else 0 for s, n in zip(sums, counts)]
            score = means[1] / sum(means) if sum(means) else None
            if score is not None:
                self.prototype_scores[proto].append(score)
            self.observations.append(
                dict(
                    sample_id=sample.sample_id,
                    class_id=class_id,
                    prototype_id=proto,
                    repetition=0,
                    inside_activation_sum=sums[0],
                    inside_pixel_count=counts[0],
                    outside_activation_sum=sums[1],
                    outside_pixel_count=counts[1],
                    imprecise_activation=score,
                )
            )

    def summarize(self):
        scores = [float(np.mean(values)) for values in self.prototype_scores.values() if values]
        return self.observations, sum(scores), len(scores)


_METRICS = {
    MetricName.CONSISTENCY: ConsistencyMetric,
    MetricName.STABILITY: StabilityMetric,
    MetricName.IMPRECISE_ACTIVATIONS: ImpreciseActivationsMetric,
}


def create_metric(name, **options):
    """Create a fresh built-in metric by its string or enum name."""
    try:
        metric_class = _METRICS[MetricName(name)]
    except ValueError as error:
        raise ValueError(f"Unknown metric: {name}") from error
    return metric_class(**options)
