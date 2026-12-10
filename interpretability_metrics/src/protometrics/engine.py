"""Dataset- and model-independent prototype segmentation measurements."""

from dataclasses import dataclass
from itertools import zip_longest
import math
from typing import Optional, Sequence

import cv2
import numpy as np
import torch

from protometrics.equivariance import quantile_map
from protometrics.part_activations import consistent_prototypes, mean_part_activations
from protometrics.options import ExperimentalOptions


@dataclass(frozen=True)
class MetricResult:
    value: Optional[float]
    numerator: float
    denominator: int
    observations: list
    selected_prototype_ids: list
    candidates: list


def _validate_sample(sample, class_count, max_parts):
    semantic = np.asarray(sample.semantic)
    if sample.image.ndim != 3 or semantic.ndim != 2 or tuple(sample.image.shape[-2:]) != semantic.shape:
        raise ValueError(f"Image and semantic labels are not aligned for {sample.sample_id}")
    if not np.issubdtype(semantic.dtype, np.integer) or np.any(semantic < 0) or np.any(semantic > class_count):
        raise ValueError(f"Invalid semantic labels for {sample.sample_id}")
    if sample.parts is not None:
        parts = np.asarray(sample.parts)
        if parts.shape != semantic.shape or not np.issubdtype(parts.dtype, np.integer):
            raise ValueError(f"Invalid part labels for {sample.sample_id}")
        if np.any(parts > max_parts):
            raise ValueError(f"Part label exceeds dataset maximum for {sample.sample_id}")
    return semantic


def _activation_batches(model, image, assignments, selected, sample_id):
    batched = getattr(model, "prototype_activation_batches", None)
    if callable(batched):
        batches = batched(image.unsqueeze(0), selected)
    else:
        maps = model.prototype_activations(image.unsqueeze(0))
        expected = (1, assignments.shape[0], *image.shape[-2:])
        if not isinstance(maps, torch.Tensor) or tuple(maps.shape) != expected:
            raise ValueError(f"Invalid activation shape for {sample_id}; expected {expected}")
        batches = ((selected, maps[:, selected]),)
    seen = []
    for ids, maps in batches:
        ids = list(ids)
        if ids != selected[len(seen) : len(seen) + len(ids)]:
            raise ValueError(f"Activation batches must cover selected prototype IDs in order for {sample_id}")
        expected = (1, len(ids), *image.shape[-2:])
        if not ids or not isinstance(maps, torch.Tensor) or tuple(maps.shape) != expected:
            raise ValueError(f"Invalid activation shape for {sample_id}; expected {expected}")
        values = maps.detach().cpu().numpy()[0]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid prototype activations for {sample_id}")
        seen.extend(ids)
        yield ids, dict(zip(ids, values))
    if seen != selected:
        raise ValueError(f"Activation batches must cover selected prototype IDs in order for {sample_id}")


def _presence(
    maps, semantic, parts, class_id, proto_ids, quantile, max_parts, missing, options, precomputed=None, background=None
):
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


@torch.no_grad()
def measure(
    metric,
    model,
    dataset,
    *,
    device="cpu",
    prototype_ids: Optional[Sequence[int]] = None,
    excluded_class_ids=(),
    quantile=0.8,
    threshold=0.8,
    std_dev=0.2,
    seed=0,
    experimental=ExperimentalOptions(),
):
    """Evaluate an aligned dataset; return observations and an aggregate score.

    The caller owns model setup, device placement, dataset policy and output.
    """
    if metric not in ("consistency", "stability", "imprecise_activations"):
        raise ValueError(f"Unknown metric: {metric}")
    if not 0 <= quantile <= 1 or not 0 <= threshold <= 1 or not math.isfinite(std_dev) or std_dev < 0:
        raise ValueError("Invalid metric parameters")
    labels = dataset.class_labels
    if set(labels) != set(range(1, len(labels) + 1)):
        raise ValueError("Dataset class labels must have consecutive one-based IDs")
    assignments = model.prototype_class_identity.detach().cpu().numpy() != 0
    if assignments.ndim != 2 or assignments.shape[1] != len(labels):
        raise ValueError("Prototype assignment matrix must match the dataset classes")
    if metric == "imprecise_activations" and not np.all(assignments.sum(axis=1) == 1):
        raise ValueError("Imprecise activations require one class assignment per prototype")
    allowed = set(range(len(assignments))) if prototype_ids is None else set(int(i) for i in prototype_ids)
    if not allowed.issubset(set(range(len(assignments)))):
        raise ValueError("Selected prototype ID out of range")
    selected = list(
        dict.fromkeys(
            int(proto)
            for class_id in labels
            if class_id not in excluded_class_ids
            for proto in np.flatnonzero(assignments[:, class_id - 1])
            if int(proto) in allowed
        )
    )
    observations = []
    candidates = []
    noise = torch.Generator(device=device).manual_seed(seed)
    prototype_scores = {proto: [] for proto in selected}
    for sample in dataset:
        candidates.append(str(sample.sample_id))
        semantic = _validate_sample(sample, len(labels), dataset.max_parts)
        if metric != "imprecise_activations" and sample.parts is None:
            continue
        if not np.any(semantic):
            continue
        if not selected:
            continue
        image = sample.image.to(device)
        clean_batches = _activation_batches(model, image, assignments, selected, sample.sample_id)
        if metric == "stability":
            perturbed = image + std_dev * torch.randn(image.shape, generator=noise, device=device, dtype=image.dtype)
            noisy_batches = _activation_batches(model, perturbed, assignments, selected, sample.sample_id)
            pairs = zip_longest(clean_batches, noisy_batches)
        else:
            pairs = ((batch, None) for batch in clean_batches)
        for clean_batch, noisy_batch in pairs:
            if clean_batch is None or (metric == "stability" and noisy_batch is None):
                raise ValueError("Clean and noisy activation batches differ")
            ids, maps = clean_batch
            if noisy_batch is not None and noisy_batch[0] != ids:
                raise ValueError("Clean and noisy activation batches differ")
            noisy_maps = noisy_batch[1] if noisy_batch is not None else None
            if metric == "imprecise_activations":
                valid = semantic > 0
                for proto in ids:
                    class_id = int(np.flatnonzero(assignments[proto])[0]) + 1
                    inside = semantic == class_id
                    outside = valid & ~inside
                    counts = (int(inside.sum()), int(outside.sum()))
                    sums = (
                        float(maps[proto][inside].sum(dtype=np.float64)),
                        float(maps[proto][outside].sum(dtype=np.float64)),
                    )
                    means = [s / n if n else 0 for s, n in zip(sums, counts)]
                    score = means[1] / sum(means) if sum(means) else None
                    if score is not None:
                        prototype_scores[proto].append(score)
                    observations.append(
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
                continue
            for class_id in np.unique(semantic):
                if not class_id or class_id in excluded_class_ids:
                    continue
                class_protos = [proto for proto in ids if assignments[proto, class_id - 1]]
                missing = None if metric == "consistency" else 0
                clean = _presence(
                    maps,
                    semantic,
                    sample.parts,
                    class_id,
                    class_protos,
                    quantile,
                    dataset.max_parts,
                    missing,
                    experimental,
                    sample.part_centroids,
                    sample.background_part_centroids,
                )
                noisy = (
                    dict(
                        _presence(
                            noisy_maps,
                            semantic,
                            sample.parts,
                            class_id,
                            class_protos,
                            quantile,
                            dataset.max_parts,
                            missing,
                            experimental,
                            sample.part_centroids,
                            sample.background_part_centroids,
                        )
                    )
                    if noisy_maps is not None
                    else {}
                )
                for proto, hits in clean:
                    row = dict(sample_id=sample.sample_id, class_id=int(class_id), prototype_id=proto, repetition=0)
                    row.update({f"part_{i}": value for i, value in enumerate(hits)})
                    if noisy_maps is not None:
                        row.update({f"noisy_part_{i}": value for i, value in enumerate(noisy[proto])})
                    observations.append(row)
    if metric == "consistency" and observations:
        columns = [f"part_{i}" for i in range(dataset.max_parts + 1)]
        flags = consistent_prototypes(mean_part_activations(observations, columns), threshold)
        numerator, denominator = float(flags.sum()), len(flags)
    elif metric == "stability":
        numerator = float(
            sum(
                all(row[f"part_{i}"] == row[f"noisy_part_{i}"] for i in range(dataset.max_parts + 1))
                for row in observations
            )
        )
        denominator = len(observations)
    elif metric == "imprecise_activations":
        scores = [float(np.mean(values)) for values in prototype_scores.values() if values]
        numerator, denominator = sum(scores), len(scores)
    else:
        numerator, denominator = 0.0, 0
    return MetricResult(
        numerator / denominator if denominator else None, numerator, denominator, observations, selected, candidates
    )
