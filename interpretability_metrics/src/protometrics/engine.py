"""Dataset- and model-independent prototype segmentation measurements."""

from dataclasses import dataclass
from itertools import zip_longest
from typing import Optional, Sequence

import numpy as np
import torch
from protometrics.interfaces import Metric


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


@torch.no_grad()
def measure(
    metric: Metric,
    model,
    dataset,
    *,
    device="cpu",
    prototype_ids: Optional[Sequence[int]] = None,
    excluded_class_ids=(),
):
    """Evaluate an aligned dataset; return observations and an aggregate score.

    Pass a configured, run-specific Metric object. The caller owns model setup,
    device placement, dataset policy and output.
    """
    labels = dataset.class_labels
    if set(labels) != set(range(1, len(labels) + 1)):
        raise ValueError("Dataset class labels must have consecutive one-based IDs")
    assignments = model.prototype_class_identity.detach().cpu().numpy() != 0
    if assignments.ndim != 2 or assignments.shape[1] != len(labels):
        raise ValueError("Prototype assignment matrix must match the dataset classes")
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
    candidates = []
    metric.prepare(assignments, selected, dataset, device)
    for sample in dataset:
        candidates.append(str(sample.sample_id))
        semantic = _validate_sample(sample, len(labels), dataset.max_parts)
        if not metric.accepts(sample):
            continue
        if not np.any(semantic):
            continue
        if not selected:
            continue
        image = sample.image.to(device)
        variants = tuple(metric.input_variants(image))
        if not variants:
            raise ValueError("A metric must provide at least one input variant")
        if any(not isinstance(variant, torch.Tensor) or variant.shape != image.shape for variant in variants):
            raise ValueError("Metric input variants must have the same shape as the sample image")
        batches = [_activation_batches(model, variant, assignments, selected, sample.sample_id) for variant in variants]
        for variant_batches in zip_longest(*batches):
            if any(batch is None for batch in variant_batches):
                raise ValueError("Activation batches differ between input variants")
            ids = variant_batches[0][0]
            if any(batch[0] != ids for batch in variant_batches[1:]):
                raise ValueError("Activation batches differ between input variants")
            metric.observe(
                sample, semantic, ids, tuple(batch[1] for batch in variant_batches), assignments, excluded_class_ids
            )
    observations, numerator, denominator = metric.summarize()
    return MetricResult(
        numerator / denominator if denominator else None, numerator, denominator, observations, selected, candidates
    )
