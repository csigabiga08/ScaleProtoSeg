"""Activation convention used by the ScaleProtoSeg evaluation protocols."""

from numbers import Real

import cv2
import numpy as np
import torch


def aligned_activations(distances, size, epsilon, *, numpy_log=False):
    if not isinstance(epsilon, Real) or not 0 < epsilon <= 1:
        raise ValueError("epsilon must be in (0, 1]")
    if numpy_log:
        values = distances.detach().cpu().numpy()
        values = np.log((values + 1) / (values + epsilon))
    else:
        values = torch.log((distances + 1) / (distances + epsilon)).detach().cpu().numpy()
    height, width = size
    planes = values.reshape(-1, *values.shape[-2:])
    resized = np.stack([cv2.resize(plane, (width, height), interpolation=cv2.INTER_NEAREST) for plane in planes])
    return torch.from_numpy(resized.reshape(*values.shape[:2], height, width))
