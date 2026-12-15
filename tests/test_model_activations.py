import cv2
import numpy as np
import pytest
import torch

from segmentation.model.measurement import aligned_activations


@pytest.mark.parametrize("numpy_log", [False, True])
def test_model_activation_conventions_match_legacy_noninteger_resize(numpy_log):
    distances = torch.tensor([[[[0.0, 0.3, 0.01], [0.2, 1.0, 2.0]]]])
    epsilon = 0.001
    expected = distances[0, 0]
    ratio = (expected + 1) / (expected + epsilon)
    expected = np.log(ratio.numpy()) if numpy_log else torch.log(ratio).numpy()
    expected = cv2.resize(expected, (7, 3), interpolation=cv2.INTER_NEAREST)
    result = aligned_activations(distances, (3, 7), epsilon, numpy_log=numpy_log)
    np.testing.assert_array_equal(result[0, 0], expected)
