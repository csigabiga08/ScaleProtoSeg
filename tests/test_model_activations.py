import cv2
import numpy as np
import pytest
import torch

from segmentation.model.measurement import aligned_activations


def test_model_activation_matches_torch_log_and_nearest_resize():
    distances = torch.tensor([[[[0.0, 0.3, 0.01], [0.2, 1.0, 2.0]]]])
    epsilon = 0.001
    expected = distances[0, 0]
    ratio = (expected + 1) / (expected + epsilon)
    expected = torch.log(ratio).numpy()
    expected = cv2.resize(expected, (7, 3), interpolation=cv2.INTER_NEAREST)
    result = aligned_activations(distances, (3, 7), epsilon)
    np.testing.assert_array_equal(result[0, 0], expected)


@pytest.mark.parametrize("epsilon", [0, -0.01, 1.01, float("nan")])
def test_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        aligned_activations(torch.zeros(1, 1, 2, 2), (2, 2), epsilon)
