import numpy as np
import torch
from PIL import Image
from protometrics.engine import measure
from protometrics.interfaces import Sample
from protometrics.metrics import (
    ConsistencyMetric,
    ImpreciseActivationsMetric,
    StabilityMetric,
)

from segmentation.analysis.metrics import helpers, imprecise_activations
from segmentation.measure import ActivationAdapter


def test_portable_engine_matches_legacy_scores_and_observations(monkeypatch):
    distances = torch.tensor([[[[0.1, 0.5], [0.2, 0.7]]]])
    semantic = np.ones((4, 4), dtype=np.int64)
    parts = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2]])
    image = torch.zeros((3, 4, 4))

    class Model:
        prototype_class_identity = torch.ones((1, 1))
        epsilon = 0.0001

        def prototype_distances(self, x):
            return distances

        def conv_features(self, x):
            return None

        def forward_from_conv_features(self, features):
            return None, distances

    class Dataset:
        class_labels = {1: "object"}
        sample_ids = ["a"]
        max_parts = 2

        def __iter__(self):
            yield Sample("a", image, semantic, parts)

    model = Model()
    monkeypatch.setattr(helpers, "to_normalized_tensor", lambda _: image)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    _, legacy = helpers.part_intersect(
        Image.new("RGB", (4, 4)),
        semantic,
        parts,
        model,
        {0: "object"},
        "a",
        0.5,
        max_parts=2,
        missing_parts_nan=True,
        exclude_background_centroid=True,
    )
    new = measure(ConsistencyMetric(quantile=0.5), ActivationAdapter(model), Dataset())
    for i in range(3):
        assert new.observations[0][f"part_{i}"] == (None if np.isnan(legacy[0][i]) else legacy[0][i])

    _, legacy_stability = helpers.part_intersect(
        Image.new("RGB", (4, 4)),
        semantic,
        parts,
        model,
        {0: "object"},
        "a",
        0.5,
        max_parts=2,
        missing_parts_nan=False,
        exclude_background_centroid=True,
    )
    stable = measure(StabilityMetric(quantile=0.5, std_dev=0), ActivationAdapter(model), Dataset())
    assert stable.value == 1
    for i in range(3):
        assert stable.observations[0][f"part_{i}"] == legacy_stability[0][i]

    activation = torch.log((distances + 1) / (distances + model.epsilon)).numpy()[0]
    counts = imprecise_activations._class_pixel_counts(semantic, activation.shape[-2:], 1)
    expected = imprecise_activations._activation_sums(activation, counts, np.array([0]))
    precise = measure(ImpreciseActivationsMetric(), ActivationAdapter(model), Dataset())
    np.testing.assert_allclose(precise.observations[0]["inside_activation_sum"], expected[0, 0])
    np.testing.assert_allclose(precise.observations[0]["outside_activation_sum"], expected[0, 1])
