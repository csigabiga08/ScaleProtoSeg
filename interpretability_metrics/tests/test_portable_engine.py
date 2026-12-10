import numpy as np
import pytest
import torch

from protometrics.engine import measure
from protometrics.interfaces import Sample


class ToyModel:
    prototype_class_identity = torch.tensor([[1, 0], [0, 1]])

    def prototype_activations(self, image):
        return torch.stack((image[:, 0], image[:, 0]), dim=1)


class ToyDataset:
    class_labels = {1: "one", 2: "two"}
    max_parts = 2
    sample_ids = ["one"]

    def __iter__(self):
        yield Sample(
            "one",
            torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]),
            np.array([[1, 1], [2, 2]]),
            np.array([[1, 1], [2, 2]]),
        )


def test_portable_metrics_and_selected_prototypes():
    model, dataset = ToyModel(), ToyDataset()
    consistency = measure("consistency", model, dataset, quantile=0, threshold=0, prototype_ids=[0])
    assert consistency.value == 1
    assert consistency.selected_prototype_ids == [0]
    assert consistency.observations[0]["part_1"] == 1
    stability = measure("stability", model, dataset, quantile=0, std_dev=0)
    assert stability.value == 1
    imprecise = measure("imprecise_activations", model, dataset)
    assert imprecise.value == 0.5
    assert imprecise.denominator == 2


def test_rejects_misaligned_model_output():
    class BadModel(ToyModel):
        def prototype_activations(self, image):
            return torch.zeros(1, 2, 1, 1)

    with pytest.raises(ValueError, match="activation shape"):
        measure("consistency", BadModel(), ToyDataset())


@pytest.mark.parametrize("metric", ["consistency", "stability", "imprecise_activations"])
def test_optional_batched_model_matches_full_maps(metric):
    class BatchedModel(ToyModel):
        def prototype_activation_batches(self, image, prototype_ids):
            for proto in prototype_ids:
                yield [proto], self.prototype_activations(image)[:, [proto]]

    kwargs = dict(quantile=0, std_dev=0, threshold=0)
    batched = measure(metric, BatchedModel(), ToyDataset(), **kwargs)
    full = measure(metric, ToyModel(), ToyDataset(), **kwargs)
    assert batched == full


def test_part_metrics_support_multi_class_prototypes():
    class SharedModel:
        prototype_class_identity = torch.tensor([[1, 1]])

        def prototype_activations(self, image):
            return image[:, :1]

    result = measure("consistency", SharedModel(), ToyDataset(), quantile=0, threshold=0)
    assert result.selected_prototype_ids == [0]
    assert {row["class_id"] for row in result.observations} == {1, 2}
    with pytest.raises(ValueError, match="one class assignment"):
        measure("imprecise_activations", SharedModel(), ToyDataset())


def test_rejects_batched_model_that_omits_requested_prototypes():
    class IncompleteModel(ToyModel):
        def prototype_activation_batches(self, image, prototype_ids):
            yield [prototype_ids[0]], self.prototype_activations(image)[:, :1]

    with pytest.raises(ValueError, match="cover selected prototype IDs"):
        measure("consistency", IncompleteModel(), ToyDataset())

    with pytest.raises(ValueError, match="Invalid metric parameters"):
        measure("stability", ToyModel(), ToyDataset(), std_dev=float("nan"))
