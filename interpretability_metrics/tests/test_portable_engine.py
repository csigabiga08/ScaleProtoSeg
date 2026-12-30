import numpy as np
import pytest
import torch
from protometrics.engine import measure
from protometrics.interfaces import Sample
from protometrics.metrics import (
    ConsistencyMetric,
    ImpreciseActivationsMetric,
    MetricName,
    StabilityMetric,
    create_metric,
)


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
    consistency = measure(ConsistencyMetric(quantile=0, threshold=0), model, dataset, prototype_ids=[0])
    assert consistency.value == 1
    assert consistency.selected_prototype_ids == [0]
    assert consistency.observations[0]["part_1"] == 1
    stability = measure(StabilityMetric(quantile=0, std_dev=0), model, dataset)
    assert stability.value == 1
    imprecise = measure(ImpreciseActivationsMetric(), model, dataset)
    assert imprecise.value == 0.5
    assert imprecise.denominator == 2


def test_rejects_misaligned_model_output():
    class BadModel(ToyModel):
        def prototype_activations(self, image):
            return torch.zeros(1, 2, 1, 1)

    with pytest.raises(ValueError, match="activation shape"):
        measure(ConsistencyMetric(), BadModel(), ToyDataset())


@pytest.mark.parametrize("metric_class", [ConsistencyMetric, StabilityMetric, ImpreciseActivationsMetric])
def test_optional_batched_model_matches_full_maps(metric_class):
    class BatchedModel(ToyModel):
        def prototype_activation_batches(self, image, prototype_ids):
            for proto in prototype_ids:
                yield [proto], self.prototype_activations(image)[:, [proto]]

    kwargs = dict(quantile=0, std_dev=0, threshold=0)
    batched = measure(metric_class(**kwargs), BatchedModel(), ToyDataset())
    full = measure(metric_class(**kwargs), ToyModel(), ToyDataset())
    assert batched == full


def test_part_metrics_support_multi_class_prototypes():
    class SharedModel:
        prototype_class_identity = torch.tensor([[1, 1]])

        def prototype_activations(self, image):
            return image[:, :1]

    result = measure(ConsistencyMetric(quantile=0, threshold=0), SharedModel(), ToyDataset())
    assert result.selected_prototype_ids == [0]
    assert {row["class_id"] for row in result.observations} == {1, 2}
    with pytest.raises(ValueError, match="one class assignment"):
        measure(ImpreciseActivationsMetric(), SharedModel(), ToyDataset())


def test_rejects_batched_model_that_omits_requested_prototypes():
    class IncompleteModel(ToyModel):
        def prototype_activation_batches(self, image, prototype_ids):
            yield [prototype_ids[0]], self.prototype_activations(image)[:, :1]

    with pytest.raises(ValueError, match="cover selected prototype IDs"):
        measure(ConsistencyMetric(), IncompleteModel(), ToyDataset())

    with pytest.raises(ValueError, match="Invalid metric parameters"):
        StabilityMetric(std_dev=float("nan"))


@pytest.mark.parametrize(
    ("name", "metric_class"),
    [
        (MetricName.CONSISTENCY, ConsistencyMetric),
        (MetricName.STABILITY, StabilityMetric),
        (MetricName.IMPRECISE_ACTIVATIONS, ImpreciseActivationsMetric),
    ],
)
def test_named_metric_matches_explicit_metric_object(name, metric_class):
    options = dict(quantile=0, std_dev=0, threshold=0)
    assert measure(create_metric(name, **options), ToyModel(), ToyDataset()) == measure(
        metric_class(**options), ToyModel(), ToyDataset()
    )


def test_custom_metric_is_evaluated_without_registration():
    class CustomMetric:
        def prepare(self, assignments, selected, dataset, device):
            self.rows = []

        def accepts(self, sample):
            return True

        def input_variants(self, image):
            return (image,)

        def observe(self, sample, semantic, ids, maps, assignments, excluded_class_ids):
            self.rows.extend({"sample_id": sample.sample_id, "prototype_id": proto} for proto in ids)

        def summarize(self):
            return self.rows, float(len(self.rows)), len(self.rows)

    result = measure(CustomMetric(), ToyModel(), ToyDataset(), prototype_ids=[1])
    assert result.value == 1
    assert result.selected_prototype_ids == [1]
    assert result.observations == [{"sample_id": "one", "prototype_id": 1}]


def test_unknown_metric_name_is_rejected():
    with pytest.raises(ValueError, match="Unknown metric"):
        create_metric("not-a-metric")


def test_custom_metric_rejects_misaligned_variants():
    metric = create_metric(MetricName.CONSISTENCY)
    metric.input_variants = lambda image: (image[:, :-1],)
    with pytest.raises(ValueError, match="same shape"):
        measure(metric, ToyModel(), ToyDataset())
