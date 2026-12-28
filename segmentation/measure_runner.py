"""JSON stdin runner for catalog-launched ScaleProtoSeg measurements."""

import json
import sys

from protocatalog.datasets import find_dataset
from protocatalog.protocol import (
    ConsistencyRunSpec,
    ImpreciseActivationsRunSpec,
    StabilityRunSpec,
)
from protometrics.metrics import MetricName

from segmentation.measure import run


def main():
    spec = json.load(sys.stdin)
    metric = spec["metric"]
    dataset = find_dataset(spec["dataset"], verify=True)
    types = {
        MetricName.CONSISTENCY.value: ConsistencyRunSpec,
        MetricName.STABILITY.value: StabilityRunSpec,
        MetricName.IMPRECISE_ACTIVATIONS.value: ImpreciseActivationsRunSpec,
    }
    input_type = types[metric]
    values = dict(model=spec["model"], dataset_kind=dataset["adapter"])
    if metric != MetricName.IMPRECISE_ACTIVATIONS:
        values.update(
            official_parts_only=dataset["adapter"] == "cityscapes",
            require_semantic_match=dataset["adapter"] == "pascal",
            exclude_background_centroid=True,
        )
    parameters = spec.get("parameters", {})
    if not isinstance(parameters, dict) or set(parameters) & {"model", "dataset", "data_type", "dataset_kind"}:
        raise ValueError("Run parameters cannot replace registered model or dataset inputs")
    values.update(parameters)
    bundle = run(input_type.model_validate(values), metric, dataset_reference=spec["dataset"])
    print(json.dumps({"bundle": str(bundle)}))


if __name__ == "__main__":
    main()
