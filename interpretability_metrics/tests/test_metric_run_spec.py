import json

import pandas as pd

from protocatalog.jobs import metric_job_arguments
from protocatalog.models import register_model
from protocatalog.protocol import ConsistencyRunSpec


def test_metric_job_maps_dataset_kind_to_metric_cli_field(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")
    model = register_model(
        root=root,
        name="model",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="pascal",
        checkpoint=checkpoint,
    )

    run_spec = ConsistencyRunSpec(model=model["model_id"], dataset_kind="pascal")
    arguments = metric_job_arguments(
        {"metric": "consistency", "model.registration_id": model["model_id"]},
        frame=pd.DataFrame(),
        root=root,
    )
    overrides = dict(argument.split("=", 1) for argument in arguments[1:])

    assert run_spec.dataset_kind == "pascal"
    assert json.loads(overrides["data_type"]) == "pascal"
    assert "dataset_kind" not in overrides
