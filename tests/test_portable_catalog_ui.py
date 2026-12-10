import sys
from pathlib import Path
from unittest.mock import patch

import pytest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

from protocatalog.datasets import register_dataset
from protocatalog.models import register_model

APP = Path(__file__).resolve().parents[1] / "segmentation/catalog/app.py"


@pytest.mark.skipif(AppTest is None, reason="Install the catalog UI dependencies")
def test_coverage_can_submit_registered_portable_runner(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    monkeypatch.setenv("MEASUREMENT_CATALOG_ROOT", str(root))
    data = tmp_path / "data"
    data.mkdir()
    dataset = register_dataset(root=root, name="pascal", version="v1", adapter="pascal", path=data)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")
    model = register_model(
        root=root,
        name="fixture",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="pascal",
        checkpoint=checkpoint,
        runner={"argv": [sys.executable, "-m", "consumer"], "cwd": str(tmp_path)},
    )
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    app.text_area(key="portable_parameters").set_value('{"quantile": 0.9}')
    with patch("protocatalog.jobs.submit_portable", return_value={"job_id": "123", "node": "host"}) as submit:
        app.button(key="portable_submit").click().run()
    assert not app.exception
    assert submit.call_args.args[:4] == (model["model_id"], dataset["dataset_id"], "consistency", {"quantile": 0.9})
    assert any("123" in message.value for message in app.success)
