import json
import subprocess
import sys

import pytest
from protocatalog import CatalogError
from protocatalog.datasets import register_dataset
from protocatalog.jobs import (
    registered_runner_arguments,
    submission_path,
    submit_registered_runner_job,
)
from protocatalog.models import register_model, set_runner
from protocatalog.runner import launch


def test_catalog_jobs_import_without_metric_dependencies():
    code = """
import sys

class BlockMetricDependencies:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'cv2'}:
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, BlockMetricDependencies())
from protocatalog import jobs
assert 'consistency' in jobs.RUN_SPECS
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def registered(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "measurements").mkdir()
    data = tmp_path / "data"
    data.mkdir()
    dataset = register_dataset(root=root, name="example", version="v1", adapter="example", path=data)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"weights")
    runner = {"argv": [sys.executable, "-m", "runner"], "cwd": str(tmp_path)}
    model = register_model(
        root=root,
        name="model",
        architecture="ProtoSeg",
        config={"stage": "push"},
        dataset="example",
        checkpoint=checkpoint,
        runner=runner,
    )
    return root, model, dataset


def test_registered_runner_job_claims_receipt_and_pins_runner(registered, tmp_path, monkeypatch):
    root, model, dataset = registered
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout="12345;cluster\n" if args[0] == "sbatch" else "", stderr="")

    monkeypatch.setattr("protocatalog.jobs.current_slurm_node", lambda: "node1")
    monkeypatch.setattr("protocatalog.jobs.subprocess.run", fake_run)
    parameters = {"quantile": 0.8}
    receipt = submit_registered_runner_job(
        model["model_id"], dataset["dataset_id"], "consistency", parameters, tmp_path, root, sys.executable
    )
    assert receipt["job_id"] == "12345"
    command, kwargs = calls[-1]
    assert command[0] == "sbatch"
    assert command[command.index("--runner-sha256") + 1] == receipt["arguments"][-1]
    assert json.loads(command[command.index("--parameters") + 1]) == parameters
    assert kwargs["env"]["CATALOG_PYTHON"] == sys.executable
    assert json.loads(submission_path(root, receipt["arguments"]).read_text())["status"] == "submitted"
    with pytest.raises(ValueError, match="already has a submission receipt"):
        submit_registered_runner_job(
            model["model_id"], dataset["dataset_id"], "consistency", parameters, tmp_path, root, sys.executable
        )
    with pytest.raises(ValueError, match="finite JSON"):
        registered_runner_arguments(
            model["model_id"], dataset["dataset_id"], "consistency", {"q": float("nan")}, root
        )


def test_runner_change_after_submission_is_rejected(registered, tmp_path):
    root, model, dataset = registered
    arguments = registered_runner_arguments(model["model_id"], dataset["dataset_id"], "consistency", {}, root)
    set_runner(model["model_id"], {"argv": [sys.executable, "-m", "other"], "cwd": str(tmp_path)}, root)
    with pytest.raises(CatalogError, match="runner changed"):
        launch(
            root,
            model=model["model_id"],
            dataset=dataset["dataset_id"],
            metric="consistency",
            expected_runner_sha256=arguments[-1],
        )


def test_failed_slurm_submission_retains_uncertain_receipt(registered, tmp_path, monkeypatch):
    root, model, dataset = registered
    arguments = registered_runner_arguments(model["model_id"], dataset["dataset_id"], "consistency", {}, root)
    monkeypatch.setattr("protocatalog.jobs.current_slurm_node", lambda: "node1")

    def fake_run(args, **kwargs):
        if args[0] == "sbatch":
            raise subprocess.TimeoutExpired(args, 30)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr("protocatalog.jobs.subprocess.run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        submit_registered_runner_job(
            model["model_id"], dataset["dataset_id"], "consistency", {}, tmp_path, root, sys.executable
        )
    assert json.loads(submission_path(root, arguments).read_text())["status"] == "submission_error"
