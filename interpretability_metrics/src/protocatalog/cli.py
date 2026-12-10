"""Query, validate, and derive reports from the metric measurement catalog."""

import argparse
import json
import sys
import uuid
from pathlib import Path

from protocatalog import (
    CatalogError,
    load_measurement,
    read_result,
    resolve_catalog_root,
    validate_result,
)


def configured_catalog_root(checkout=None):
    """Resolve the environment/.env setting without exposing a CLI root override."""
    return resolve_catalog_root(checkout=checkout)


def _load_record(bundle):
    return validate_result(read_result(bundle / "result.json"))


def _get_path(value, path):
    current = value
    for component in path.split("."):
        if isinstance(current, dict):
            current = current.get(component)
        else:
            return None
    return current


def _quantile(record):
    protocol = record.get("protocol", {})
    if isinstance(protocol, dict) and "quantile" in protocol:
        return protocol["quantile"]
    return record.get("parameters", {}).get("quantile")


def _checkpoint_terms(record):
    model = record.get("model", {})
    parts = [model.get("name"), model.get("inputs", {})]
    return " ".join(str(value) for value in parts if value is not None).lower()


def _matches(record, *, metric=None, dataset=None, quantile=None, statuses=None, checkpoint=None, variants=()):
    if metric and record.get("metric") != metric:
        return False
    if dataset and _get_path(record, "dataset.name") != dataset:
        return False
    if statuses and record.get("status") not in statuses:
        return False
    if quantile is not None:
        current = _quantile(record)
        try:
            if current is None or float(current) != float(quantile):
                return False
        except (TypeError, ValueError):
            return False
    if checkpoint and checkpoint.lower() not in _checkpoint_terms(record):
        return False
    for expression in variants:
        if "=" not in expression:
            raise CatalogError(f"Variant filter must be dotted.path=value: {expression!r}")
        key, expected = expression.split("=", 1)
        actual = _get_path(record, key)
        if actual is None:
            actual = _get_path(record, "parameters." + key)
        if str(actual).lower() != expected.lower():
            return False
    return True


def find_records(
    root=None,
    *,
    all_status=False,
    statuses=None,
    metric=None,
    dataset=None,
    quantile=None,
    checkpoint=None,
    variants=(),
):
    """Read and filter only result.json files; do not open table/checkpoint payloads."""
    root = Path(root) if root is not None else configured_catalog_root()
    measurements = root / "measurements"
    if not measurements.is_dir():
        return []
    selected_statuses = set(statuses or ())
    if not all_status and selected_statuses - {"complete"}:
        raise CatalogError("Selecting running or failed records requires --all-status")
    if not all_status and not selected_statuses:
        selected_statuses.add("complete")
    records = []
    for bundle in sorted(measurements.iterdir(), key=lambda path: path.name):
        if not bundle.is_dir() or not (bundle / "result.json").is_file():
            continue
        try:
            record = _load_record(bundle)
        except CatalogError as error:
            print(f"warning: skipping {bundle.name}: {error}", file=sys.stderr)
            continue
        if _matches(
            record,
            metric=metric,
            dataset=dataset,
            quantile=quantile,
            statuses=selected_statuses,
            checkpoint=checkpoint,
            variants=variants,
        ):
            records.append(record)
    return records


def find_measurement(root, measurement_id):
    root = Path(root)
    measurement_id = str(measurement_id)
    if measurement_id in ("", ".", "..") or Path(measurement_id).name != measurement_id:
        raise CatalogError(f"Invalid measurement ID: {measurement_id!r}")
    bundle = root / "measurements" / measurement_id
    if not bundle.is_dir():
        matches = (
            [
                path
                for path in (root / "measurements").iterdir()
                if path.is_dir() and read_result(path / "result.json").get("measurement_id") == measurement_id
            ]
            if (root / "measurements").is_dir()
            else []
        )
        if len(matches) != 1:
            raise CatalogError(f"Measurement ID not found or ambiguous: {measurement_id}")
        bundle = matches[0]
    record = _load_record(bundle)
    return bundle, record


def archive_measurement(root, measurement_id):
    """Move a finished bundle out of the active catalog without changing its contents."""
    root = Path(root)
    measurement_id = str(measurement_id)
    if measurement_id in ("", ".", "..") or Path(measurement_id).name != measurement_id:
        raise CatalogError(f"Invalid measurement ID: {measurement_id!r}")
    bundle = root / "measurements" / measurement_id
    if bundle.is_symlink() or not bundle.is_dir():
        raise CatalogError(f"Measurement bundle is missing or is a symlink: {measurement_id}")
    record = _load_record(bundle)
    if record["measurement_id"] != measurement_id:
        raise CatalogError("Measurement ID does not match the bundle directory.")
    if record["status"] == "running":
        raise CatalogError("Running measurements cannot be archived.")
    archive = root / "archived_measurements"
    if archive.is_symlink():
        raise CatalogError("The measurement archive must not be a symlink.")
    archive.mkdir(exist_ok=True)
    slot = archive / str(uuid.uuid4())
    slot.mkdir()
    destination = slot / measurement_id
    try:
        bundle.rename(destination)
    except OSError:
        slot.rmdir()
        raise
    return destination


def archive_measurements(root, measurement_ids):
    """Archive each selected bundle, reporting failures without losing successful moves."""
    archived, errors = [], []
    for measurement_id in dict.fromkeys(measurement_ids):
        try:
            archived.append(archive_measurement(root, measurement_id))
        except (CatalogError, OSError) as error:
            errors.append((measurement_id, str(error)))
    return archived, errors


def validate_measurement(bundle):
    """Validate metadata, artifact integrity and observation counts; return the verdict."""
    try:
        return {"measurement_id": load_measurement(bundle)["measurement_id"], "status": "valid"}
    except CatalogError as error:
        return {"measurement_id": Path(bundle).name, "status": "invalid", "error": str(error)}


def _filter_arguments(parser):
    parser.add_argument("--all-status", action="store_true", help="Include running, failed, and complete records.")
    parser.add_argument("--status", action="append", choices=("running", "complete", "failed"))
    parser.add_argument("--metric")
    parser.add_argument("--dataset")
    parser.add_argument("--quantile")
    parser.add_argument("--checkpoint", help="Substring of model label, checkpoint path, or SHA-256.")
    parser.add_argument("--variant", action="append", default=[], metavar="DOTTED.PATH=VALUE")


def _command_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List metadata (default: complete measurements only).")
    _filter_arguments(listing)
    validate = commands.add_parser("validate", help="Validate selected metadata and canonical artifacts.")
    validate.add_argument("measurement_ids", nargs="*")
    validate.add_argument("--all-status", action="store_true")
    backfill = commands.add_parser(
        "backfill-part-summaries", help="Create missing/stale image-support summaries for complete consistency runs."
    )
    backfill.add_argument("measurement_ids", nargs="*")
    _filter_arguments(backfill)
    backfill.set_defaults(metric="consistency")
    commands.add_parser("architectures", help="Print source-defined architecture JSON schemas.")
    commands.add_parser("list-models", help="List registered checkpoint metadata.")
    register = commands.add_parser("register-model", help="Register one checkpoint; reject duplicate names or hashes.")
    register.add_argument("--name", required=True)
    register.add_argument("--architecture", required=True)
    register.add_argument("--schema-version", type=int, default=1)
    register.add_argument("--config", type=Path, required=True, help="Architecture configuration JSON file.")
    register.add_argument("--dataset", required=True)
    register.add_argument("--seed", type=int)
    register.add_argument("--tags", default="{}", help="JSON object of universal string tags.")
    register.add_argument("--checkpoint", required=True)
    register.add_argument("--runner", help="Runner configuration JSON file (argv and cwd).")
    relocate = commands.add_parser("relocate-model", help="Update a location only if checkpoint contents match.")
    relocate.add_argument("model")
    relocate.add_argument("checkpoint")
    set_runner = commands.add_parser("set-runner", help="Attach a consumer command to a registered model.")
    set_runner.add_argument("model")
    set_runner.add_argument("runner", type=Path, help="Runner configuration JSON file (argv and cwd).")
    commands.add_parser("list-datasets", help="List registered dataset installations.")
    dataset = commands.add_parser("register-dataset", help="Register one versioned dataset installation.")
    dataset.add_argument("--name", required=True)
    dataset.add_argument("--version", required=True)
    dataset.add_argument("--adapter", required=True)
    dataset.add_argument("--path", required=True)
    dataset.add_argument("--manifest")
    dataset.add_argument("--tags", default="{}")
    launch = commands.add_parser("launch", help="Run a registered model consumer locally.")
    launch.add_argument("--model", required=True)
    launch.add_argument("--dataset", required=True, help="Dataset ID or name/version.")
    launch.add_argument("--metric", required=True)
    launch.add_argument("--parameters", default="{}", help="JSON object of consumer run parameters.")
    launch.add_argument("--timeout", type=float)
    launch.add_argument("--runner-sha256", help="Reject execution if the registered runner has changed.")
    return parser


def _filters(args):
    return {
        "all_status": args.all_status,
        "statuses": args.status,
        "metric": args.metric,
        "dataset": args.dataset,
        "quantile": args.quantile,
        "checkpoint": args.checkpoint,
        "variants": args.variant,
    }


def main(argv=None):
    parser = _command_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "architectures":
            from protocatalog.architectures import ARCHITECTURES

            print(
                json.dumps(
                    {
                        f"{name}/{version}": schema.model_json_schema()
                        for (name, version), schema in ARCHITECTURES.items()
                    },
                    indent=2,
                )
            )
            return 0
        root = configured_catalog_root()
        if args.command in ("list-models", "register-model", "relocate-model", "set-runner"):
            from protocatalog.models import (
                list_models,
                register_model,
                relocate_model,
                set_runner,
            )

            if args.command == "list-models":
                result = list_models(root)
            elif args.command == "register-model":
                result = register_model(
                    root=root,
                    name=args.name,
                    architecture=args.architecture,
                    schema_version=args.schema_version,
                    config=read_result(args.config),
                    dataset=args.dataset,
                    seed=args.seed,
                    tags=json.loads(args.tags),
                    checkpoint=args.checkpoint,
                    runner=read_result(args.runner) if args.runner else None,
                )
            elif args.command == "relocate-model":
                result = relocate_model(args.model, args.checkpoint, root)
            else:
                result = set_runner(args.model, read_result(args.runner), root)
            print(json.dumps(result, indent=2))
            return 0
        if args.command in ("list-datasets", "register-dataset"):
            from protocatalog.datasets import list_datasets, register_dataset

            result = (list_datasets(root) if args.command == "list-datasets" else
                      register_dataset(root=root, name=args.name, version=args.version, adapter=args.adapter,
                                       path=args.path, manifest=args.manifest, tags=json.loads(args.tags)))
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "launch":
            from protocatalog.runner import launch

            bundle = launch(
                root,
                model=args.model,
                dataset=args.dataset,
                metric=args.metric,
                parameters=json.loads(args.parameters),
                timeout=args.timeout,
                expected_runner_sha256=args.runner_sha256,
            )
            print(json.dumps({"bundle": str(bundle)}))
            return 0
        if args.command == "list":
            records = find_records(root, **_filters(args))
            print(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "validate":
            selected = (
                [find_measurement(root, measurement_id)[0] for measurement_id in args.measurement_ids]
                if args.measurement_ids
                else [
                    root / "measurements" / record["measurement_id"]
                    for record in find_records(root, all_status=args.all_status)
                ]
            )
            diagnostics = [validate_measurement(bundle) for bundle in selected]
            print(json.dumps(diagnostics, indent=2, ensure_ascii=False))
            return 0 if all(item["status"] == "valid" for item in diagnostics) else 1
        if args.command == "backfill-part-summaries":
            from protocatalog.part_summary import backfill_part_summary

            selected = (
                [find_measurement(root, measurement_id) for measurement_id in args.measurement_ids]
                if args.measurement_ids
                else [
                    find_measurement(root, record["measurement_id"]) for record in find_records(root, **_filters(args))
                ]
            )
            diagnostics = []
            for bundle, record in selected:
                item = {"measurement_id": record["measurement_id"]}
                try:
                    item["status"] = backfill_part_summary(bundle)
                except (CatalogError, OSError, ValueError) as error:
                    item.update(status="error", error=str(error))
                diagnostics.append(item)
            print(json.dumps(diagnostics, indent=2, ensure_ascii=False))
            return 1 if any(item["status"] == "error" for item in diagnostics) else 0
    except (CatalogError, OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
