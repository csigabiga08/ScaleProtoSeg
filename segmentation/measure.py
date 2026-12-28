"""ScaleProtoSeg consumer entry point for the portable metric engine."""

import argparse
import inspect
from importlib.metadata import version
from pathlib import Path

import torch
from protocatalog.datasets import find_dataset
from protometrics import engine, equivariance, metrics, part_activations
from protometrics.datasets import cityscapes_parts, pascal_parts
from protometrics.datasets.reference import CityscapesPartDataset, PascalPartDataset
from protometrics.engine import measure
from protometrics.metrics import MetricName
from protometrics.options import ExperimentalOptions

from find_nearest import to_normalized_tensor
from segmentation.analysis.metrics.helpers import EvaluationContext, proto_filter
from segmentation.analysis.metrics.protocol import (
    ConsistencyRunSpec,
    ImpreciseActivationsRunSpec,
    StabilityRunSpec,
)
from segmentation.catalog import sha256_file
from segmentation.catalog.output import MetricOutput
from segmentation.checkpoints import load_model_checkpoint
from segmentation.constants import PASCAL_FILTER_CLASS
from segmentation.data.pascal_parts import left_right_part_groups
from segmentation.model.measurement import aligned_activations
from settings import data_path


class ActivationAdapter:
    """Provide bounded batches of aligned model activations."""

    def __init__(self, model):
        self.model = model
        self.prototype_class_identity = model.prototype_class_identity

    def prototype_activations(self, image):
        return self.model.prototype_activations(image)

    def prototype_activation_batches(self, image, prototype_ids):
        distances = self.model.prototype_distances(image)
        for start in range(0, len(prototype_ids), 8):
            ids = prototype_ids[start : start + 8]
            yield ids, aligned_activations(distances[:, ids], image.shape[-2:], self.model.epsilon)


def run(run_input, metric, *, device=None, dataset_reference=None):
    """Run a registered model and write a catalog-compatible measurement."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    context = EvaluationContext.for_dataset(run_input.dataset_kind)
    labels = {key + 1: label for key, label in context.class_labels.items()}
    is_part_metric = metric != MetricName.IMPRECISE_ACTIVATIONS
    dataset_class, taxonomy = {
        "pascal": (PascalPartDataset, pascal_parts),
        "cityscapes": (CityscapesPartDataset, cityscapes_parts),
    }[run_input.dataset_kind]
    if is_part_metric:
        columns = [
            f"{prefix}part_{part}"
            for prefix in (("", "noisy_") if metric == MetricName.STABILITY else ("",))
            for part in range(context.max_parts + 1)
        ]
        kwargs = dict(
            semantic_id_to_evaluation_id=context.semantic_ids,
            evaluation_class_id_to_label={str(key): value for key, value in labels.items()},
            valid_part_ids=range(1, context.max_parts + 1),
            observation_columns=columns,
            left_right_part_groups=left_right_part_groups() if run_input.merge_left_right_parts else None,
        )
        if metric == MetricName.CONSISTENCY:
            kwargs["excluded_evaluation_class_ids"] = list(context.excluded_classes)
        protocol = run_input.to_protocol(**kwargs)
    else:
        protocol = run_input.to_protocol(
            semantic_id_to_evaluation_id=context.semantic_ids,
            evaluation_class_id_to_label={str(key): value for key, value in labels.items()},
        )
    protocol["implementation"] = {
        "distribution": "prototype-interpretability-metrics",
        "version": version("prototype-interpretability-metrics"),
        "protocol_version": 2,
        "activation": "log_similarity_torch",
        "alignment": "opencv_nearest",
    }
    parameters = run_input.model_dump(exclude={"model", "grouping_model", "dataset_kind"})
    if run_input.grouping_model is not None:
        parameters["grouping_model"] = run_input.grouping_model
    output = MetricOutput(
        metric,
        run_input.resolved_checkpoint_path,
        run_input.dataset_kind,
        model_name=run_input.model_name,
        training_phase=run_input.training_phase,
        protocol=protocol,
        group_checkpoint=run_input.resolved_group_checkpoint_path,
        model_ref=run_input.model,
        grouping_model_ref=run_input.grouping_model,
        **parameters,
    )
    try:
        if run_input.registration.get("runner"):
            execution = output.result.execution.model_dump()
            execution["runner"] = run_input.registration["runner"]
            output.update_metadata(execution=execution)
        model = load_model_checkpoint(run_input.resolved_checkpoint_path).to(device)
        model.eval()
        protocol["implementation"]["epsilon"] = float(model.epsilon)
        protocol["implementation"]["dataset_adapter"] = f"{dataset_class.__module__}.{dataset_class.__qualname__}"
        protocol["implementation"]["part_merging"] = (
            "centroid_presence_or" if getattr(run_input, "merge_left_right_parts", False) else "none"
        )
        protocol["implementation"]["source_sha256"] = {
            "engine": sha256_file(Path(engine.__file__))[0],
            "metric": sha256_file(Path(metrics.__file__))[0],
            "threshold": sha256_file(Path(equivariance.__file__))[0],
            "part_scoring": sha256_file(Path(part_activations.__file__))[0],
            "dataset_adapter": sha256_file(Path(inspect.getfile(dataset_class)))[0],
            "dataset_taxonomy": sha256_file(Path(taxonomy.__file__))[0],
            "model_activation": sha256_file(Path(inspect.getfile(aligned_activations)))[0],
        }
        output.update_metadata(protocol=protocol)
        selected = None
        if run_input.resolved_group_checkpoint_path:
            grouping = (
                model
                if run_input.resolved_group_checkpoint_path == run_input.resolved_checkpoint_path
                else load_model_checkpoint(run_input.resolved_group_checkpoint_path)
            )
            if not hasattr(grouping, "group_projection"):
                raise ValueError("The registered grouping model has no group projection")
            grouping.eval()
            selected = proto_filter(grouping)
        elif metric == MetricName.CONSISTENCY and hasattr(model, "group_projection"):
            output.register_input("group_checkpoint", run_input.resolved_checkpoint_path)
            selected = proto_filter(model)
        registration = find_dataset(dataset_reference, verify=True) if dataset_reference else None
        if registration and registration["adapter"] != run_input.dataset_kind:
            raise ValueError("Registered dataset adapter must match the model evaluation dataset")
        if registration:
            output.update_dataset_metadata(
                registration_id=registration["dataset_id"],
                version=registration["version"],
                adapter=registration["adapter"],
                root=registration["root"],
                manifest=registration["manifest"],
            )
        experimental = ExperimentalOptions(
            official_parts_only=getattr(run_input, "official_parts_only", True),
            require_semantic_match=getattr(run_input, "require_semantic_match", True),
            include_background_centroid=not getattr(run_input, "exclude_background_centroid", True),
        )
        dataset = dataset_class(
            registration["root"] if registration else data_path[run_input.dataset_kind],
            to_normalized_tensor,
            experimental=experimental,
            merge_left_right=getattr(run_input, "merge_left_right_parts", False),
        )
        metric_implementation = metrics.create_metric(
            metric,
            quantile=getattr(run_input, "quantile", 0.8),
            threshold=getattr(run_input, "threshold", 0.8),
            std_dev=getattr(run_input, "std_dev", 0.2),
            seed=getattr(run_input, "seed", 0),
            experimental=experimental,
        )
        result = measure(
            metric_implementation,
            ActivationAdapter(model),
            dataset,
            device=device,
            prototype_ids=selected,
            excluded_class_ids=(
                PASCAL_FILTER_CLASS if metric == MetricName.CONSISTENCY and run_input.dataset_kind == "pascal" else ()
            ),
        )
        output.set_candidates(dataset.sample_ids)
        output.set_selected_prototype_ids(result.selected_prototype_ids)
        output.update_model_metadata(runtime_class=type(model).__name__)
        for observation in result.observations:
            output.add_observation(**observation)
        output.finish(result.value, numerator=result.numerator, denominator=result.denominator)
        return output.path
    except Exception as error:
        output.fail(error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=[metric.value for metric in MetricName])
    parser.add_argument("--model", required=True)
    parser.add_argument("--grouping-model")
    parser.add_argument("--data-type", choices=("pascal", "cityscapes"), required=True)
    parser.add_argument("--device")
    parser.add_argument("--dataset", help="Registered dataset ID or name/version")
    parser.add_argument("--quantile", type=float, default=0.8)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--std-dev", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge-left-right-parts", action="store_true")
    args = parser.parse_args()
    common = dict(model=args.model, grouping_model=args.grouping_model, dataset_kind=args.data_type)
    if args.metric == MetricName.IMPRECISE_ACTIVATIONS:
        run_input = ImpreciseActivationsRunSpec(**common)
    else:
        common.update(
            quantile=args.quantile,
            official_parts_only=args.data_type == "cityscapes",
            require_semantic_match=args.data_type == "pascal",
            exclude_background_centroid=True,
            merge_left_right_parts=args.merge_left_right_parts,
        )
        run_input = (
            ConsistencyRunSpec(**common, threshold=args.threshold)
            if args.metric == MetricName.CONSISTENCY
            else StabilityRunSpec(**common, std_dev=args.std_dev, seed=args.seed)
        )
    print(run(run_input, args.metric, device=args.device, dataset_reference=args.dataset))


if __name__ == "__main__":
    main()
