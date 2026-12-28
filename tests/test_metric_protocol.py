import os
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
from pydantic import ValidationError

from segmentation.analysis.metrics import consistency, imprecise_activations, stability
from segmentation.analysis.metrics.protocol import (
    ConsistencyRunSpec,
    ImpreciseActivationsRunSpec,
    StabilityRunSpec,
)
from segmentation.data.pascal_parts import left_right_part_groups


class MetricRunSpecTests(unittest.TestCase):
    def test_hydra_data_type_is_translated_for_all_metric_specs(self):
        cases = (
            (consistency, "run_consistency", ConsistencyRunSpec),
            (stability, "run_stability", StabilityRunSpec),
            (imprecise_activations, "run_imprecise_activations", ImpreciseActivationsRunSpec),
        )
        for module, name, spec_type in cases:
            with self.subTest(metric=name):
                config = OmegaConf.create({"model": "chosen", "data_type": "cityscapes"})
                with patch.object(module, name) as runner:
                    module._run_config(config)
                self.assertIsInstance(runner.call_args.args[0], spec_type)
                self.assertEqual(runner.call_args.args[0].dataset_kind, "cityscapes")
                config.dataset_kind = "pascal"
                with self.assertRaisesRegex(ValueError, "Use data_type"):
                    module._run_config(config)

    def test_raw_checkpoint_arguments_are_rejected(self):
        for input_type in (ConsistencyRunSpec, StabilityRunSpec, ImpreciseActivationsRunSpec):
            with self.assertRaises(ValidationError):
                input_type(model="registered", dataset_kind="pascal", checkpoint="/raw.pth")

    def test_imprecise_activations_input_excludes_part_parameters(self):
        run = ImpreciseActivationsRunSpec(model="model", dataset_kind="pascal")
        self.assertFalse(hasattr(run, "quantile"))
        with self.assertRaises(ValidationError):
            ImpreciseActivationsRunSpec(model="model", dataset_kind="pascal", quantile=0.9)
        protocol = run.to_protocol(
            semantic_id_to_evaluation_id={0: 1},
            evaluation_class_id_to_label={"1": "__background__"},
        )
        self.assertEqual(protocol["metric"], "imprecise_activations")
        self.assertEqual(protocol["classes"]["background_evaluation_class_id"], 1)
        self.assertNotIn("parts", protocol)

    def test_consistency_defaults_and_protocol_settings(self):
        run = ConsistencyRunSpec(
            model="model",
            dataset_kind="pascal",
        )

        self.assertEqual(run.quantile, 0.8)
        self.assertEqual(run.threshold, 0.8)
        self.assertFalse(run.official_parts_only)
        self.assertFalse(run.require_semantic_match)
        self.assertFalse(run.exclude_background_centroid)
        self.assertFalse(run.merge_left_right_parts)
        protocol = run.to_protocol(
            semantic_id_to_evaluation_id={1: 2},
            evaluation_class_id_to_label={"2": "cat"},
            valid_part_ids=[9, 3],
            observation_columns=["part_0", "part_3"],
            excluded_evaluation_class_ids=[1, 5, 10, 12, 19],
        )
        self.assertEqual(
            protocol,
            {
                "metric": "consistency",
                "quantile": 0.8,
                "quantile_scope": "class",
                "parts": {
                    "valid_part_ids": [9, 3],
                    "official_parts_only": False,
                    "require_semantic_match": False,
                    "exclude_background_centroid": False,
                    "merge_left_right_parts": False,
                },
                "classes": {
                    "semantic_id_to_evaluation_id": {1: 2},
                    "evaluation_class_id_to_label": {"2": "cat"},
                    "background_evaluation_class_id": 1,
                    "excluded_evaluation_class_ids": [1, 5, 10, 12, 19],
                },
                "consistency": {
                    "threshold": 0.8,
                    "aggregation": "unweighted mean over class/prototype rows",
                },
                "observation_columns": ["part_0", "part_3"],
            },
        )

    def test_consistency_requires_explicit_excluded_class_ids(self):
        run = ConsistencyRunSpec(
            model="model",
            dataset_kind="pascal",
        )

        with self.assertRaises(TypeError):
            run.to_protocol(
                semantic_id_to_evaluation_id={1: 2},
                evaluation_class_id_to_label={"2": "cat"},
                valid_part_ids=[9, 3],
                observation_columns=["part_0", "part_3"],
            )

    def test_stability_defaults_and_protocol_settings(self):
        run = StabilityRunSpec(
            model="model",
            dataset_kind="cityscapes",
        )

        self.assertEqual(run.quantile, 0.8)
        self.assertEqual(run.std_dev, 0.2)
        self.assertEqual(run.seed, 0)
        self.assertFalse(run.official_parts_only)
        self.assertFalse(run.require_semantic_match)
        self.assertFalse(run.exclude_background_centroid)
        self.assertFalse(run.merge_left_right_parts)
        protocol = run.to_protocol(
            semantic_id_to_evaluation_id={7: 4},
            evaluation_class_id_to_label={"4": "car"},
            valid_part_ids=[5, 2],
            observation_columns=["part_0", "noisy_part_0"],
        )
        self.assertEqual(protocol["metric"], "stability")
        self.assertEqual(protocol["quantile"], 0.8)
        self.assertEqual(protocol["quantile_scope"], "class")
        self.assertEqual(protocol["parts"]["valid_part_ids"], [5, 2])
        self.assertFalse(protocol["parts"]["merge_left_right_parts"])
        self.assertEqual(protocol["classes"]["background_evaluation_class_id"], None)
        self.assertNotIn("excluded_evaluation_class_ids", protocol["classes"])
        self.assertEqual(
            protocol["stability"],
            {
                "standard_deviation": 0.2,
                "seed": 0,
                "aggregation": ("unweighted mean of exact all-part equality per paired " "sample/class/prototype row"),
            },
        )
        self.assertEqual(protocol["observation_columns"], ["part_0", "noisy_part_0"])

    def test_models_reject_unknown_keys(self):
        for model in (ConsistencyRunSpec, StabilityRunSpec):
            with self.subTest(model=model.__name__):
                with self.assertRaises(ValidationError):
                    model(
                        model="model",
                        dataset_kind="cityscapes",
                        unexpected=True,
                    )

    def test_models_reject_dataset_incompatible_flags(self):
        common = {
            "model": "model",
        }
        for model in (ConsistencyRunSpec, StabilityRunSpec):
            with self.subTest(model=model.__name__, flag="official_parts_only"):
                with self.assertRaises(ValidationError):
                    model(
                        **common,
                        dataset_kind="pascal",
                        official_parts_only=True,
                    )
            with self.subTest(model=model.__name__, flag="require_semantic_match"):
                with self.assertRaises(ValidationError):
                    model(
                        **common,
                        dataset_kind="cityscapes",
                        require_semantic_match=True,
                    )
            with self.subTest(model=model.__name__, flag="merge_left_right_parts"):
                with self.assertRaises(ValidationError):
                    model(
                        **common,
                        dataset_kind="cityscapes",
                        merge_left_right_parts=True,
                    )

    def test_merged_part_groups_are_recorded_in_protocol(self):
        run = ConsistencyRunSpec(
            model="model",
            dataset_kind="pascal",
            merge_left_right_parts=True,
        )
        protocol = run.to_protocol(
            semantic_id_to_evaluation_id={1: 2},
            evaluation_class_id_to_label={"2": "person"},
            valid_part_ids=[1, 2],
            observation_columns=["part_0", "part_1"],
            excluded_evaluation_class_ids=[],
            left_right_part_groups=left_right_part_groups(),
        )

        self.assertTrue(protocol["parts"]["merge_left_right_parts"])
        self.assertEqual(
            protocol["parts"]["left_right_part_groups"]["person"][3],
            {
                "canonical_part_id": 13,
                "source_part_ids": [13, 16],
                "source_labels": ["llarm", "rlarm"],
            },
        )
        with self.assertRaisesRegex(ValueError, "canonical group definitions"):
            run.to_protocol(
                semantic_id_to_evaluation_id={1: 2},
                evaluation_class_id_to_label={"2": "person"},
                valid_part_ids=[1, 2],
                observation_columns=["part_0", "part_1"],
                excluded_evaluation_class_ids=[],
            )

    def test_protocol_excludes_operational_model_and_checkpoint_values(self):
        run = ConsistencyRunSpec(
            model="private-model-name",
            dataset_kind="cityscapes",
            grouping_model="private-group",
        )

        protocol = run.to_protocol(
            semantic_id_to_evaluation_id={1: 2},
            evaluation_class_id_to_label={"2": "car"},
            valid_part_ids=[4, 1],
            observation_columns=["part_1"],
            excluded_evaluation_class_ids=[],
        )

        self.assertEqual(protocol["parts"]["valid_part_ids"], [4, 1])
        self.assertFalse(protocol["parts"]["merge_left_right_parts"])
        self.assertEqual(protocol["classes"]["excluded_evaluation_class_ids"], [])
        serialized = repr(protocol)
        for operational_value in (
            "private-model-name",
            "/models/private/checkpoint.pth",
            "private-group",
            "/models/private/group.pth",
        ):
            self.assertNotIn(operational_value, serialized)
        self.assertEqual(
            set(protocol),
            {"metric", "quantile", "quantile_scope", "parts", "classes", "consistency", "observation_columns"},
        )


if __name__ == "__main__":
    unittest.main()
