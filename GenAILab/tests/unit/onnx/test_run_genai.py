# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for what run_genai does to the sims before ONNX evaluation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from GenAILab.bench.metrics import MMLU, PPL, MMLUKLDivergence, Prompts
from GenAILab.bench.onnx.run_genai import (
    _can_fold_param_quantizers,
    _fold_param_quantizers,
    _moe_eval_placement,
    _sims_to_fold,
)
from GenAILab.bench.yaml_config_parser import ResolvedMetric
from GenAILab.tests.unit.onnx.test_generator_utils import _tiny_sim


def _config(*metric_classes, analysis=None):
    metrics = tuple(
        ResolvedMetric(name=c.__name__, metric_cls=c) for c in metric_classes
    )
    return SimpleNamespace(metrics=metrics, analysis=analysis)


class TestCanFoldParamQuantizers:
    def test_folds_without_distance_metrics_or_analysis(self):
        assert _can_fold_param_quantizers(_config(PPL, MMLU, Prompts))

    def test_distance_metric_prevents_folding(self):
        """A distance metric runs fp_mode, which folding would silently break."""
        assert not _can_fold_param_quantizers(_config(PPL, MMLUKLDivergence))

    def test_analysis_prevents_folding(self):
        assert not _can_fold_param_quantizers(_config(PPL, analysis=MagicMock()))

    def test_no_metrics_skips_folding(self):
        """Nothing is evaluated, so folding would only cost time."""
        assert not _can_fold_param_quantizers(_config())


def _steps(*recipe_names):
    return [SimpleNamespace(recipe_name=name) for name in recipe_names]


def _sim_collection(*components):
    sims = {name: MagicMock(name=name) for name in components}
    return SimpleNamespace(
        backbone=MagicMock(name="backbone"),
        present_components=lambda: list(sims),
        component=sims.__getitem__,
    )


class TestSimsToFold:
    def test_quantized_sims_are_folded(self):
        sims = _sim_collection("audio")
        assert _sims_to_fold(
            sims, _steps("Calibration"), {"audio": _steps("Calibration")}
        ) == {"backbone": sims.backbone, "audio": sims.component("audio")}

    def test_remove_quantization_skips_every_sim(self):
        """An all-float run folds nothing, so the audio tower is never run on the
        random dummy input it cannot take (its token count comes from the mask)."""
        sims = _sim_collection("audio")
        assert not _sims_to_fold(
            sims,
            _steps("RemoveQuantization"),
            {"audio": _steps("RemoveQuantization")},
        )

    def test_remove_quantization_on_component_only(self):
        sims = _sim_collection("audio")
        assert _sims_to_fold(
            sims, _steps("Calibration"), {"audio": _steps("RemoveQuantization")}
        ) == {"backbone": sims.backbone}

    def test_component_without_steps_is_folded(self):
        sims = _sim_collection("visual")
        assert _sims_to_fold(sims, _steps("Calibration"), {}) == {
            "backbone": sims.backbone,
            "visual": sims.component("visual"),
        }


class TestFoldParamQuantizers:
    def test_folds_every_sim_without_changing_outputs(self, capsys):
        backbone, visual = _tiny_sim(), _tiny_sim()
        x = {"x": np.random.randn(1, 8).astype(np.float32)}
        expected = backbone.session.run(None, x)[0]

        _fold_param_quantizers({"backbone": backbone, "visual": visual})

        assert backbone._folded_param_quantizers
        assert visual._folded_param_quantizers
        np.testing.assert_allclose(
            backbone.session.run(None, x)[0], expected, atol=1e-6
        )
        assert "Folded param quantizers into the weights of backbone, visual" in (
            capsys.readouterr().out
        )

    def test_unsupported_sim_is_left_unfolded(self, capsys):
        """A sim that cannot fold is reported and skipped; the others still fold."""
        backbone, visual = _tiny_sim(), MagicMock()
        visual.fold_param_quantizers.side_effect = NotImplementedError("If branches")

        _fold_param_quantizers({"backbone": backbone, "visual": visual})

        assert backbone._folded_param_quantizers
        out = capsys.readouterr().out
        assert "Not folding visual param quantizers: If branches" in out
        assert "Folded param quantizers into the weights of backbone " in out

    def test_sim_with_nothing_to_fold_is_not_reported(self, capsys):
        backbone = _tiny_sim()
        for quantizer in backbone.qc_quantize_op_dict.values():
            quantizer.enabled = False

        _fold_param_quantizers({"backbone": backbone})

        assert "Folded" not in capsys.readouterr().out

    def test_other_errors_propagate(self):
        sim = MagicMock()
        sim.fold_param_quantizers.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            _fold_param_quantizers({"backbone": sim})


class TestMoEEvalPlacement:
    """Evaluation runs with the MoE expert conditions on the CPU EP."""

    def test_moved_inside_and_restored_after(self, tmp_path):
        pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")
        from GenAILab.tests.unit.onnx.test_expert_predicates_on_cpu import (
            _calibrated_sim,
            _tagged,
        )

        sim = _calibrated_sim(tmp_path)
        x = {"x": np.random.default_rng(0).standard_normal((7, 32)).astype(np.float32)}
        expected = sim.session.run(None, x)[0]
        with _moe_eval_placement(sim):
            assert _tagged(sim)
            np.testing.assert_array_equal(sim.session.run(None, x)[0], expected)
        assert not _tagged(sim)

    def test_no_op_without_moe(self):
        sim = _tiny_sim()
        session = sim.session
        with _moe_eval_placement(sim):
            assert sim.session is session
        assert sim.session is session

    def test_wraps_run_metrics(self):
        """run_metrics runs inside the placement; the analysis passes do not."""
        import ast
        import inspect

        from GenAILab.bench.onnx import run_genai

        tree = ast.parse(inspect.getsource(run_genai.run_experiment))
        wrapped = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Call)
                and getattr(item.context_expr.func, "id", None) == "_moe_eval_placement"
                for item in node.items
            )
        ]
        assert len(wrapped) == 1
        calls = {
            node.func.id
            for node in ast.walk(wrapped[0])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "run_metrics" in calls
        assert "run_analysis" not in calls
