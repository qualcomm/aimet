# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for lowering a GenAILab recipe to an AI Hub quantize job.

No job is ever submitted: ``submit_quantize_job`` is mocked everywhere it is
reached, so these tests need no hub credentials and touch no network.
"""

import zipfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import pytest
import qai_hub as hub
import torch

from GenAILab.bench.model_cache import ModelCacheEntry
from GenAILab.bench.onnx import quant_recipes, run_hub
from GenAILab.bench.precision import (
    Granularity,
    PrecisionConfig,
    WeightPrecision,
    float16,
    int4,
    int8,
    int16,
)
from GenAILab.bench.yaml_config_parser import ModelConfig, ResolvedStep
from GenAILab.qai_hub_lm.models.base import LLM, VLM
from GenAILab.qai_hub_lm.schema.recipe import (
    PRE_SIM_TECHNIQUES,
    AdaScaleSpec,
    CalibrationSpec,
    SeqMSESpec,
    SpinQuantSpec,
)


def _float_model() -> onnx.ModelProto:
    """A one-node graph whose initializer is big enough to go to external data."""
    weight = onnx.numpy_helper.from_array(np.zeros(512, dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["y"])],
        "g",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [512])],
        [weight],
    )
    return onnx.helper.make_model(graph)


class _FakeLLM(LLM):
    """Model class that exports the graph above instead of a real LLM."""

    #: The entry handed to the runner, so a test can see what it did with it.
    last_entry = None

    @classmethod
    def instantiate_float_model(cls, *args, **kwargs) -> ModelCacheEntry:
        cls.last_entry = ModelCacheEntry(backbone=_float_model(), config=MagicMock())
        return cls.last_entry

    @staticmethod
    def instantiate_tokenizer(model_id):
        return MagicMock()

    @staticmethod
    def get_generator_cls():
        return MagicMock()


class _FakeVLM(VLM):
    pass


class _FakeDataset:
    pass


def _step(name, dataset_cls=None, **recipe_kwargs) -> ResolvedStep:
    """A resolved recipe step bound to the real technique of that name."""
    return ResolvedStep(
        name=name,
        technique_cls=getattr(quant_recipes, name),
        recipe_kwargs=recipe_kwargs,
        dataset_cls=dataset_cls,
        dataset_kwargs={},
    )


def _config(
    *steps,
    model_cls=_FakeLLM,
    analysis=None,
    encodings=None,
    dtype=None,
    precision=None,
):
    """The fields of a parsed config that the hub runner reads."""
    return SimpleNamespace(
        model=ModelConfig(
            model_cls=model_cls,
            model_id="org/model",
            model_type="llama",
            context_length=128,
            sequence_length=128,
            adaptations=[],
            encodings=encodings,
            dtype=dtype,
        ),
        analysis=analysis,
        precision=precision or PrecisionConfig(),
        recipe=SimpleNamespace(
            pre_sim=tuple(s for s in steps if s.name in PRE_SIM_TECHNIQUES),
            backbone=tuple(s for s in steps if s.name not in PRE_SIM_TECHNIQUES),
        ),
        metrics=(),
        export=None,
        profiler=SimpleNamespace(gpu_meter_kwargs={}, capture_intermediate_data=False),
        run_group=None,
    )


class TestCheckSupported:
    def test_accepts_a_lowerable_recipe(self):
        run_hub._check_supported(
            _config(
                _step("SpinQuant", enable_r1=True),
                _step("AdaScale", num_batches=2),
                _step("Calibration"),
            )
        )

    @pytest.mark.parametrize(
        "config_kwargs, match",
        [
            (dict(model_cls=_FakeVLM), "single-component LLMs only"),
            (dict(analysis=object()), "Analysis passes"),
            (dict(encodings="encodings.json"), "Precomputed encodings"),
            (dict(dtype="bfloat16"), "do not accept bfloat16"),
            (dict(precision=PrecisionConfig(embedding=int8)), "embedding precision"),
        ],
    )
    def test_rejects_an_unsupported_model(self, config_kwargs, match):
        with pytest.raises(ValueError, match=match):
            run_hub._check_supported(_config(_step("Calibration"), **config_kwargs))

    @pytest.mark.parametrize(
        "steps, match",
        [
            ((_step("Clip"),), r"unsupported recipe steps: \['Clip'\]"),
            (
                (_step("Calibration"), _step("Calibration")),
                r"repeated: \['Calibration'\]",
            ),
            (
                (_step("SeqMSE"), _step("AdaScale"), _step("Calibration")),
                "does not support SeqMSE and AdaScale together",
            ),
        ],
    )
    def test_rejects_an_unsupported_recipe(self, steps, match):
        with pytest.raises(ValueError, match=match):
            run_hub._check_supported(_config(*steps))

    def test_rejects_a_kwarg_with_no_lowering(self):
        """A spec field left out of the table stops the job rather than being dropped.

        No such field exists today -- the specs forbid extra keys, so the kwarg
        here cannot come from YAML and the step is built directly. It stands for
        a knob added to a spec whose lowering was not written.
        """
        with pytest.raises(
            ValueError, match=r"AdaScale kwargs \['warm_start'\] have no AI Hub"
        ):
            run_hub._check_supported(
                _config(_step("AdaScale", warm_start=True), _step("Calibration"))
            )

    @pytest.mark.parametrize(
        "name, spec_cls",
        [
            ("SpinQuant", SpinQuantSpec),
            ("Calibration", CalibrationSpec),
            ("SeqMSE", SeqMSESpec),
            ("AdaScale", AdaScaleSpec),
        ],
    )
    def test_every_schema_kwarg_is_accounted_for(self, name, spec_cls):
        """A kwarg added to a spec has to be lowered here, or the recipe is rejected.

        ``register_recipe`` already ties each spec to its ``apply()`` signature,
        so pinning the table to the spec keeps all three in step.
        """
        assert set(run_hub._MAPPED_KWARGS[name]) == set(spec_cls.model_fields) - {
            "name",
            "dataset",
        }


class TestTypeMapping:
    @pytest.mark.parametrize(
        "weight, expected",
        [
            (WeightPrecision(qtype=int4), hub.LlmQuantizationType.INT4),
            (WeightPrecision(qtype=int8), hub.LlmQuantizationType.INT8),
            (WeightPrecision(qtype=int16), hub.LlmQuantizationType.INT16),
            (
                WeightPrecision(
                    qtype=int4, granularity=Granularity.LPBQ, block_size=64
                ),
                hub.LlmQuantizationType.INT4_LPBQ64,
            ),
        ],
    )
    def test_weight_precision(self, weight, expected):
        assert run_hub._hub_weight_type(weight, "blocks") == expected

    @pytest.mark.parametrize(
        "weight",
        [
            WeightPrecision(qtype=int8, granularity=Granularity.LPBQ, block_size=64),
            WeightPrecision(qtype=int4, granularity=Granularity.LPBQ, block_size=32),
            WeightPrecision(qtype=float16),
        ],
    )
    def test_unmappable_weight_precision(self, weight):
        with pytest.raises(ValueError, match="no AI Hub equivalent"):
            run_hub._hub_weight_type(weight, "lm_head")

    @pytest.mark.parametrize(
        "qt, expected",
        [
            (int4, hub.QuantizeDtype.INT4),
            (int8, hub.QuantizeDtype.INT8),
            (int16, hub.QuantizeDtype.INT16),
        ],
    )
    def test_quantize_dtype(self, qt, expected):
        assert run_hub._hub_quantize_dtype(qt, "activations") == expected

    def test_unmappable_quantize_dtype(self):
        with pytest.raises(ValueError, match="no AI Hub equivalent"):
            run_hub._hub_quantize_dtype(float16, "activations")


class TestConfigureLLMPass:
    @pytest.mark.parametrize(
        "section, expected",
        [
            (
                None,
                (
                    hub.LlmQuantizationType.INT8,
                    hub.LlmQuantizationType.INT4,
                    hub.LlmQuantizationType.INT8,
                ),
            ),
            (
                {"blocks": {"qtype": "int4", "granularity": "LPBQ", "block_size": 64}},
                (
                    hub.LlmQuantizationType.INT8,
                    hub.LlmQuantizationType.INT4_LPBQ64,
                    hub.LlmQuantizationType.INT8,
                ),
            ),
            (
                {
                    "blocks": {"qtype": "int8"},
                    "lm_head": {"qtype": "int16"},
                    "kv_cache": 16,
                },
                (
                    hub.LlmQuantizationType.INT16,
                    hub.LlmQuantizationType.INT8,
                    hub.LlmQuantizationType.INT16,
                ),
            ),
        ],
    )
    def test_precision_section_becomes_one_pass(self, section, expected):
        pass_config = run_hub._configure_llm_pass(PrecisionConfig.from_dict(section))
        assert (
            pass_config.kv_cache_type,
            pass_config.backbone_weight_type,
            pass_config.lm_head_weight_type,
        ) == expected

    def test_unmappable_kv_cache(self):
        with pytest.raises(ValueError, match="kv_cache"):
            run_hub._configure_llm_pass(PrecisionConfig(kv_cache=float16))


class TestStepKwargs:
    @pytest.mark.parametrize(
        "step, name, expected",
        [
            (_step("SpinQuant"), "enable_r1", True),
            (_step("SpinQuant", enable_r1=False), "enable_r1", False),
            (_step("AdaScale"), "num_iterations", 64),
            (_step("AdaScale", num_iterations=3), "num_iterations", 3),
            (_step("AdaScale"), "early_stopping", None),
        ],
    )
    def test_unset_kwargs_come_from_the_technique(self, step, name, expected):
        assert run_hub._step_kwarg(step, name) == expected

    @pytest.mark.parametrize(
        "step, expected",
        [
            (_step("Calibration"), 20),
            (_step("Calibration", num_iterations=5), 5),
            (_step("SeqMSE"), 20),
            (_step("SeqMSE", num_iterations=7), 7),
            (_step("AdaScale"), 32),
            (_step("AdaScale", num_batches=4, num_iterations=64), 4),
        ],
    )
    def test_dataset_size(self, step, expected):
        assert run_hub._dataset_size(step) == expected


class TestHubPass:
    def test_spinquant_sends_every_rotation_flag(self):
        """Unset flags are sent explicitly, so hub's defaults never decide them."""
        lowered = run_hub._hub_pass(_step("SpinQuant", enable_r2=True), None)
        assert (lowered.enable_r1, lowered.enable_r2, lowered.enable_r3) == (
            True,
            True,
            False,
        )

    def test_seqmse_takes_the_prefilled_dataset(self):
        dataset = {"input_ids": [np.zeros((1, 4), dtype=np.int64)]}
        assert run_hub._hub_pass(_step("SeqMSE"), dataset).dataset is dataset

    def test_adascale_takes_the_dataset_and_its_iterations(self):
        dataset = {"input_ids": [np.zeros((1, 4), dtype=np.int64)]}
        lowered = run_hub._hub_pass(_step("AdaScale", num_iterations=8), dataset)
        assert lowered.dataset is dataset
        assert lowered.num_iterations == 8

    def test_adascale_early_stopping_is_rejected(self):
        with pytest.raises(ValueError, match="early_stopping"):
            run_hub._hub_pass(_step("AdaScale", early_stopping=True), None)

    def test_calibration_lowers_to_no_pass(self):
        assert run_hub._hub_pass(_step("Calibration"), {"input_ids": []}) is None


class TestDatasetEntries:
    def test_samples_become_per_input_lists(self):
        inputs = [
            {"input_ids": 1, "position_ids": 2},
            {"input_ids": 3, "position_ids": 4},
        ]
        assert run_hub._dataset_entries(inputs) == {
            "input_ids": [1, 3],
            "position_ids": [2, 4],
        }


class TestFloatInterface:
    @pytest.mark.parametrize(
        "elem_type, expected",
        [
            (onnx.TensorProto.FLOAT, torch.float32),
            (onnx.TensorProto.FLOAT16, torch.float16),
        ],
    )
    def test_dtype_is_read_off_the_graph(self, elem_type, expected):
        """Asking for the dtype must not build a session for an unrun graph."""
        model = _float_model()
        model.graph.input.append(
            onnx.helper.make_tensor_value_info("x", elem_type, [1])
        )
        float_model = run_hub._FloatModel(model)

        assert run_hub._FloatInterface(float_model, MagicMock()).dtype == expected
        assert float_model._session is None


class TestWriteForUpload:
    def test_writes_the_graph_beside_its_external_data(self, tmp_path):
        directory = run_hub._write_for_upload(_float_model(), tmp_path / "float_model")
        assert sorted(path.name for path in directory.iterdir()) == [
            "model.onnx",
            "model.onnx.data",
        ]

    def test_moves_the_tensors_out_of_the_model(self, tmp_path):
        model = _float_model()
        run_hub._write_for_upload(model, tmp_path / "float_model")
        assert model.graph.initializer[0].data_location == onnx.TensorProto.EXTERNAL


class TestDownloadedOnnxPath:
    def test_bare_onnx_file(self, tmp_path):
        path = tmp_path / "model.onnx"
        path.touch()
        assert run_hub._downloaded_onnx_path(str(path)) == path

    def test_directory_holding_external_data(self, tmp_path):
        (tmp_path / "model.onnx").touch()
        (tmp_path / "model.onnx.data").touch()
        assert run_hub._downloaded_onnx_path(str(tmp_path)) == tmp_path / "model.onnx"

    def test_zip_is_extracted_in_place(self, tmp_path):
        archive = tmp_path / "model.zip"
        with zipfile.ZipFile(archive, "w") as contents:
            contents.writestr("backbone/model.onnx", "")
            contents.writestr("backbone/model.onnx.data", "")

        found = run_hub._downloaded_onnx_path(str(archive))

        assert found == tmp_path / "model" / "backbone" / "model.onnx"
        assert not archive.exists()

    def test_ambiguous_directory(self, tmp_path):
        (tmp_path / "first.onnx").touch()
        (tmp_path / "second.onnx").touch()
        with pytest.raises(RuntimeError, match="exactly one .onnx file"):
            run_hub._downloaded_onnx_path(str(tmp_path))


def _prefilled(model, generator, dataloader, size):
    """Stand in for _prefill_inputs: *size* samples of one input."""
    return [{"input_ids": np.zeros((1, 4), dtype=np.int64)} for _ in range(size)]


def _submit(config, tmp_path) -> MagicMock:
    """Run the hub runner over *config* and return the mocked submit call.

    Everything outside the lowering is replaced: the export, the pre-fill, the
    job itself, and the evaluation of the model it would have produced.
    """
    job = MagicMock()
    job.wait.return_value = SimpleNamespace(success=True)
    job.get_target_model.return_value.download.return_value = str(
        tmp_path / "quantized.onnx"
    )
    with (
        patch.object(run_hub.YAMLConfigParser, "parse_document", return_value=config),
        patch.object(run_hub.hub, "submit_quantize_job", return_value=job) as submitted,
        patch.object(run_hub, "load_step_dataset"),
        patch.object(run_hub, "_prefill_inputs", side_effect=_prefilled),
        patch.object(run_hub, "_build_eval_sim"),
        patch.object(run_hub, "generator_factory"),
        patch.object(run_hub, "run_metrics", return_value={}),
        patch.object(run_hub, "write_stats_to_disk"),
    ):
        run_hub.run_experiment(
            {},
            model_cache=MagicMock(),
            fp_cache=MagicMock(),
            recipe_cache=None,
            export_dir=str(tmp_path),
            results_dir=str(tmp_path / "results"),
        )
    submitted.assert_called_once()
    return submitted


class TestRunExperiment:
    def test_recipe_becomes_the_passes_of_one_job(self, tmp_path):
        config = _config(
            _step("SpinQuant", enable_r1=True),
            _step("AdaScale", dataset_cls=_FakeDataset, num_batches=2),
            _step("Calibration", dataset_cls=_FakeDataset, num_iterations=2),
        )

        kwargs = _submit(config, tmp_path).call_args.kwargs

        assert [type(p) for p in kwargs["passes"]] == [
            hub.SpinQuant,
            hub.ConfigureLLM,
            hub.AdaScale,
        ]
        assert kwargs["options"] == "--model_type llama"
        assert kwargs["weights_dtype"] == hub.QuantizeDtype.INT4
        assert kwargs["activations_dtype"] == hub.QuantizeDtype.INT16

    def test_steps_sharing_a_dataset_spec_share_one_upload(self, tmp_path):
        """Hub only treats a pass dataset as the calibration data by identity."""
        config = _config(
            _step("AdaScale", dataset_cls=_FakeDataset, num_batches=2),
            _step("Calibration", dataset_cls=_FakeDataset, num_iterations=2),
        )

        kwargs = _submit(config, tmp_path).call_args.kwargs

        assert kwargs["calibration_data"] is kwargs["passes"][-1].dataset

    def test_differing_dataset_sizes_are_prefilled_apart(self, tmp_path):
        config = _config(
            _step("AdaScale", dataset_cls=_FakeDataset, num_batches=3),
            _step("Calibration", dataset_cls=_FakeDataset, num_iterations=2),
        )

        kwargs = _submit(config, tmp_path).call_args.kwargs

        assert len(kwargs["calibration_data"]["input_ids"]) == 2
        assert len(kwargs["passes"][-1].dataset["input_ids"]) == 3

    def test_float_graph_is_dropped_once_the_job_holds_it(self, tmp_path):
        config = _config(
            _step("Calibration", dataset_cls=_FakeDataset, num_iterations=2)
        )

        _submit(config, tmp_path)

        assert _FakeLLM.last_entry.backbone is None
