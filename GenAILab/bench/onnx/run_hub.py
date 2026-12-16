# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""GenAI experiment runner (onnx) that quantizes through an AI Hub quantize job.

Same config vocabulary as :mod:`GenAILab.bench.onnx.run_genai`, but the recipe is
lowered to AI Hub quantize passes and run server-side: this process only exports
the float graph, pre-fills the datasets the passes need, and evaluates the QDQ
model the job produces.
"""

import contextlib
import gc
import inspect
import tempfile
import zipfile
from pathlib import Path

import onnx
import qai_hub as hub
import torch
from onnxruntime.quantization.onnx_quantizer import ONNXModel

import aimet_onnx.quantsim
from aimet_onnx.quantsim import QuantizationSimModel
from aimet_onnx.utils import OrtInferenceSession

from GenAILab.bench.determinism import set_seed
from GenAILab.bench.eval_context import EvaluationContext
from GenAILab.bench.fp_cache import DiskBackedFPCache
from GenAILab.bench.metrics import run_metrics
from GenAILab.bench.model_cache import DiskBackedModelCache
from GenAILab.bench.onnx.quant_recipes import _prefill_inputs
from GenAILab.bench.precision import (
    Granularity,
    WeightPrecision,
    float16,
    int4,
    int8,
    int16,
)
from GenAILab.bench.profiler import (
    ComponentRecipeStats,
    RecipeStepStats,
    write_stats_to_disk,
)
from GenAILab.bench.recipe_chain import load_step_dataset
from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.bench import datasets, metrics  # noqa: F401 — triggers registration
from GenAILab.qai_hub_lm.backends import onnx as models  # noqa: F401 — triggers registration
from GenAILab.bench.onnx import quant_recipes  # noqa: F401 — triggers registration
from GenAILab.qai_hub_lm.backends.onnx.generator_utils import generator_factory
from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
    _disable_float_quantizers,
    get_ort_providers,
)
from GenAILab.qai_hub_lm.backends.onnx.torch_onnx_interface import (
    TorchONNXInterface,
    _float_dtype_from_graph,
)
from GenAILab.qai_hub_lm.models.base import SimCollection, VLM

aimet_onnx.quantsim._low_memory_ort_sessions = True

# The recipe steps that have a hub equivalent, and for each the kwargs that are
# lowered into the job. A kwarg absent here cannot be expressed on hub, so a
# recipe setting it is rejected rather than quantized without it.
_MAPPED_KWARGS = {
    "SpinQuant": ("enable_r1", "enable_r2", "enable_r3"),
    # No pass of its own: its dataset is the job's calibration_data, sized by
    # num_iterations.
    "Calibration": ("num_iterations",),
    "SeqMSE": ("num_iterations",),
    # num_batches sizes hub.AdaScale's dataset; num_iterations is passed through;
    # early_stopping is only accepted switched off.
    "AdaScale": ("num_batches", "num_iterations", "early_stopping"),
}

# Weight precisions representable as a hub weight quantization type.
_HUB_WEIGHT_TYPES = {
    (int4, Granularity.PCQ, None): hub.LlmQuantizationType.INT4,
    (int8, Granularity.PCQ, None): hub.LlmQuantizationType.INT8,
    (int16, Granularity.PCQ, None): hub.LlmQuantizationType.INT16,
    (int4, Granularity.LPBQ, 64): hub.LlmQuantizationType.INT4_LPBQ64,
}

_HUB_ACTIVATION_TYPES = {
    int4: hub.LlmQuantizationType.INT4,
    int8: hub.LlmQuantizationType.INT8,
    int16: hub.LlmQuantizationType.INT16,
}

_HUB_QUANTIZE_DTYPES = {
    int4: hub.QuantizeDtype.INT4,
    int8: hub.QuantizeDtype.INT8,
    int16: hub.QuantizeDtype.INT16,
}


class _FloatModel:
    """Stand-in for a :class:`QuantizationSimModel` holding an unquantized graph.

    Carries the two attributes the prefill path reads -- ``model`` for the graph
    and ``session`` for inference -- and builds the session only on first use, so
    a dataset whose prompts fit in a single sequence-length slice (no forward
    pass is needed to fill the KV cache) never creates one.
    """

    def __init__(self, model: onnx.ModelProto):
        self.model = ONNXModel(model)
        self._session = None

    @property
    def session(self) -> OrtInferenceSession:
        if self._session is None:
            print("Building a float ONNX session to pre-fill the KV cache.")
            self._session = OrtInferenceSession(
                self.model.model, providers=get_ort_providers(_eval_device())
            )
        return self._session


class _FloatInterface(TorchONNXInterface):
    """Interface over a :class:`_FloatModel`, reading its dtype off the graph.

    The base class reads the dtype off the session, which here would build one
    for a graph that may never be run.
    """

    @property
    def dtype(self) -> torch.dtype:
        return _float_dtype_from_graph(self.quantsim.model.model)


def _eval_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _check_supported(config):
    """Reject configs the hub quantize flow cannot express, naming the reason."""
    if issubclass(config.model.model_cls, VLM):
        raise ValueError(
            "Quantizing through AI Hub supports single-component LLMs only; "
            f"{config.model.model_cls.__name__} has modality encoders."
        )
    if config.analysis is not None:
        raise ValueError("Analysis passes run on a local sim and cannot run on AI Hub.")
    if config.model.encodings is not None:
        raise ValueError(
            "Precomputed encodings cannot be loaded into an AI Hub quantize job."
        )
    if config.model.dtype == "bfloat16":
        raise ValueError("AI Hub quantize jobs do not accept bfloat16 models.")
    if config.precision.embedding != int16:
        raise ValueError(
            "AI Hub quantize jobs quantize the embedding with the backbone; "
            "embedding precision other than int16 cannot be requested."
        )

    steps = (*config.recipe.pre_sim, *config.recipe.backbone)
    names = [step.name for step in steps]
    unsupported = [name for name in names if name not in _MAPPED_KWARGS]
    if unsupported:
        raise ValueError(
            f"AI Hub quantize passes cover {list(_MAPPED_KWARGS)}; unsupported "
            f"recipe steps: {unsupported}."
        )
    repeated = [name for name in _MAPPED_KWARGS if names.count(name) > 1]
    if repeated:
        raise ValueError(
            f"Each AI Hub pass may appear only once; repeated: {repeated}."
        )
    for step in steps:
        mappable = _MAPPED_KWARGS[step.name]
        unmapped = sorted(set(step.recipe_kwargs) - set(mappable))
        if unmapped:
            raise ValueError(
                f"{step.name} kwargs {unmapped} have no AI Hub equivalent; "
                f"AI Hub can express {list(mappable)}."
            )
    if "SeqMSE" in names and "AdaScale" in names:
        raise ValueError(
            "An AI Hub quantize job does not support SeqMSE and AdaScale together."
        )


def _hub_weight_type(weight: WeightPrecision, field: str):
    """The hub quantization type naming a weight precision."""
    key = (weight.qtype, weight.granularity, weight.block_size)
    if key not in _HUB_WEIGHT_TYPES:
        raise ValueError(
            f"precision.{field} ({weight.to_dict()}) has no AI Hub equivalent; "
            f"supported: {sorted(f'{q}/{g.value}/{b}' for q, g, b in _HUB_WEIGHT_TYPES)}."
        )
    return _HUB_WEIGHT_TYPES[key]


def _hub_quantize_dtype(qt, field: str):
    """The hub top-level quantize dtype naming a qtype."""
    if qt not in _HUB_QUANTIZE_DTYPES:
        raise ValueError(
            f"precision.{field} ({qt!r}) has no AI Hub equivalent; supported: "
            f"{sorted(str(q) for q in _HUB_QUANTIZE_DTYPES)}."
        )
    return _HUB_QUANTIZE_DTYPES[qt]


def _configure_llm_pass(precision):
    """Build the ``ConfigureLLM`` pass that reproduces the ``precision`` section."""
    kv_cache = precision.resolve_kv_cache_qtype()
    if kv_cache not in _HUB_ACTIVATION_TYPES:
        raise ValueError(
            f"precision.kv_cache ({kv_cache!r}) has no AI Hub equivalent; supported: "
            f"{sorted(str(q) for q in _HUB_ACTIVATION_TYPES)}."
        )
    return hub.ConfigureLLM(
        kv_cache_type=_HUB_ACTIVATION_TYPES[kv_cache],
        backbone_weight_type=_hub_weight_type(precision.blocks["default"], "blocks"),
        lm_head_weight_type=_hub_weight_type(precision.lm_head, "lm_head"),
    )


def _step_kwarg(step, name: str):
    """A step's kwarg, or the local technique's default where the recipe is silent.

    Every value sent to hub goes through here so an omitted knob means what it
    means locally. Hub's own defaults differ (it switches R1 on, for instance),
    and letting them apply would quantize a recipe differently than the local
    chain reading the same YAML.
    """
    if name in step.recipe_kwargs:
        return step.recipe_kwargs[name]
    return inspect.signature(step.technique_cls.apply).parameters[name].default


def _dataset_size(step) -> int:
    """How many pre-filled samples a step's dataset should hold.

    A hub pass takes its batch count from the size of the dataset it is given, so
    the local per-step knob becomes the number of samples uploaded.
    """
    return _step_kwarg(
        step, "num_batches" if step.name == "AdaScale" else "num_iterations"
    )


def _dataset_entries(inputs: list[dict]) -> dict[str, list]:
    """Transpose per-sample input dicts into hub's name -> list-of-arrays layout."""
    return {name: [sample[name] for sample in inputs] for name in inputs[0]}


def _prefill_step_datasets(
    steps,
    float_model,
    float_generator,
    tokenizer,
    context_length,
    model_id,
    *,
    image_size,
    audio_frames,
) -> dict[str, dict[str, list]]:
    """Pre-filled input samples for each step that asks for a dataset, by step name.

    Steps asking for the same spec and the same number of samples share one
    pre-fill, so they also share the resulting object: hub recognizes a pass
    dataset as the calibration data by identity, and uploads it only once.
    """
    prefilled = {}
    step_datasets = {}
    for step in steps:
        if step.dataset_cls is None:
            continue
        size = _dataset_size(step)
        key = (step.dataset_cls, tuple(sorted(step.dataset_kwargs.items())), size)
        if key not in prefilled:
            dataloader = load_step_dataset(
                step,
                float_generator,
                tokenizer,
                context_length,
                model_id,
                image_size=image_size,
                audio_frames=audio_frames,
            )
            prefilled[key] = _dataset_entries(
                _prefill_inputs(float_model, float_generator, dataloader, size)
            )
        step_datasets[step.name] = prefilled[key]
    return step_datasets


def _hub_pass(step, dataset):
    """The hub pass a recipe step lowers to, or ``None`` if it needs none."""
    if step.name == "SpinQuant":
        return hub.SpinQuant(
            **{flag: _step_kwarg(step, flag) for flag in _MAPPED_KWARGS["SpinQuant"]}
        )
    if step.name == "SeqMSE":
        return hub.SeqMSE(dataset=dataset)
    if step.name == "AdaScale":
        if _step_kwarg(step, "early_stopping"):
            raise ValueError("AdaScale early_stopping is not available on AI Hub.")
        return hub.AdaScale(
            dataset=dataset, num_iterations=_step_kwarg(step, "num_iterations")
        )
    # Calibration: its dataset is the job's calibration_data, not a pass argument.
    return None


def _write_for_upload(model: onnx.ModelProto, directory: Path) -> Path:
    """Write ``model`` into ``directory`` as the .onnx + external data pair hub takes.

    ``submit_quantize_job`` accepts a ModelProto, but saves it with a plain
    ``onnx.save``, which cannot represent an LLM past the 2 GB protobuf limit. Hub
    also accepts a directory holding the graph and its external data, which can.

    Writing the external data moves the tensors out of ``model``, leaving it empty.
    """
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.onnx"
    onnx.save_model(
        model,
        str(model_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=model_path.name + ".data",
    )
    return directory


def _downloaded_onnx_path(downloaded: str) -> Path:
    """Path of the .onnx file in a model downloaded from hub.

    A target model arrives either as a bare .onnx file or as a zip of a directory
    holding the graph plus its external data.
    """
    path = Path(downloaded)
    if path.suffix == ".zip":
        extracted = path.with_suffix("")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(extracted)
        path.unlink()
        path = extracted
    if path.is_dir():
        onnx_files = sorted(path.rglob("*.onnx"))
        if len(onnx_files) != 1:
            raise RuntimeError(
                f"Expected exactly one .onnx file under {path}, found {onnx_files}."
            )
        return onnx_files[0]
    return path


def _build_eval_sim(model_path: Path) -> QuantizationSimModel:
    """Build the sim used to evaluate a QDQ model downloaded from hub.

    Precision comes from the model: every quantizer is created float16 and then
    overwritten by the encoding its QDQ pair carries, so the ones still float16
    afterwards are the tensors the job left unquantized, and are disabled.
    """
    sim = QuantizationSimModel.from_onnx_qdq(
        onnx.load(model_path),
        param_type=float16,
        activation_type=float16,
        providers=get_ort_providers(_eval_device()),
    )
    _disable_float_quantizers(sim)
    return sim


def run_experiment(
    doc: dict,
    *,
    model_cache: DiskBackedModelCache,
    fp_cache: DiskBackedFPCache,
    recipe_cache,
    export_dir,
    results_dir,
):
    """Run one experiment, quantizing on AI Hub instead of in a local sim.

    ``recipe_cache`` is accepted for signature parity with
    :func:`GenAILab.bench.onnx.run_genai.run_experiment` and is unused: the hub
    job runs the whole chain in one step, so there are no intermediate sims to
    cache.
    """
    set_seed(42)

    config = YAMLConfigParser.parse_document(doc, export_base_dir=export_dir)
    _check_supported(config)

    model_cls = config.model.model_cls
    context_length = config.model.context_length
    sequence_length = config.model.sequence_length
    model_id = config.model.model_id
    model_type = config.model.model_type
    image_size = config.model.image_size
    audio_frames = config.model.audio_frames
    precision = config.precision

    sl_tag = (
        "dynamic"
        if isinstance(sequence_length, list) and len(sequence_length) > 1
        else str(
            max(sequence_length)
            if isinstance(sequence_length, list)
            else sequence_length
        )
    )

    model_kwargs = config.model.extra_kwargs.copy()
    dtype_name = config.model.dtype or "float32"
    if dtype_name not in ("float32", "float16"):
        raise ValueError(
            f"Unsupported model dtype {dtype_name!r}; expected 'float32' or 'float16'."
        )
    model_kwargs["dtype"] = getattr(torch, dtype_name)

    # Step 1: export the float graph. No sim and no session is built here.
    entry = model_cls.instantiate_float_model(
        model_id,
        context_length,
        sequence_length,
        model_cache=model_cache,
        image_size=image_size,
        audio_frames=audio_frames,
        **model_kwargs,
    )

    # Step 2: pre-fill each step's dataset against the float graph, with no sim
    # and no ORT session in play.
    tokenizer = model_cls.instantiate_tokenizer(model_id)
    float_model = _FloatModel(entry.backbone)
    float_generator = model_cls.get_generator_cls()(
        model=_FloatInterface(float_model, entry.config),
        tokenizer=tokenizer,
        sequence_length=sequence_length,
        context_length=context_length,
        **(entry.extras or {}),
        **model_kwargs,
    )

    steps = (*config.recipe.pre_sim, *config.recipe.backbone)
    step_datasets = _prefill_step_datasets(
        steps,
        float_model,
        float_generator,
        tokenizer,
        context_length,
        model_id,
        image_size=image_size,
        audio_frames=audio_frames,
    )

    del float_generator, float_model
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: lower the recipe to hub passes. ConfigureLLM carries the precision
    # section; the quantsim init types become the job's top-level dtypes. Hub
    # requires this order: SpinQuant, ConfigureLLM, then SeqMSE / AdaScale, which
    # the schema's pre-sim-prefix rule already puts the recipe in.
    def passes_for(recipe_steps):
        lowered = (
            _hub_pass(step, step_datasets.get(step.name)) for step in recipe_steps
        )
        return [hub_pass for hub_pass in lowered if hub_pass is not None]

    passes = [
        *passes_for(config.recipe.pre_sim),
        _configure_llm_pass(precision),
        *passes_for(config.recipe.backbone),
    ]

    # Step 4: submit, and block until the job finishes. The float graph is written
    # out only for the upload; hub holds its own copy once the job is scheduled.
    with tempfile.TemporaryDirectory() as upload_dir:
        job = hub.submit_quantize_job(
            _write_for_upload(entry.backbone, Path(upload_dir) / "float_model"),
            calibration_data=step_datasets["Calibration"],
            weights_dtype=_hub_quantize_dtype(
                precision.blocks["default"].qtype, "blocks"
            ),
            activations_dtype=_hub_quantize_dtype(precision.activations, "activations"),
            name=f"{model_id} {'+'.join(step.name for step in steps)}",
            options=f"--model_type {model_type}",
            passes=passes,
        )
    # Writing it for the upload emptied it, and hub holds its own copy from here on.
    entry.backbone = None
    status = job.wait()
    if not status.success:
        raise RuntimeError(f"AI Hub quantize job {job.job_id} failed: {status}")

    # Step 5: download the QDQ model and build an evaluation sim from it. It is
    # never re-saved: what hub produced is the exported artifact.
    if config.export:
        entry.config.save_pretrained(config.export)
        tokenizer.save_pretrained(config.export)
        quantized_dir = Path(config.export) / "backbone"
        quantized_dir.mkdir(parents=True, exist_ok=True)
        download_dir = contextlib.nullcontext(quantized_dir)
    else:
        download_dir = tempfile.TemporaryDirectory()
    with download_dir as quantized_dir:
        downloaded = job.get_target_model().download(
            str(Path(quantized_dir) / f"model_sl{sl_tag}_cl{context_length}")
        )
        sim = _build_eval_sim(_downloaded_onnx_path(downloaded))

    sim_collection = SimCollection(sim, config=entry.config, extras=entry.extras)
    generator = generator_factory(
        sim_collection,
        model_cls.get_generator_cls(),
        tokenizer,
        sequence_length,
        context_length,
        image_size=image_size,
        audio_frames=audio_frames,
        **model_kwargs,
    )

    results_folder = Path(results_dir)
    results_folder.mkdir(parents=True, exist_ok=True)
    precision_dict = precision.to_dict()

    evaluation_results = run_metrics(
        config.metrics,
        generator,
        tokenizer,
        context_length,
        EvaluationContext(fp_cache=fp_cache, model_config=config.model),
        image_size=image_size,
        audio_frames=audio_frames,
        gpu_meter_kwargs=config.profiler.gpu_meter_kwargs,
        capture_intermediate_data=config.profiler.capture_intermediate_data,
    )

    # One marker per lowered step: the work happened inside the job, so there is
    # no local profile to attach.
    components = {
        "backbone": ComponentRecipeStats(
            steps=[
                RecipeStepStats(
                    recipe_name=step.name,
                    recipe_kwargs=step.recipe_kwargs,
                    dataset_name=step.dataset_cls.__name__ if step.dataset_cls else "",
                    dataset_kwargs=step.dataset_kwargs,
                )
                for step in steps
            ]
        )
    }
    stats_kwargs = dict(
        filename="profiling_data",
        model_type=model_type,
        model_id=model_id,
        model_modifiers=config.model.report_modifiers(dtype=dtype_name),
        components=components,
        accuracy_results=evaluation_results,
        precision=precision_dict,
        run_group=config.run_group,
    )
    write_stats_to_disk(
        output_folder=str(results_folder),
        export_location=config.export,
        **stats_kwargs,
    )
    if config.export:
        write_stats_to_disk(output_folder=config.export, **stats_kwargs)
