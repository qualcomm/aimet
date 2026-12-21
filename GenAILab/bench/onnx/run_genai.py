# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""GenAI experiment runner (onnx)"""

import contextlib
from typing import TYPE_CHECKING, TypeAlias
import warnings
import torch
import gc
import os
from pathlib import Path

import aimet_onnx
import aimet_onnx.quantsim
from aimet_onnx.quantsim import load_encodings_to_sim
from aimet_onnx.llm_topology import analyze_llm_topology
from aimet_onnx.llm_topology.topology import ACTIVE_NORM_MODEL_TYPES

from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.qai_hub_lm.models.utils.layer_cache import resolve_model_type
from GenAILab.bench.analysis import run_analysis
from GenAILab.bench.profiler import (
    ComponentRecipeStats,
    RecipeStepStats,
    write_stats_to_disk,
)
from GenAILab.bench.determinism import set_seed
from GenAILab.bench.eval_context import EvaluationContext
from GenAILab.bench.fp_cache import DiskBackedFPCache
from GenAILab.bench.metrics import DistanceMetric, run_metrics
from GenAILab.bench.model_cache import DiskBackedModelCache
from GenAILab.bench.recipe_cache import chain_model_identity
from GenAILab.bench.recipe_chain import (
    apply_pre_quantization_chain,
    apply_quantization_chain,
)
from GenAILab.bench.precision import float16, float32
from GenAILab.bench.utils.timing_utils import log_wall_clock
from GenAILab.qai_hub_lm.models.base import LLM, VLM
from GenAILab.bench import datasets, metrics  # noqa: F401 — triggers registration
from GenAILab.qai_hub_lm.backends import onnx as models  # noqa: F401 — triggers registration
from GenAILab.bench.onnx import quant_recipes  # noqa: F401 — triggers registration
from GenAILab.bench.onnx import analysis_passes  # noqa: F401 — triggers registration
from GenAILab.qai_hub_lm.backends.onnx.generator_utils import generator_factory
from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
    _remove_disabled_quantizers,
    quantize_embedding_weights,
)
from GenAILab.qai_hub_lm.transforms.exportable_moe import expert_predicates_on_cpu

if TYPE_CHECKING:
    from GenAILab.qai_hub_lm.models.base import SimCollection as _SimCollection

    SimCollection: TypeAlias = _SimCollection[aimet_onnx.QuantizationSimModel]

# Build every sim's ORT sessions to hold less GPU memory: LLM weights and activations
# are large, and ORT's default arena and memory-pattern settings over-allocate them.
aimet_onnx.quantsim._low_memory_ort_sessions = True


@contextlib.contextmanager
def _disable_onnx_quantizers(quantsim):
    """Temporarily disable all quantize ops on an ONNX quantsim."""
    ops = {name: op for name, op in quantsim.qc_quantize_op_dict.items() if op.enabled}
    for op in ops.values():
        op.enabled = False
    try:
        yield
    finally:
        for op in ops.values():
            op.enabled = True


# Recipes validated on bf16 models: float evaluation, calibration, SeqMSE, AdaScale
# and SpinQuant.
_BF16_SUPPORTED_RECIPES = {
    "RemoveQuantization",
    "Skip",
    "Calibration",
    "SeqMSE",
    "AdaScale",
    "SpinQuant",
}


def _check_bf16_supported(config):
    """Fail fast on bf16 configs the ONNX flow cannot run yet.

    A bf16 model is wrapped in a regular QuantizationSimModel, but only float
    evaluation, calibration, SeqMSE, AdaScale and SpinQuant are supported so far:
    other quantization recipes, pre-sim techniques, analysis passes and VLMs are
    rejected here rather than failing deep inside AIMET.
    """
    if not torch.cuda.is_available():
        raise ValueError(
            "dtype 'bfloat16' requires CUDA: ONNX Runtime's CPU execution "
            "provider has too few bfloat16 kernels to run the model."
        )
    if issubclass(config.model.model_cls, VLM):
        raise ValueError("dtype 'bfloat16' is not yet supported for ONNX VLMs.")
    unsupported = [
        step.name
        for step in (*config.recipe.pre_sim, *config.recipe.backbone)
        if step.name not in _BF16_SUPPORTED_RECIPES
    ]
    if unsupported:
        raise ValueError(
            f"dtype 'bfloat16' supports only the "
            f"{sorted(_BF16_SUPPORTED_RECIPES)} recipes so far; unsupported "
            f"recipe steps: {unsupported}."
        )
    if config.analysis is not None:
        raise ValueError("dtype 'bfloat16' does not support analysis passes yet.")
    if config.model.encodings is not None:
        raise ValueError("dtype 'bfloat16' cannot load precomputed encodings.")


def _can_fold_param_quantizers(config) -> bool:
    """Whether evaluation can run with param quantizers folded into the weights.

    Folding is permanent: it overwrites the float weights, so disabling a folded
    quantizer no longer changes anything and fp_mode() would silently run the
    quantized weights. Distance metrics compute their FP reference in fp_mode()
    (and persist it to the shared FP cache), and analysis passes toggle
    quantizers, so either rules folding out.
    """
    return (
        bool(config.metrics)
        and config.analysis is None
        and not any(issubclass(m.metric_cls, DistanceMetric) for m in config.metrics)
    )


def _sims_to_fold(sim_collection, backbone_steps, component_steps: dict) -> dict:
    """Sims whose param quantizers should be folded, keyed by component name.

    RemoveQuantization leaves a sim with nothing to fold, and folding would still
    calibrate its uninitialized param quantizers first, on a random dummy input
    that value-dependent graphs (e.g. the audio tower, whose token count comes
    from ``input_features_mask``) cannot run.
    """

    def removed_quant(steps) -> bool:
        return any(s.recipe_name == "RemoveQuantization" for s in steps)

    sims = {}
    if not removed_quant(backbone_steps):
        sims["backbone"] = sim_collection.backbone
    for name in sim_collection.present_components():
        if not removed_quant(component_steps.get(name, ())):
            sims[name] = sim_collection.component(name)
    return sims


def _fold_param_quantizers(sims: dict):
    """Fold each sim's param quantizers into its weights, in place.

    Each weight is then quantize-dequantized once here instead of on every
    forward pass, which dominates autoregressive decode on large models.
    """
    folded = []
    for name, sim in sims.items():
        try:
            sim.fold_param_quantizers()
        except NotImplementedError as e:
            # Raised before the sim is changed, e.g. for quantizers inside If
            # branches (torch.cond MoE experts), so the sim evaluates unfolded.
            print(f"Not folding {name} param quantizers: {e}")
        else:
            if sim._folded_param_quantizers:
                folded.append(name)
    if folded:
        print(
            f"Folded param quantizers into the weights of {', '.join(folded)} for "
            "faster evaluation (no distance metrics or analysis passes configured)."
        )


@contextlib.contextmanager
def _moe_eval_placement(backbone):
    """Evaluate with the backbone's MoE expert conditions on the CPU EP.

    Placement (see :func:`expert_predicates_on_cpu`): the same quantizer objects
    and encodings, computing the same values, so fp_mode() and anything else
    that toggles quantizers inside behave as without it, and it needs no gate. A
    no-op for models without predicated experts.
    """
    with expert_predicates_on_cpu(backbone) as moved:
        if moved:
            print(
                f"Running {len(moved)} MoE expert-condition nodes on the CPU "
                "execution provider for faster evaluation."
            )
        yield


def run_experiment(
    doc: dict,
    *,
    model_cache: DiskBackedModelCache,
    fp_cache: DiskBackedFPCache,
    recipe_cache,
    export_dir,
    results_dir,
):
    set_seed(42)

    config = YAMLConfigParser.parse_document(doc, export_base_dir=export_dir)
    print(config)

    eval_ctx = EvaluationContext(fp_cache=fp_cache, model_config=config.model)

    model_cls = config.model.model_cls
    context_length = config.model.context_length
    sequence_length = config.model.sequence_length
    model_id = config.model.model_id
    model_type = config.model.model_type
    model_dtype = config.model.dtype
    image_size = config.model.image_size
    audio_frames = config.model.audio_frames
    precomputed_encodings = config.model.encodings
    model_identity = chain_model_identity(
        model_id,
        context_length,
        sequence_length,
        image_size,
        audio_frames,
        precomputed_encodings,
    )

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

    dtype_name = model_dtype or "float32"
    if dtype_name not in ("float32", "float16", "bfloat16"):
        raise ValueError(
            f"Unsupported model dtype {dtype_name!r}; expected 'float32', "
            "'float16' or 'bfloat16'."
        )
    if dtype_name == "bfloat16":
        _check_bf16_supported(config)
    model_kwargs["dtype"] = getattr(torch, dtype_name)

    if config.eval_in_onnx:
        warnings.warn("eval_in_onnx is ignored for ONNX GenAI tests.")

    precision = config.precision
    run_group = config.run_group

    # Pre-sim techniques (e.g. SpinQuant) modify the float ONNX graph before the
    # sim is built. The parser splits them into a flat pre_sim tuple; export the
    # raw model(s), apply the pre-sim chain, then build the sim on the updated graph.

    gc.collect()
    torch.cuda.empty_cache()

    entry = model_cls.instantiate_float_model(
        model_id,
        context_length,
        sequence_length,
        model_cache=model_cache,
        image_size=image_size,
        audio_frames=audio_frames,
        **model_kwargs,
    )

    # Analyze the decoder-stack structure ONCE, here: on the float model, before
    # any pre-sim rotation and before the sim is built. A topology describes the
    # model, not the sim, so every technique that needs it (SpinQuant, AdaScale)
    # is handed this one object rather than re-deriving its own. It stays a local
    # threaded through the two chains, so nothing has to own or cache it.
    #
    # Note this analysis requires every node to be named. A sim would have filled
    # in missing names, but a raw export has not been through that, so a graph
    # from an exporter that leaves nodes unnamed raises here with a clear message
    # instead of failing opaquely later.
    #
    # analyze_llm_topology takes a VLM's top-level model_type when it analyzes
    # it by active norms, else the text config's (its name tables are keyed on
    # that), so a composite model like Qwen3-ASR resolves to its decoder.
    with log_wall_clock("Detected LLM topology", model_id):
        topology = analyze_llm_topology(
            entry.backbone, resolve_model_type(entry.config, ACTIVE_NORM_MODEL_TYPES)
        )

    # Apply the pre-sim chain generically (name -> registered
    # PreQuantizationTechnique -> apply(float_model, **flags)); the onnx float
    # model is the exported ``entry`` bundle (backbone/visual/embedding), which
    # the technique unpacks. Each pre-sim technique rotates the whole model once.
    # ``pre_sim_profilers`` maps technique -> profiler for re-attachment below.
    pre_sim_profilers = apply_pre_quantization_chain(
        config.recipe.pre_sim,
        entry,
        profiler_kwargs=config.profiler.gpu_meter_kwargs,
        profiler_capture_intermediate_data=config.profiler.capture_intermediate_data,
        topology=topology,
    )

    # Includes configure_llm. A sim builds its ORT session on first use, so the session
    # build is counted here only if creating the sims uses it.
    with log_wall_clock("Created quantsim", model_id):
        sim_collection: SimCollection = model_cls.instantiate_quantsim(
            entry,
            topology=topology,
            precision=precision,
            image_size=image_size,
            audio_frames=audio_frames,
            **model_kwargs,
        )

    tokenizer = model_cls.instantiate_tokenizer(model_id)
    generator = generator_factory(
        sim_collection,
        model_cls.get_generator_cls(),
        tokenizer,
        sequence_length,
        context_length,
        # Keyed off the live sim rather than `issubclass(model_cls, VLM)`: an
        # audio-only model is also a VLM subclass but has no visual hooks.
        visual_output_names=model_cls.get_visual_output_names()
        if issubclass(model_cls, VLM) and sim_collection.has("visual")
        else None,
        image_size=image_size,
        audio_frames=audio_frames,
        **model_kwargs,
    )

    if precomputed_encodings is not None:
        backbone_encodings = os.path.join(
            precomputed_encodings,
            "backbone",
            f"model_sl{sl_tag}_cl{context_length}.encodings",
        )
        if os.path.exists(backbone_encodings):
            print(f"Loading precomputed backbone encodings from {backbone_encodings}.")
            load_encodings_to_sim(
                sim_collection.backbone,
                backbone_encodings,
                strict=False,
                allow_overwrite=False,
                disable_missing_quantizers=False,
            )
        else:
            warnings.warn(
                f"Precomputed backbone encodings not found  at {backbone_encodings}. Proceeding without loading."
            )

        # Each modality encoder's encodings live under its own component dir,
        # written by the matching per-component export block below.
        for _component in sim_collection.present_components():
            component_encodings = os.path.join(
                precomputed_encodings, _component, "model.encodings"
            )
            if os.path.exists(component_encodings):
                print(
                    f"Loading precomputed {_component} encodings from {component_encodings}."
                )
                load_encodings_to_sim(
                    sim_collection.component(_component),
                    component_encodings,
                    strict=False,
                    allow_overwrite=False,
                    disable_missing_quantizers=False,
                )
            else:
                warnings.warn(
                    f"Precomputed {_component} encodings not found  at {component_encodings}. Proceeding without loading."
                )

    # Disable every modality encoder's quantizers during backbone recipes so the
    # encoders run in FP mode (their quantizers aren't calibrated yet).
    encoder_ctx = contextlib.ExitStack()
    for _component in sim_collection.present_components():
        encoder_ctx.enter_context(
            _disable_onnx_quantizers(sim_collection.component(_component))
        )
    with encoder_ctx:
        backbone_steps = apply_quantization_chain(
            config.recipe.backbone,
            sim_collection.backbone,
            generator,
            tokenizer,
            context_length,
            image_size,
            config.profiler.gpu_meter_kwargs,
            config.profiler.capture_intermediate_data,
            framework="onnx",
            model_id=model_id,
            precision=precision,
            model_kwargs=model_kwargs,
            component="backbone",
            recipe_cache=recipe_cache,
            adaptations=config.model.adaptations,
            pre_sim=config.recipe.pre_sim,
            audio_frames=audio_frames,
            model_identity=model_identity,
            topology=topology,
        )

    # One chain per modality encoder. Each runs with the backbone's quantizers
    # disabled and the generator rewired to yield that component's encoder
    # inputs from prefill().
    #
    # No ``topology`` here on purpose: the analysis describes the decoder stack in
    # the backbone graph, and an encoder is a different graph whose tensor names it
    # does not name. Leaving it None means a decoder-stack technique in a component
    # chain falls back to its own internal discovery rather than silently
    # optimizing against boundaries from the wrong graph.
    component_steps: dict[str, list] = {}
    for _component in sim_collection.present_components():
        _chain = config.recipe.component(_component)
        if _chain is None:
            continue
        backbone_ctx = _disable_onnx_quantizers(sim_collection.backbone)
        with backbone_ctx, generator.component_quantization_mode(_component):
            component_steps[_component] = apply_quantization_chain(
                _chain,
                sim_collection.component(_component),
                generator,
                tokenizer,
                context_length,
                image_size,
                config.profiler.gpu_meter_kwargs,
                config.profiler.capture_intermediate_data,
                framework="onnx",
                model_id=model_id,
                precision=precision,
                model_kwargs=model_kwargs,
                component=_component,
                recipe_cache=recipe_cache,
                adaptations=config.model.adaptations,
                pre_sim=config.recipe.pre_sim,
                audio_frames=audio_frames,
                model_identity=model_identity,
            )

    # Finalize embedding quantization after recipes have had a chance to
    # transform the weights (e.g. SpinQuant rotation).
    # Skip if RemoveQuantization was applied to the backbone — the
    # embedding should stay in FP to match.
    backbone_removed_quant = any(
        s.recipe_name == "RemoveQuantization" for s in backbone_steps
    )
    if (
        sim_collection.embedding is not None
        and precision.embedding not in (float16, float32)
        and not backbone_removed_quant
    ):
        quantize_embedding_weights(sim_collection.embedding, precision.embedding.bits)

    gc.collect()
    torch.cuda.empty_cache()

    export_dir = config.export
    if export_dir:
        sim_collection.config.save_pretrained(export_dir)
        tokenizer.save_pretrained(export_dir)

        os.mkdir(os.path.join(export_dir, "backbone"))
        sim_collection.backbone.export(
            os.path.join(export_dir, "backbone"),
            f"model_sl{sl_tag}_cl{context_length}",
            export_model=True,
        )

        # One export dir per modality encoder, named after the component.
        for _component in sim_collection.present_components():
            assert issubclass(model_cls, VLM)
            os.mkdir(os.path.join(export_dir, _component))
            sim_collection.component(_component).export(
                os.path.join(export_dir, _component),
                "model",
                export_model=True,
            )

        if sim_collection.embedding is not None:
            torch.save(
                sim_collection.embedding.state_dict(),
                os.path.join(export_dir, "embedding.pth"),
            )

    # After every recipe chain and export; nothing later re-enables a quantizer.
    _remove_disabled_quantizers(sim_collection.backbone)
    for _component in sim_collection.present_components():
        _remove_disabled_quantizers(sim_collection.component(_component))

    # After export, so the exported model still carries the unfolded weights.
    if _can_fold_param_quantizers(config):
        _fold_param_quantizers(
            _sims_to_fold(sim_collection, backbone_steps, component_steps)
        )

    results_folder = Path(results_dir)
    results_folder.mkdir(parents=True, exist_ok=True)
    precision_dict = precision.to_dict()

    with _moe_eval_placement(sim_collection.backbone):
        evaluation_results = run_metrics(
            config.metrics,
            generator,
            tokenizer,
            context_length,
            eval_ctx,
            image_size=image_size,
            audio_frames=audio_frames,
            gpu_meter_kwargs=config.profiler.gpu_meter_kwargs,
            capture_intermediate_data=config.profiler.capture_intermediate_data,
        )

    # Runs after the metrics above: they are the baseline, and they warm the FP
    # cache that the pass may only read.
    analysis_result = None
    if config.analysis is not None:
        analysis_result = run_analysis(
            config,
            sim_collection=sim_collection,
            generator=generator,
            tokenizer=tokenizer,
            fp_cache=fp_cache,
            results_dir=results_folder,
            precision=precision_dict,
            recipe_chain="+".join(step.recipe_name for step in backbone_steps),
        )

    # Snapshot of the authored model section for the report, derived from the
    # parsed config (not the instantiation kwargs) so fields like ``adaptations``
    # are always recorded. ONNX resolves an unset dtype to float32.
    report_modifiers = config.model.report_modifiers(dtype=dtype_name)

    # Re-attach pre-sim steps (e.g. SpinQuant) as synthetic leading steps so the
    # recorded recipe reflects the pre-sim rotations. A single pre-sim pass
    # rotates the whole model, so the same markers are prepended to the backbone
    # and to every modality component's recipe.
    pre_markers = [
        RecipeStepStats(
            recipe_name=step.name,
            recipe_kwargs=step.recipe_kwargs,
            dataset_name="",
            dataset_kwargs={},
            profiler=pre_sim_profilers.get(step.name),
        )
        for step in config.recipe.pre_sim
    ]
    backbone_steps = [*pre_markers, *backbone_steps]
    component_steps = {
        name: [*pre_markers, *steps] for name, steps in component_steps.items() if steps
    }

    components = {
        "backbone": ComponentRecipeStats(steps=backbone_steps),
    }
    for _component, _steps in component_steps.items():
        components[_component] = ComponentRecipeStats(steps=_steps)

    write_stats_to_disk(
        output_folder=str(results_folder),
        filename="profiling_data",
        model_type=model_type,
        model_id=model_id,
        model_modifiers=report_modifiers,
        components=components,
        accuracy_results=evaluation_results,
        export_location=export_dir,
        precision=precision_dict,
        run_group=run_group,
        analysis=analysis_result,
    )

    if export_dir:
        write_stats_to_disk(
            output_folder=export_dir,
            filename="profiling_data",
            model_type=model_type,
            model_id=model_id,
            model_modifiers=report_modifiers,
            components=components,
            accuracy_results=evaluation_results,
            precision=precision_dict,
            run_group=run_group,
            analysis=analysis_result,
        )
