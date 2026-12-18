# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""AdaScale implementation"""

import collections
import contextlib
import functools
from typing import Callable, Collection, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import torch
import tempfile
import gc
import warnings
import onnx_ir
import os
import time
import psutil

from aimet_onnx.common.utils import AimetLogger  # pylint: disable=import-error
from aimet_onnx.common.early_stopping import (  # pylint: disable=import-error
    _create_early_stopping,
)
from aimet_onnx.common.progress import progress_bar  # pylint: disable=import-error
from aimet_onnx.adascale.utils import (
    convert_to_torch,
    change_tensor_device_placement,
)
from aimet_onnx.qc_quantize_op import QcQuantizeOp
from aimet_onnx.utils import (
    _run_session_to_numpy,
    get_torch_device,
)
from aimet_onnx import ir_utils
from aimet_onnx.common.onnx._utils import _iterate_graphs_recursive_ir
from aimet_onnx.quantsim import QuantizationSimModel
from aimet_onnx.llm_topology.block_boundaries import (
    get_decoder_block_boundaries,
    resolve_residual_tensor_name,
)
from aimet_onnx.llm_topology.topology_types import (
    BlockKind,
    LlmTopology,
)

from aimet_onnx.adascale.quantizer import (
    _BatchedWeightQdq,
    _reset_compiled_stacked_qdq,
    add_qlinear_layers,
    get_adascale_trainable_params,
)

from aimet_onnx.adascale.activation_sampler import ActivationSampler
from aimet_onnx.blockwise_sampler import BlockwiseSampler, SamplingPlan, _build_session
from aimet_onnx.adascale.model_converter import (
    _get_tensor_consumers,
    filter_op,
    get_pt_block,
    copy_pt_weights_to_onnx,
    copy_pt_encodings_to_sim,
    required_block_inputs,
    upcast_fp16_block_to_bf16,
)

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.AdaScale)


_QT_SAMPLING_PROB = 1.0

# Loss function contract: takes the FP and quantized block outputs and the index of the current
# calibration input (in inputs order), and returns a scalar loss tensor.
_LossFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]

# Temporary flag to enable early stopping of the per-block optimization loop.
# None/False disables it; True enables it with default parameters. To configure
# the parameters, set it to an
# aimet_onnx.common.early_stopping._EarlyStoppingConfig instead.
# TODO: promote to a real config / public arg once validated.
_EARLY_STOPPING = None


def _mse_loss_fn(
    fp_out: torch.Tensor,
    qt_out: torch.Tensor,
    data_idx: Optional[int] = None,  # pylint: disable=unused-argument
    p: float = 2.0,
) -> torch.Tensor:
    """Returns the block loss between fp_out and qt_out.

    Uses FlexRound's lp_loss: the per-element error is summed over dim 1 (the
    sequence dim for the transformer decoder blocks this targets) and averaged
    over the rest, so it is not divided by sequence length S. ``data_idx`` is
    accepted to honor the loss function contract and is unused by the default loss.
    """
    return (fp_out - qt_out).abs().pow(p).sum(1).mean()


# Temporary flag: sample block inputs with BlockwiseSampler, which advances a cache one block
# at a time, instead of re-running every earlier block per block.
# TODO: default to True once PPL parity with the full-prefix sampler is shown.
_BLOCKWISE_SAMPLING = True

# Temporary flag: run the batched weight QDQ through torch.compile. About 4x faster on a
# mixture-of-experts block's expert weights, but not bit-identical to the eager QDQ: a handful of
# weights land one quantization step apart.
# TODO: decide the default once validated on a full model.
_COMPILE_WEIGHT_QDQ = False

_DEBUG_NUM_PARTIAL_ITERATIONS = None
_DEBUG_NUM_PARTIAL_ITERATIONS_START = None
_DEBUG_NUM_PARTIAL_ITERATIONS_END = None


@dataclass
class AdaScaleModelConfig:
    model_type: str
    beta_gamma_lr: float = 1e-3  # lr for beta and gamma
    scales_lr: float = 5e-4  # lr for s2, s3, [s4]


# mapping of model type and the corresponding adascale config
adascale_model_config_dict = {
    "llama": AdaScaleModelConfig(
        model_type="llama", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen2": AdaScaleModelConfig(
        model_type="qwen2", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "mistral": AdaScaleModelConfig(
        model_type="mistral", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3": AdaScaleModelConfig(
        model_type="qwen3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3_vl": AdaScaleModelConfig(
        model_type="qwen3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3_5": AdaScaleModelConfig(
        model_type="qwen3_5", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3_5_text": AdaScaleModelConfig(
        model_type="qwen3_5", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    # Mixture-of-experts variants: the dense model's learning rates, not yet tuned.
    "qwen3_moe": AdaScaleModelConfig(
        model_type="qwen3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3_5_moe": AdaScaleModelConfig(
        model_type="qwen3_5", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "qwen3_5_moe_text": AdaScaleModelConfig(
        model_type="qwen3_5", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "phi3": AdaScaleModelConfig(model_type="phi3", beta_gamma_lr=1e-3, scales_lr=5e-4),
    "qwen2_5_vl": AdaScaleModelConfig(
        model_type="qwen2_5_vl", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "gemma3": AdaScaleModelConfig(
        model_type="gemma3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "gemma3_text": AdaScaleModelConfig(
        model_type="gemma3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    "internvl_chat": AdaScaleModelConfig(
        model_type="qwen3", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
    # Hybrid Mamba2 / MLP / attention stack: the dense model's learning rates, not yet tuned.
    "nemotron_h": AdaScaleModelConfig(
        model_type="nemotron_h", beta_gamma_lr=1e-3, scales_lr=5e-4
    ),
}


def _block_boundaries_from_topology(topology: LlmTopology) -> List[Tuple[str, str]]:
    """Read the per-block residual-stream boundaries off ``topology``.

    Every block kind is bounded the same way, by the residual stream it reads and
    writes, so AdaScale trains whatever weighted layers lie between.

    :param topology: Topology of the model being optimized.
    :return: One ``(start_tensor, end_tensor)`` pair per decoder block, in topological order.
    :raises ValueError: If ``topology`` has no decoder blocks, or a block carries no
        residual-stream tensor names to bound it with.
    """
    if not topology.blocks:
        raise ValueError(
            "topology contains no decoder blocks, so there is nothing for AdaScale to optimize. "
            "Verify that analyze_llm_topology() was run on the model being optimized."
        )

    # Every other kind reads and writes one residual stream; per-block AdaScale
    # has not been validated on a hyper-connection block's several streams, so
    # refuse rather than run it untested.
    unsupported = {
        i: block.kind.value
        for i, block in enumerate(topology.blocks)
        if block.kind is BlockKind.HYPER_CONNECTION
    }
    if unsupported:
        raise ValueError(
            f"AdaScale does not support hyper-connection blocks; this topology has "
            f"(block index: kind) {unsupported}."
        )

    boundaries = []
    for block_idx, block in enumerate(topology.blocks):
        if block.residual_input is None or block.residual_output is None:
            raise ValueError(
                f"topology block {block_idx} has no residual-stream boundary "
                f"(residual_input={block.residual_input}, residual_output={block.residual_output}). "
                "AdaScale needs both to slice the block out of the graph."
            )
        boundaries.append((block.residual_input, block.residual_output))
    return boundaries


def _validate_boundaries_in_graph(
    graph: onnx_ir.Graph, block_end_points: List[Tuple[str, str]]
):
    """Check every boundary tensor exists in ``graph`` before optimization starts.

    A topology built from a different (or since-modified) model names tensors the graph
    does not have. Caught here, that is one clear error; left uncaught, it surfaces much
    later as an opaque onnxruntime failure while sampling block activations.

    :param graph: Graph AdaScale is about to optimize.
    :param block_end_points: Boundaries as returned by :func:`_block_boundaries_from_topology`.
    :raises ValueError: If any boundary tensor is absent from ``graph``.
    """
    names_in_graph = onnx_ir.convenience.create_value_mapping(graph).keys()
    missing = [
        name
        for start, end in block_end_points
        for name in (start, end)
        if name not in names_in_graph
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} block boundary tensor(s) are not present in the model being "
            f"optimized: {missing[:10]}{' ...' if len(missing) > 10 else ''}. The topology was "
            "likely built from a different model than the one held by this sim."
        )


@dataclass
class _BlockReport:
    """What :meth:`AdaScale.optimize_adascale_block` measured, for the per-block log lines."""

    times: Dict[str, float] = field(default_factory=dict)
    initial_loss: Optional[float] = None
    final_loss: Optional[float] = None
    num_iterations_run: int = 0
    num_weights_updated: int = 0


# Iterations between progress-bar loss readouts. Reading the loss syncs with the device.
_LOSS_DISPLAY_INTERVAL = 64


def _format_duration(seconds: float) -> str:
    """``H:MM:SS``, or ``M:SS`` under an hour."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _log_block_report(
    label: str,
    report: _BlockReport,
    num_iterations: int,
    block_seconds: float,
    elapsed_seconds: float,
    remaining_seconds: float,
    cache_bytes: Optional[int],
):
    """Log the loss and timing lines for one optimized block, and its phases and memory at debug."""
    if report.initial_loss is not None and report.final_loss is not None:
        change = ""
        if report.initial_loss > 0:
            change = f" ({(report.final_loss / report.initial_loss - 1) * 100:+.0f}%)"
        early_stop = ""
        if report.num_iterations_run < num_iterations:
            early_stop = (
                f", stopped early after {report.num_iterations_run}/{num_iterations} "
                "iterations"
            )
        _logger.info(
            "%s: loss %.2e -> %.2e%s, %d weights updated%s",
            label,
            report.initial_loss,
            report.final_loss,
            change,
            report.num_weights_updated,
            early_stop,
        )
    if report.num_weights_updated == 0:
        _logger.warning(
            "%s: no weights were updated; every weight quantizer in the block is "
            "disabled or frozen.",
            label,
        )

    phases = ", ".join(
        f"{phase} {_format_duration(seconds)}"
        for phase, seconds in report.times.items()
    )
    _logger.info(
        "%s: took %s | elapsed %s, ETA %s",
        label,
        _format_duration(block_seconds),
        _format_duration(elapsed_seconds),
        _format_duration(remaining_seconds),
    )
    _logger.debug("%s: phases: %s", label, phases)

    memory = [f"host {psutil.Process().memory_info().rss / 1024**3:.1f} GB"]
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        memory.append(
            f"GPU {(total - free) / 1024**3:.1f}/{total / 1024**3:.1f} GB used, "
            f"torch peak {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB"
        )
    if cache_bytes is not None:
        memory.append(f"sample cache {cache_bytes / 1024**3:.2f} GB")
    _logger.debug("%s: memory: %s", label, " | ".join(memory))


_BRANCH_WITHOUT_SAMPLES_HINT = (
    "Optimize with inputs that run every branch of every If, e.g. for MoE experts, force "
    "every expert active."
)


def _is_optimized(quantizer: Optional[QcQuantizeOp]) -> bool:
    """Whether AdaScale optimizes the weight ``quantizer`` quantizes"""
    return (
        quantizer is not None
        and quantizer.enabled
        and not quantizer.is_encoding_frozen()
    )


def _may_update_weight(
    model: onnx_ir.Model, quantizer_dict: Dict[str, QcQuantizeOp]
) -> Callable[[str], bool]:
    """
    Whether AdaScale may still change an initializer: a weight of a MatMul/Gemm/Conv,
    including one in a control-flow body, whose quantizer it still optimizes. Copy-back
    writes only these, and freezes each one's quantizer once its block is optimized.
    """
    weights = {
        name
        for graph in _iterate_graphs_recursive_ir(model.graph, include_loop=True)
        for name, value in graph.initializers.items()
        if any(
            consumer.op_type in filter_op for consumer in _get_tensor_consumers(value)
        )
    }
    return functools.partial(_is_unfrozen_weight, weights, quantizer_dict)


def _is_unfrozen_weight(
    weights: Collection[str], quantizer_dict: Dict[str, QcQuantizeOp], name: str
) -> bool:
    return name in weights and _is_optimized(quantizer_dict.get(name))


def _check_every_branch_runs(
    model: onnx_ir.Model,
    quantizer_dict: Dict[str, QcQuantizeOp],
    inputs: Collection[Dict[str, np.ndarray]],
    providers,
    blocks: Collection[Tuple[List[str], List[str]]],
):
    """
    Raises if no input sample runs an If branch whose weights AdaScale optimizes, before
    optimizing anything. The If conds are read in one run of the unquantized model.

    A weight in nested Ifs runs on the samples taking the branches of all of them. Only the
    conds of the top-level graph can be read, so an If whose cond is computed in a branch is
    checked when its block is optimized instead.

    :param model: Unquantized model
    :param quantizer_dict: Quantizers of the sim
    :param inputs: Model input samples
    :param providers: Providers to run ``model`` with
    :param blocks: (input names, output names) of each block to optimize; Ifs outside them
        aren't checked
    """
    if not any(node.op_type == "If" for node in model.graph.all_nodes()):
        return

    # (weight name, [(If node, branch) of each enclosing If, outermost first])
    branch_weights = []

    def visit(nodes: Collection[onnx_ir.Node], enclosing_ifs):
        for node in nodes:
            # A body that isn't an If branch, e.g. of a Scan, runs whenever its node does
            for name, attr in node.attributes.items():
                if attr.type == onnx_ir.AttributeType.GRAPH:
                    visit(
                        attr.as_graph(),
                        enclosing_ifs + [(node, name)]
                        if node.op_type == "If"
                        else enclosing_ifs,
                    )
            if not enclosing_ifs or node.op_type not in ("MatMul", "Gemm", "Conv"):
                continue
            weight = node.inputs[1] if len(node.inputs) > 1 else None
            if weight is None:
                continue
            if ir_utils.is_static(weight) and _is_optimized(
                quantizer_dict.get(weight.name)
            ):
                branch_weights.append((weight.name, enclosing_ifs))

    for block_inputs, block_outputs in blocks:
        visit(onnx_ir.convenience.extract(model.graph, block_inputs, block_outputs), [])
    top_level_names = onnx_ir.convenience.create_value_mapping(
        model.graph, include_subgraphs=False
    ).keys()
    cond_names = list(
        dict.fromkeys(
            node.inputs[0].name
            for _, enclosing_ifs in branch_weights
            for node, _ in enclosing_ifs
            if node.inputs[0].name in top_level_names
        )
    )
    if not cond_names:
        return

    # Only the part of the model computing the conds is saved and run. A cond that is a graph
    # input is read from the samples: ORT mishandles a graph output that is also an input.
    graph_inputs = [value.name for value in model.graph.inputs]
    computed = [name for name in cond_names if name not in graph_inputs]
    conds = [
        {name: sample[name] for name in cond_names if name in graph_inputs}
        for sample in inputs
    ]
    if computed:
        with tempfile.TemporaryDirectory() as tempdir:
            session = _build_session(
                model,
                {name: inputs[0][name] for name in graph_inputs},
                computed,
                providers,
                tempdir,
            )
            for sample, cond in zip(inputs, conds):
                feed = {name: sample[name] for name in graph_inputs}
                cond.update(
                    zip(computed, _run_session_to_numpy(session, feed, computed))
                )
            del session
    for weight_name, enclosing_ifs in branch_weights:
        checked = [
            (node, branch)
            for node, branch in enclosing_ifs
            if node.inputs[0].name in cond_names
        ]
        if checked and not any(
            all(
                bool(c[node.inputs[0].name].reshape(-1)[0]) == (branch == "then_branch")
                for node, branch in checked
            )
            for c in conds
        ):
            path = ", ".join(
                f"{branch} of If node {node.name}" for node, branch in checked
            )
            raise RuntimeError(
                f"No input sample runs {path}, so AdaScale can't optimize its weight "
                f"{weight_name}. {_BRANCH_WITHOUT_SAMPLES_HINT}"
            )


def _drop_non_finite_layers(
    pytorch_block: torch.nn.Module, param_map: Dict[str, str], label: str
) -> Dict[str, str]:
    """
    ``param_map`` without the layers whose AdaScale params aren't all finite, warning about
    them. Their folded weight and encodings would be NaN or inf, so they keep the sim's own.
    """
    modules = dict(pytorch_block.named_modules())
    non_finite = []
    for name in param_map:
        module = modules.get(name)
        quantizers = getattr(module, "param_quantizers", None)
        qdq = quantizers["weight"] if quantizers is not None else None
        if not hasattr(qdq, "get_adascale_trainable_parameters"):
            continue
        beta_gamma, scales = qdq.get_adascale_trainable_parameters()
        if not all(torch.isfinite(p).all() for p in beta_gamma + scales):
            non_finite.append(name)
    if non_finite:
        _logger.warning(
            "%s: AdaScale params of %d layer(s) are not finite, so their weights and encodings "
            "are left unchanged: %s",
            label,
            len(non_finite),
            ", ".join(param_map[name] for name in non_finite),
        )
    return {name: onnx for name, onnx in param_map.items() if name not in non_finite}


def _sample_nbytes(samples: List[List[torch.Tensor]]) -> int:
    return sum(
        t.numel() * t.element_size()
        for sample in samples
        for t in (sample if isinstance(sample, (list, tuple)) else [sample])
        if isinstance(t, torch.Tensor)
    )


def _fits_on_device(device: torch.device, *sample_lists) -> bool:
    """
    Whether the samples, and the float targets of as many samples, fit in free device memory
    with a quarter of it left for training.
    """
    if device.type != "cuda":
        return False
    free, _ = torch.cuda.mem_get_info(device)
    # Targets are about the size of one input per sample
    needed = sum(_sample_nbytes(samples) for samples in sample_lists)
    needed += _sample_nbytes([s[:1] for s in sample_lists[0]])
    return needed < 0.75 * free


def _to_device(samples, device: torch.device):
    """``samples`` with every tensor on ``device``. Tensors shared across samples (e.g. one
    attention mask object) are moved once and stay shared."""
    moved = {}

    def move(t):
        if not isinstance(t, torch.Tensor):
            return t
        key = id(t)
        if key not in moved:
            moved[key] = t.to(device)
        return moved[key]

    return [
        [move(t) for t in sample] if isinstance(sample, (list, tuple)) else move(sample)
        for sample in samples
    ]


class AdaScale:
    """
    AdaScale is PTQ technique which performs Knowledge Distillation on blocks of modules by using the FP32 output as its
    reference output. Adascale is based on FlexRound: https://arxiv.org/abs/2306.00317 but integrates LWC from Omniquant.

    The optimization is performed on a block-by-block basis by comparing the quantized output of the block with its FP32
    equivalent and by training the parameters (gamma, beta, s2, s3) which are temporarily introduced in every supported
    module.

    A block is defined as a non-leaf module which takes in one activation input tensor and outputs one activation tensor
    Currently only Linear layers are supported, and all the linears in a block are optimized at the same time.

    While performing the optimization, the activation quantizers are disabled, linear modules' weight quantizers are
    changed to specialized QDQ (with learnable parameters introduced) and rest of the param's are left quantized with
    default QuantizeDequantize.
    """

    # pylint: disable=unused-argument, unused-variable

    @classmethod
    def apply_adascale(
        cls,
        sim: QuantizationSimModel,
        inputs: Collection[Dict[str, np.ndarray]],
        adascale_model_config: AdaScaleModelConfig,
        num_iterations: int = 1500,
        *,
        topology: Optional[LlmTopology] = None,
        loss_fn: Optional[_LossFn] = None,
        unload_block_weights: bool = False,
    ):
        """
        :param sim: Quantization Sim model
        :param inputs: (Collection[Dict[str, np.ndarray]]): The set of input samples to use during optimization.
        :param adascale_model_config: Adascale model config. There are pre-defined configs for
                                      Llama, Qwen2, Mistral, Qwen3, Phi3. For other models use AdaScaleModelConfig
        :param num_iterations: Number of iterations to optimize for during AdaScale
        :param topology: Decoder-stack topology of the model held by ``sim``, from
            :func:`~aimet_onnx.llm_topology.analyze_llm_topology`.
            AdaScale optimizes one decoder block at a time and takes the block boundaries from
            it — structure discovery belongs to ``llm_topology``, not to AdaScale. Analyze the
            **float** model before building the sim:
            a topology describes the model rather than the sim, so it is derived once and reused.
            Optional today: when omitted the topology is discovered internally from the sim's graph
            and a warning is raised. Passing it explicitly is recommended, and may become required
            in a future release.
        :param loss_fn: Loss function with signature ``loss_fn(fp_out, quant_out, data_idx)`` returning a scalar
            loss tensor. ``data_idx`` is the index of the current input in ``inputs`` order. Defaults to MSE loss if None.
        :param unload_block_weights: If True, externalize each just-trained block's weights to
            disk right after training it, to keep host memory from accumulating across blocks.

        Example usage:
            >>> model = DummyModel()
            >>> inputs = ...
            >>> adascale_model_config = adascale_model_config['llama']
            >>> topology = analyze_llm_topology(model, "llama")   # analyze the float model
            >>> sim = QuantizationSimModel(model)
            >>> apply_adascale(sim, inputs, adascale_model_config, num_iterations=num_iterations,
            ...                topology=topology)
            >>> sim.compute_encodings(...)
            >>> sim.export(...)

        .. note::

            1. apply_adascale modifies the weights in-place in the model
            2. compute encodings should not be called before the apply_adascale call
            3. Activation quantizers will remain uninitialized throughout the feature, and so compute encodings needs to be called by the user afterwards. This is so activation encodings will be computed with updated weights taken into account.

        Warning: This feature is currently considered experimental pending API changes
        """
        # pylint: disable=protected-access
        sim._compute_param_encodings(dummy_input=next(iter(inputs)), overwrite=False)

        # TODO: if 'topology' is ever made required, delete this branch along with
        # the get_decoder_block_boundaries import.
        if topology is None:
            warnings.warn(
                "apply_adascale() was called without 'topology', so the decoder-block "
                "structure is being discovered internally from the sim. Prefer building it "
                "with aimet_onnx.llm_topology."
                "analyze_llm_topology(model, model_type) on the float model and passing "
                "topology=...; this argument may become required in a future release.",
                UserWarning,
                stacklevel=2,
            )
            blocks_end_points = get_decoder_block_boundaries(sim.ir_model)
        else:
            blocks_end_points = _block_boundaries_from_topology(topology)

        cls._apply_adascale(
            sim,
            inputs,
            blocks_end_points,
            num_iterations,
            loss_fn=loss_fn,
            beta_gamma_lr=adascale_model_config.beta_gamma_lr,
            scales_lr=adascale_model_config.scales_lr,
            unload_block_weights=unload_block_weights,
        )

    @classmethod
    def _apply_adascale(
        cls,
        sim: QuantizationSimModel,
        inputs: Collection[Dict[str, np.ndarray]],
        block_end_points: List[Tuple[str, str]],
        num_iterations: int = 1500,
        *,
        loss_fn: Optional[_LossFn] = None,
        beta_gamma_lr: float = 1e-3,
        scales_lr: float = 5e-4,
        unload_block_weights: bool = False,
    ):
        if _COMPILE_WEIGHT_QDQ:
            # Compile for this model's weight shapes, not those of models optimized earlier
            _reset_compiled_stacked_qdq()
        with cls._disable_activation_quantizers(sim):
            device = get_torch_device(sim.session)
            graph_input_names = [inp.name for inp in sim.session.get_inputs()]
            if graph_input_names != list(inputs[0].keys()):
                raise ValueError(
                    "Graph input names do not match the keys in the provided inputs."
                )

            del sim.session
            gc.collect()
            torch.cuda.empty_cache()
            with tempfile.TemporaryDirectory() as tempdir:
                unquantized_path = os.path.join(tempdir, "unquantized_model.onnx")
                sim_path = os.path.join(tempdir, "sim_model.onnx")
                # Structural copy: the sort below and the weight write-back (which rebinds each
                # Value's const_value rather than writing into the tensor) leave sim.ir_model as is
                sim_model: onnx_ir.Model = sim.ir_model.clone()
                onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
                # On a raise, the sim keeps the blocks optimized so far: their weights match
                # the encodings they froze
                try:
                    unquantized_model = sim_model.clone()
                    ir_utils.remove_aimet_quantizers(unquantized_model)

                    _validate_boundaries_in_graph(
                        unquantized_model.graph, block_end_points
                    )

                    # Step back through leading Casts to land on the true
                    # cross-block residual (fp16 graphs keep the Cast).
                    start_residuals = [
                        resolve_residual_tensor_name(unquantized_model.graph, start)
                        for start, _ in block_end_points
                    ]
                    end_residuals = [
                        resolve_residual_tensor_name(unquantized_model.graph, end)
                        for _, end in block_end_points
                    ]
                    all_block_inputs = [
                        required_block_inputs(
                            sim_model.graph, start_residuals[: idx + 1], [end_residual]
                        )
                        for idx, end_residual in enumerate(end_residuals)
                    ]

                    qt_sampler = fp_sampler = None
                    if _BLOCKWISE_SAMPLING:
                        # One plan for both: the unquantized model keeps the sim's tensor
                        # names
                        plan = SamplingPlan(
                            sim_model.graph,
                            all_block_inputs,
                            [[end_residual] for end_residual in end_residuals],
                        )
                        qt_sampler = BlockwiseSampler(
                            sim_model,
                            plan,
                            inputs,
                            sim.providers,
                            may_update=_may_update_weight(
                                sim_model, sim.qc_quantize_op_dict
                            ),
                            label="quantized",
                        )
                        fp_sampler = BlockwiseSampler(
                            unquantized_model,
                            plan,
                            inputs,
                            sim.providers,
                            label="float",
                        )
                    else:
                        # Save the unquantized model + weights once. Its
                        # dtype matches the sim's float dtype (fp16 by default).
                        onnx_ir.save(
                            unquantized_model,
                            unquantized_path,
                            external_data="unquantized_model.data",
                        )

                    block_indices = cls._blocks_to_optimize(len(block_end_points))
                    _check_every_branch_runs(
                        unquantized_model,
                        sim.qc_quantize_op_dict,
                        inputs,
                        sim.providers,
                        [
                            (all_block_inputs[idx], [end_residuals[idx]])
                            for idx in block_indices
                        ],
                    )

                    _logger.info(
                        "Optimizing %d of %d blocks with %d samples, %d iterations per "
                        "block, %s sampling",
                        len(block_indices),
                        len(block_end_points),
                        len(inputs),
                        num_iterations,
                        "blockwise" if _BLOCKWISE_SAMPLING else "full-prefix",
                    )
                    run_start = time.perf_counter()

                    blocks_done = 0
                    # The summary still reports what was done if a block fails
                    try:
                        for count, idx in enumerate(block_indices, start=1):
                            # The index matches the model's layer names; the count is progress
                            label = f"Block {idx} ({count} of {len(block_indices)})"
                            _logger.info("%s: sampling inputs", label)
                            if torch.cuda.is_available():
                                torch.cuda.reset_peak_memory_stats()

                            block_inputs = all_block_inputs[idx]
                            if len(block_inputs) > 1:
                                _logger.debug(
                                    "%s: block inputs %s", label, block_inputs
                                )

                            block_start = sample_start = time.perf_counter()
                            if _BLOCKWISE_SAMPLING:
                                fp_inputs = fp_sampler.sample_block(idx)
                                qsim_inputs = qt_sampler.sample_block(idx)
                            else:
                                fp_inputs, qsim_inputs = cls._sample_full_prefix(
                                    sim_model,
                                    sim_path,
                                    unquantized_path,
                                    block_inputs,
                                    inputs,
                                    sim.providers,
                                )
                            gc.collect()
                            torch.cuda.empty_cache()
                            report = _BlockReport()
                            report.times["sample"] = time.perf_counter() - sample_start

                            block_input_output_names = (
                                block_inputs,
                                [end_residuals[idx]],
                            )

                            updated = AdaScale.optimize_adascale_block(
                                sim_model,
                                sim.qc_quantize_op_dict,
                                fp_inputs,
                                qsim_inputs,
                                block_input_output_names,
                                beta_gamma_lr,
                                scales_lr,
                                num_iterations,
                                device,
                                loss_fn=loss_fn,
                                _report=report,
                                _progress_desc=f"{label} training",
                            )
                            if unload_block_weights:
                                sim._unload_model_weights(  # pylint: disable=protected-access
                                    sim_model, weight_names=updated
                                )
                            del fp_inputs, qsim_inputs
                            gc.collect()
                            torch.cuda.empty_cache()

                            now = time.perf_counter()
                            elapsed = now - run_start
                            _log_block_report(
                                label,
                                report,
                                num_iterations,
                                block_seconds=now - block_start,
                                elapsed_seconds=elapsed,
                                remaining_seconds=elapsed
                                / count
                                * (len(block_indices) - count),
                                cache_bytes=fp_sampler.cache_nbytes()
                                + qt_sampler.cache_nbytes()
                                if _BLOCKWISE_SAMPLING
                                else None,
                            )

                            blocks_done = count
                    finally:
                        _logger.info(
                            "Done: optimized %d of %d blocks in %s",
                            blocks_done,
                            len(block_indices),
                            _format_duration(time.perf_counter() - run_start),
                        )
                finally:
                    # Host memory peaks here, after the last block: hand the trained model back
                    # with as few full copies of the weights alive as possible. Drop the
                    # samplers (and their cached activations) and the unquantized clone, then
                    # hand the trained onnx_ir model to the sim directly.
                    qt_sampler = fp_sampler = unquantized_model = None
                    gc.collect()
                    sim._reset_model(sim_model)  # pylint: disable=protected-access
                    sim_model = None
                    gc.collect()
                    sim._rebuild_session()  # pylint: disable=protected-access

    @staticmethod
    def _blocks_to_optimize(num_blocks: int) -> List[int]:
        """Indices of the blocks to optimize, honoring the _DEBUG_NUM_PARTIAL_ITERATIONS* flags."""
        indices = list(range(num_blocks))
        if _DEBUG_NUM_PARTIAL_ITERATIONS is not None:
            indices = indices[:_DEBUG_NUM_PARTIAL_ITERATIONS]
        if (
            _DEBUG_NUM_PARTIAL_ITERATIONS_START is not None
            and _DEBUG_NUM_PARTIAL_ITERATIONS_END is not None
        ):
            indices = [
                idx
                for idx in indices
                if _DEBUG_NUM_PARTIAL_ITERATIONS_START
                <= idx
                < _DEBUG_NUM_PARTIAL_ITERATIONS_END
            ]
        return indices

    @staticmethod
    def _sample_full_prefix(
        sim_model: onnx_ir.Model,
        sim_path: str,
        unquantized_path: str,
        block_inputs: List[str],
        inputs: Collection[Dict[str, np.ndarray]],
        providers,
    ) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]:
        """Sample a block's inputs by running every block before it."""
        onnx_ir.save(sim_model, path=sim_path, external_data="sim_model.data")
        qsim_sess = ActivationSampler(block_inputs, sim_path, providers)
        qsim_inputs = [qsim_sess.sample_acts(input) for input in inputs]
        del qsim_sess

        unquantized_sampler = ActivationSampler(
            block_inputs, unquantized_path, providers
        )
        fp_inputs = [unquantized_sampler.sample_acts(input) for input in inputs]
        del unquantized_sampler
        return fp_inputs, qsim_inputs

    @staticmethod
    def get_block_start_end_name(
        blocks_end_points: List[Tuple], block_idx: int, input_list_names: List[str]
    ) -> Tuple[List[str], List[str]]:
        start_tensor, end_tensor = blocks_end_points[block_idx]
        block_input_names = [start_tensor] + input_list_names
        block_output_names = [end_tensor]

        return block_input_names, block_output_names

    @staticmethod
    def optimize_adascale_block(
        sim_model: onnx_ir.Model,
        quantizer_dict: Dict[str, QcQuantizeOp],
        fp_inputs: List[List[np.ndarray]],
        quantized_inputs: List[List[np.ndarray]],
        block_input_output_names: Tuple[List[str], List[str]],
        beta_gamma_lr: float = 1e-3,
        scales_lr: float = 5e-4,
        num_iterations: int = 1500,
        device: torch.device = torch.device("cpu"),
        *,
        loss_fn: Optional[_LossFn] = None,
        _report: Optional[_BlockReport] = None,
        _progress_desc: str = "AdaScale training",
    ) -> List[str]:
        """
        :param sim: QuantizationSimModel object created using the fp32 model
        :param fp_inputs: List of input tensors to the block
        :param quantized_inputs: List of quantized input tensors to the block
        :param block_input_output_names: Tuple of list of input and output tensor names to the block
        :param beta_gamma_lr: learning rate to use for beta/gamma params
        :param scales_lr: learning rate to use for scales params
        :param num_iterations: Number of iterations to optimize for during AdaScale
        :param device: torch device to use for optimization
        :param loss_fn: Loss function with signature ``loss_fn(fp_out, quant_out, data_idx)`` returning a scalar
            loss tensor, where ``data_idx`` is the index of the current input in ``fp_inputs``/``quantized_inputs``.
            Defaults to MSE loss if None.
        :return: Names of the ONNX initializers (in ``sim_model``) that were updated.

        This API performs adascale on the block through the following steps:
            - Using the block input and output tensor names, get the onnx block
            - Convert the above onnx block to a pytroch module
            - Apply AdaScale optimization on the above block using the hyperparameters, fp inputs and quantized inputs
            passed to the method
            - Copy back the weights and encodings to the original sim object passed to the method

        Important points to note:
        - fp32 model weights should be original model weights
        - sim would be updated in place with adascaled weights

        """
        if loss_fn is None:
            loss_fn = _mse_loss_fn
        if _report is None:
            _report = _BlockReport()
        phase_start = time.perf_counter()

        pytorch_block, pt_weights_to_onnx_initializers = get_pt_block(
            sim_model, block_input_output_names
        )
        pytorch_block.requires_grad_(False)

        torch_fp_input = [convert_to_torch(inp) for inp in fp_inputs]
        torch_quant_input = [convert_to_torch(inp) for inp in quantized_inputs]
        pytorch_block.to(device)

        pytorch_block, (torch_fp_input, torch_quant_input), _autocast_ctx = (
            upcast_fp16_block_to_bf16(
                pytorch_block, device, torch_fp_input, torch_quant_input
            )
        )

        _report.times["convert"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()

        # Keep the block's input samples and float targets on the device for the whole block
        # rather than copying each one there every iteration, when they fit (about
        # 2 * num_samples * sample size). Otherwise they stay on the host.
        samples_on_device = _fits_on_device(device, torch_fp_input, torch_quant_input)
        if samples_on_device:
            torch_fp_input = _to_device(torch_fp_input, device)
            torch_quant_input = _to_device(torch_quant_input, device)
        out_device = device if samples_on_device else torch.device("cpu")

        fp_out = []
        with torch.no_grad(), _autocast_ctx():
            for input_tensor in torch_fp_input:
                input_tensor = [
                    inp_t.to(device=device) for inp_t in input_tensor
                ]  # Create a new tensor
                out = pytorch_block(*input_tensor).detach()

                out.requires_grad_(False)
                fp_out.append(change_tensor_device_placement(out, out_device))
        per_module_quantizers = {
            name: quantizer_dict[onnx_name]
            for name, onnx_name in pt_weights_to_onnx_initializers.items()
            if onnx_name in quantizer_dict
        }
        layers = [
            name
            for name, module in pytorch_block.named_modules()
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
        ]
        unquantized = [name for name in layers if name not in per_module_quantizers]
        if unquantized:
            raise RuntimeError(
                f"No weight quantizer for {unquantized}. For weights in control-flow "
                "bodies, build the sim with subgraph quantization enabled."
            )
        optimized = [
            name for name in layers if _is_optimized(per_module_quantizers[name])
        ]
        # Each layer would be optimized on its own, and only one of them copied back
        layers_of_weight = {}
        for name in optimized:
            layers_of_weight.setdefault(
                pt_weights_to_onnx_initializers[name], []
            ).append(name)
        shared = {
            weight: names
            for weight, names in layers_of_weight.items()
            if len(names) > 1
        }
        if shared:
            raise RuntimeError(
                f"AdaScale can't optimize a weight read by more than one layer: {shared}"
            )
        pytorch_block = add_qlinear_layers(
            pytorch_block,
            per_module_quantizers=per_module_quantizers,
        )
        # only set adascale params to train mode
        all_beta_gamma_parameters, all_scale_parameters = get_adascale_trainable_params(
            pytorch_block
        )
        adascale_params = all_beta_gamma_parameters + all_scale_parameters
        for p in adascale_params:
            p.requires_grad = True

        trainable_params = [
            {
                "params": all_beta_gamma_parameters,
                "lr": beta_gamma_lr,
            },
            {
                "params": all_scale_parameters,
                "lr": scales_lr,
            },
        ]

        optimizer = torch.optim.Adam(trainable_params)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_iterations, eta_min=0.0
        )

        gc.collect()
        torch.cuda.empty_cache()

        early_stopping = _create_early_stopping(_EARLY_STOPPING)

        # The loss is reported as the mean over the first and the last tenth of the
        # iterations, as one iteration's loss depends on which sample it trained on.
        # Kept on the device so that training does not wait on a host read every step.
        window = max(1, num_iterations // 10)
        initial_losses, recent_losses = [], collections.deque(maxlen=window)

        def _mean(losses) -> float:
            return torch.stack(list(losses)).float().mean().item()

        pytorch_block.to(device)
        # Same-shaped layers (e.g. a mixture-of-experts block's expert projections) run their
        # weight QDQ as one stacked call per group, rather than one call per layer
        batched_qdq = _BatchedWeightQdq(pytorch_block, compiled=_COMPILE_WEIGHT_QDQ)
        _logger.debug(
            "Batching the weight QDQ of %d layers in %d groups",
            batched_qdq.num_batched,
            len(batched_qdq.groups),
        )

        # A layer in an If branch that no sample runs gets no gradient. The quantized block
        # inputs can route differently than the unquantized ones checked upfront, and the
        # block can be optimized on its own. Which layers ran is recorded during the first pass
        # over the samples, and checked once it completes, before anything is copied back.
        ran = set()
        modules = dict(pytorch_block.named_modules())
        hooks = [
            modules[name].register_forward_hook(lambda *_, name=name: ran.add(name))
            for name in optimized
        ]
        num_samples = len(
            torch_fp_input if _QT_SAMPLING_PROB == 0.0 else torch_quant_input
        )

        def _check_every_layer_ran():
            for hook in hooks:
                hook.remove()
            hooks.clear()
            not_run = [
                pt_weights_to_onnx_initializers[name]
                for name in optimized
                if name not in ran
            ]
            if not_run:
                raise RuntimeError(
                    f"No input sample runs the If branches of {not_run}, so AdaScale can't "
                    f"optimize them. {_BRANCH_WITHOUT_SAMPLES_HINT}"
                )

        bar = progress_bar(range(num_iterations), desc=_progress_desc)
        try:
            with torch.set_grad_enabled(True):
                for iteration in bar:
                    data_idx = iteration % len(torch_fp_input)
                    fp_input = torch_fp_input[data_idx]
                    quant_input = torch_quant_input[iteration % len(torch_quant_input)]
                    if _QT_SAMPLING_PROB == 1.0:
                        input_tensor = quant_input
                    elif _QT_SAMPLING_PROB == 0.0:
                        input_tensor = fp_input
                    else:
                        input_tensor = quant_input
                        input_tensor[0] = torch.where(
                            torch.rand_like(
                                quant_input[0], dtype=quant_input[0].dtype
                            ).to(device=device)
                            < _QT_SAMPLING_PROB,
                            quant_input[0].to(device=device),
                            fp_input[0].to(device=device),
                        )
                    if isinstance(input_tensor, torch.Tensor):
                        input_tensor = [input_tensor]
                    input_tensor = [
                        inp_t.to(device=device) for inp_t in input_tensor
                    ]  # Create a new tensor
                    with _autocast_ctx():
                        quant_out = pytorch_block(*input_tensor)
                    batch_fp_out = fp_out[data_idx].to(device)
                    loss = loss_fn(
                        batch_fp_out,
                        quant_out,
                        data_idx,
                    )
                    # The sample took no If branch with a layer to train
                    if not loss.requires_grad:
                        continue

                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    if iteration < window:
                        initial_losses.append(loss.detach())
                    recent_losses.append(loss.detach())
                    _report.num_iterations_run = iteration + 1

                    # Early stopping check
                    should_stop = early_stopping is not None and early_stopping(
                        loss.item()
                    )
                    if (
                        iteration % _LOSS_DISPLAY_INTERVAL == 0
                        or iteration == num_iterations - 1
                        or should_stop
                    ):
                        bar.set_postfix_str(
                            f"loss={_mean(recent_losses):.2e}", refresh=False
                        )
                    del (
                        quant_out,
                        batch_fp_out,
                        loss,
                        input_tensor,
                        fp_input,
                        quant_input,
                    )
                    if hooks and iteration + 1 >= num_samples:
                        _check_every_layer_ran()
                    if should_stop:
                        break
            if hooks:
                # Training stopped before a pass over every sample: run the ones it skipped
                with torch.no_grad(), _autocast_ctx():
                    samples = (
                        torch_fp_input
                        if _QT_SAMPLING_PROB == 0.0
                        else torch_quant_input
                    )
                    for input_tensor in samples[_report.num_iterations_run :]:
                        if isinstance(input_tensor, torch.Tensor):
                            input_tensor = [input_tensor]
                        pytorch_block(*(t.to(device=device) for t in input_tensor))
                _check_every_layer_ran()
        finally:
            bar.close()
            for hook in hooks:
                hook.remove()
            batched_qdq.remove()
        if initial_losses:
            _report.initial_loss = _mean(initial_losses)
            _report.final_loss = _mean(recent_losses)

        _report.times["train"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()

        # A layer whose AdaScale params went non-finite (e.g. a NaN gradient from the block's
        # backward) is left as it was: its weight and encodings aren't copied back. Nor is a
        # weighted layer AdaScale doesn't train (a Mamba2 conv1d): a block upcast from fp16
        # to bf16 would hand it back rounded.
        copy_back = _drop_non_finite_layers(
            pytorch_block,
            {name: pt_weights_to_onnx_initializers[name] for name in layers},
            _progress_desc,
        )
        updated = copy_pt_weights_to_onnx(
            pytorch_block, sim_model, copy_back, quantizer_dict
        )
        _report.num_weights_updated = len(updated)
        copy_pt_encodings_to_sim(pytorch_block, quantizer_dict, copy_back)
        _report.times["copy-back"] = time.perf_counter() - phase_start

        del (
            pytorch_block,
            torch_quant_input,
            torch_fp_input,
            optimizer,
            pt_weights_to_onnx_initializers,
            fp_out,
            fp_inputs,
            quantized_inputs,
        )
        return updated

    @staticmethod
    @contextlib.contextmanager
    def _disable_activation_quantizers(qsim):
        """
        Disable activation quantizers
        :param qsim: Quantization simulator
        """

        enabled_activation_quantizers = [
            name
            for name in qsim.activation_names
            if qsim.qc_quantize_op_dict[name].enabled
        ]

        try:
            for name in enabled_activation_quantizers:
                qsim.qc_quantize_op_dict[name].enabled = False

            yield qsim

        finally:
            for name in enabled_activation_quantizers:
                qsim.qc_quantize_op_dict[name].enabled = True


apply_adascale = AdaScale.apply_adascale
apply_blocklevel_optimization = AdaScale.optimize_adascale_block
