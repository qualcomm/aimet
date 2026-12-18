# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# /usr/bin/env python

"""Sequential MSE implementation"""

# pylint: disable=no-name-in-module, ungrouped-imports, too-many-lines

from typing import (
    Callable,
    List,
    Dict,
    Collection,
    Iterable,
    Union,
    Tuple,
    Optional,
    Set,
)
from collections import defaultdict
from dataclasses import dataclass
from contextlib import contextmanager
import functools
import itertools
import os
import tempfile
import numpy as np
import onnx
import onnx_ir
import onnxruntime
import torch
from onnxruntime.quantization.onnx_quantizer import ONNXModel

from aimet_onnx.common.libpymo import TensorQuantizerOpMode
from aimet_onnx.common.defs import QuantScheme
from aimet_onnx.common.utils import AimetLogger, deprecated
from aimet_onnx.common.onnx._utils import (
    _iterate_graphs_recursive,
    _iterate_graphs_recursive_ir,
)
from aimet_onnx.qc_quantize_op import QcQuantizeOp
from aimet_onnx.quantsim import QuantizationSimModel
from aimet_onnx.utils import (
    disable_quantizers,
    OrtInferenceSession,
    get_torch_device,
    map_np_dtype_to_torch,
    _BFLOAT16,
    _numpy_to_torch,
    _onnx_element_type,
    _run_session_to_numpy,
)
from aimet_onnx.blockwise_sampler import BlockwiseSampler, SamplingPlan
from aimet_onnx.ir_utils import (
    body_initializers,
    get_constant_as_array,
    get_weight_value,
    static_tensor,
)
from aimet_onnx.sequential_mse.frontier import (
    FrontierPlan,
    SeqMseLayer,
    find_layers,
    get_weight_name,
    is_supported_op,
    plan_model,
    resolve_nodes_to_exclude,
)
from aimet_onnx.sequential_mse.hessian import (
    accumulate_hessian,
    hessian_loss,
    input_as_rows,
    weight_as_matrix,
    zeros_hessian,
)
from aimet_onnx.sequential_mse.progress import (
    SeqMseProgress,
    display_name,
    weight_result,
)
from aimet_onnx.sequential_mse.transform import (
    modify_graph_with_grouped_conv,
    modify_graph_with_grouped_linear,
    prepare_linear_inputs,
)

_GPU_ALLOC_MARGIN = 0.8

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.SeqMse)


def apply_seq_mse(
    sim: QuantizationSimModel,
    inputs: Collection[Dict[str, np.ndarray]],
    num_candidates: int = 20,
    nodes_to_exclude: Optional[List[str]] = None,
):
    """
    Sequentially optimizes the QuantizationSimModel's weight encodings to reduce MSE loss at layer outputs.

    Args:
        sim (QuantizationSimModel): QuantizationSimModel instance to optimize
        inputs (Collection[Dict[str, np.ndarray]]): The set of input samples to use during optimization
        num_candidates (int): Number of encoding candidates to sweep for each weight. Decreasing this can reduce
            runtime but may lead to lower accuracy.
        nodes_to_exclude (Optional[List[str]]): List of supported node name(s) to exclude from sequential MSE optimization
    """
    seq_mse_params = SeqMseParams(num_batches=None, num_candidates=num_candidates)
    seq_mse = SequentialMse(sim, seq_mse_params, inputs, nodes_to_exclude)
    seq_mse.apply_seq_mse_algo()


@dataclass
class SeqMseParams:
    """
    Sequential MSE parameters

    :param num_batches: Number of batches.
    :param num_candidates: Number of candidates to perform grid search. Default 20.
    :param inp_symmetry: Input symmetry. Available options are 'asym', 'symfp' and 'symqt'. Default 'symqt'.
    :param loss_fn: Loss function. Available options are 'mse', 'l1', 'sqnr' and 'mse-hessian'.
        'mse-hessian' gives the same loss as 'mse', computed from the weights and the Hessian
        of the layer inputs instead of running the layers for every candidate. Ops it does not
        support (e.g. Conv with a kernel larger than 1x1) are scored with 'mse'. It computes
        in torch, so with TF32 matmuls enabled (torch.backends.cuda.matmul.allow_tf32) its
        loss is less precise and may pick other candidates than 'mse'. Default 'mse'.
    """

    num_batches: int
    num_candidates: int = 20
    inp_symmetry: str = "symqt"
    loss_fn: str = "mse"


# pylint: disable=too-many-instance-attributes
class SequentialMse:
    """
    Sequentially minimizing activation MSE loss in layer-wise way to decide optimal param quantization encodings.
    """

    def __init__(
        self,
        sim: QuantizationSimModel,
        params: SeqMseParams,
        data_loader: Collection[Dict[str, np.ndarray]],
        nodes_to_exclude: Optional[List[str]] = None,
    ):
        """
        Initialize the sequential mse object

        :param sim: QuantizationSimModel object
        :param params: Sequential MSE parameters
        :param data_loader: The set of input samples to use during optimization
        nodes_to_exclude: List of supported node name(s) to exclude from sequential MSE optimization
        """
        if params.loss_fn not in (*self._OUTPUT_LOSSES, "mse-hessian"):
            raise ValueError(f"Invalid loss function: {params.loss_fn}")

        self.sim = sim
        self.params = params

        data_loader = itertools.islice(data_loader, params.num_batches)

        # Split subgraphs are written to this directory (see _split_onnx_graph).
        self._model_dir = tempfile.TemporaryDirectory()

        # Save the clone once here (streaming, not RAM-materializing — see memory-bloat catalog line 78)
        # so every initializer ends up referencing ONE file owned by this instance
        # (self._model_dir, never the sim's own external-weights file). This lets
        # _split_onnx_graph save subgraphs without external_data=, writing only structure/
        # pointers instead of re-serializing weight bytes on every one of the
        # once-per-frontier-level calls.
        model_path = os.path.join(self._model_dir.name, "model.onnx")
        onnx_ir.save(
            sim.ir_model.clone(),
            model_path,
            external_data="model.onnx.data",
            # Prevents Split's split_sizes input from being externalized
            size_threshold_bytes=1024**2,
        )
        self._ir_model = onnx_ir.load(model_path)

        # The user-supplied exclusions plus auto-excluded ops (e.g. SpinQuant R3 online
        # rotations), so quantizer handling stays in sync.
        self._nodes_to_exclude = resolve_nodes_to_exclude(
            _sim_nodes(sim), nodes_to_exclude
        )
        self._inputs = _collect_inputs(
            data_loader, [inp.name for inp in sim.ir_model.graph.inputs]
        )

    @deprecated("Use aimet_onnx.apply_seq_mse instead")
    @staticmethod
    def apply_seq_mse(
        model: onnx.ModelProto,
        sim: QuantizationSimModel,
        params: SeqMseParams,
        data_loader: Collection[Dict[str, np.ndarray]],
    ):
        """
        It performs following steps:
        1) creates seq_mse object
        2) call apply_seq_algo() member function

        :param model: float model
        :param sim: QuantizationSimModel object
        :param params: Sequential MSE parameters
        :param data_loader: The set of input samples to use during optimization
        """
        # pylint: disable=unused-argument
        seq_mse = SequentialMse(sim, params, data_loader)
        seq_mse.apply_seq_mse_algo()

    def apply_seq_mse_algo(self):
        """
        It performs following steps:
        1) disable the quantizer for unsupported modules
        2) plan the levels of layers to optimize together
        3) run the onnx graph and compute encoding using seq mse algorithm
        4) re-enable the quantizer disabled in first step
        """
        plan = self._frontier_plan()
        names_to_optimize = self._get_quantizer_names_to_optimize(plan)
        quantizers_to_optimize = [
            self.sim.qc_quantize_op_dict[name] for name in names_to_optimize
        ]

        with (
            _temporarily_disable_block_grouping(self.sim),
            _use_min_max_quant_scheme(quantizers_to_optimize),
        ):
            # One input sample need not run every If branch, so the params declared in branches
            # are left out of its forward pass. Those optimized here are initialized from their
            # values instead, which is what a forward pass computes for a weight.
            branch_params = self._if_branch_params()
            self._init_encodings_from_values(plan, branch_params)
            with disable_quantizers(self.sim, branch_params):
                self.sim._compute_param_encodings(
                    dummy_input=self._inputs[0], overwrite=False
                )

            with (
                disable_quantizers(
                    self.sim, self._get_quantizers_to_be_disabled(names_to_optimize)
                ),
                _remove_session(self.sim),
            ):
                self._frontier_traversal(plan, names_to_optimize)

    def _get_quantizers_to_be_disabled(self, names_to_optimize: List[str]) -> List[str]:
        """
        Get list of quantizer names to be disabled in sim model before applying seq mse.

        NOTE: Disable all activation quantizers and param quantizers of non-supported modules

        :param names_to_optimize: Param quantizer names optimized by seq mse
        :return Returns the quantizer names to be disabled in sim model.
        """
        enabled_quantizer_names = []

        # Get list of all the enabled activation + param quantizer names
        for name, quantizer in self.sim.qc_quantize_op_dict.items():
            if quantizer.enabled:
                enabled_quantizer_names.append(name)

        # Get list of all the quantizers that are not part of param quantizers of supported ops
        quantizers_to_be_disabled = []
        for name in enabled_quantizer_names:
            if name not in names_to_optimize:
                quantizers_to_be_disabled.append(name)

        return quantizers_to_be_disabled

    def _get_quantizer_names_to_optimize(self, plan: FrontierPlan) -> List[str]:
        """
        Get list of enabled param quantizer names of the layers the plan optimizes, including
        those in the branches of its If steps. Other layers inside control-flow bodies are not
        optimized, so their param quantizers are not listed here.

        :param plan: Frontier plan whose levels give the layers to optimize
        :return Returns the param quantizer names of the layers the plan optimizes.
        """
        param_quantizer_names = []
        for layer in itertools.chain.from_iterable(plan.all_levels()):
            name = get_weight_name(layer.node)
            quantizer = self.sim.qc_quantize_op_dict.get(name)
            if quantizer and quantizer.enabled:
                param_quantizer_names.append(name)

        return param_quantizer_names

    def _if_branch_params(self) -> Set[str]:
        """Names of the params the sim quantizes that are declared in If branches, at any depth."""
        param_names = set(self.sim.param_names)
        return {
            name
            for node in self._ir_model.graph.all_nodes()
            if node.op_type == "If"
            for name in body_initializers(node)
            if name in param_names
        }

    def _init_encodings_from_values(self, plan: FrontierPlan, names: Collection[str]):
        """
        Initialize the encodings of the weights in ``names`` that the plan optimizes from their
        values, unless already initialized.

        :param plan: Frontier plan whose levels give the layers to optimize
        :param names: Names of the weights to initialize
        """
        for layer in itertools.chain.from_iterable(plan.all_levels()):
            name = get_weight_name(layer.node)
            quantizer = self.sim.qc_quantize_op_dict[name]
            if name not in names or not quantizer.enabled or quantizer.is_initialized():
                continue
            weight, _ = get_weight_value(layer.node)
            quantizer.reset_encoding_stats()
            quantizer.update_encoding_stats(get_constant_as_array(weight))
            quantizer.compute_encodings()
            quantizer.op_mode = TensorQuantizerOpMode.quantizeDequantize

    @contextmanager
    def _disable_subgraph_quantizers(self, model: onnx.ModelProto):
        """
        Temporarily disables the quantizers of the given subgraph, including the ones inside
        control-flow bodies, to run it in full precision. Restores them on exit.

        :param model: Model containing subgraph
        """
        quantizer_keys = [
            node.input[0]
            for graph in _iterate_graphs_recursive(model.graph)
            for node in graph.node
            if node.op_type == "QcQuantizeOp"
        ]
        enabled = {
            name: self.sim.qc_quantize_op_dict[name].enabled for name in quantizer_keys
        }
        try:
            for name in quantizer_keys:
                self.sim.qc_quantize_op_dict[name].enabled = False

            yield

        finally:
            for name in quantizer_keys:
                self.sim.qc_quantize_op_dict[name].enabled = enabled[name]

    def _get_min_and_max_for_candidate_selection(
        self,
        layer: SeqMseLayer,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get recalibrated min/max values for candidate selection.

        :param layer: Layer to optimize
        :return: Tuple of min and max values for candidate selection.
        """
        # pylint: disable=protected-access

        weight_name = get_weight_name(layer.node)

        # Retrieve the quantizer and its encodings
        quantizer = self.sim.qc_quantize_op_dict[weight_name]
        encodings = quantizer.get_encodings()
        encoding_shape = quantizer._encoding_shape()

        min_tensor = np.array([enc.min for enc in encodings], dtype=np.float32)
        max_tensor = np.array([enc.max for enc in encodings], dtype=np.float32)

        # Reshape if encoding_shape is not scalar
        if encoding_shape:
            min_tensor = min_tensor.reshape(encoding_shape)
            max_tensor = max_tensor.reshape(encoding_shape)

        return min_tensor, max_tensor

    def _get_candidate(
        self,
        candidate_idx: Union[int, np.ndarray],
        min_tensor: np.ndarray,
        max_tensor: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get candidate min and max tensors on the fly.

        NOTE: Divides `min_tensor` and `max_tensor` into `num_candidates` equal parts and
              select the values corresponding to the `candidate_idx + 1`

        :param min_tensor: Min tensor
        :param max_tensor: Max tensor
        :return: candidates
        """
        num_candidates = self.params.num_candidates

        cand_min = min_tensor / num_candidates * (candidate_idx + 1)
        cand_max = max_tensor / num_candidates * (candidate_idx + 1)

        return cand_min, cand_max

    def _compute_encoding_from_candidate(
        self,
        layer: SeqMseLayer,
        x_min: np.ndarray,
        x_max: np.ndarray,
    ):
        """
        Computes the encoding using candidate min and candidate max values.

        :param layer: Layer the encoding is for
        :param x_min: min values
        :param x_max: max values
        """
        # Get the parameter name and corresponding quantizer
        weight_name = get_weight_name(layer.node)
        quantizer = self.sim.qc_quantize_op_dict[weight_name]

        # Extract quantization configuration
        channel_axis = quantizer.quant_info.channelAxis
        block_size = quantizer.quant_info.blockSize

        if np.isscalar(x_min) and np.isscalar(x_max):
            x_min = np.asarray([x_min], dtype=np.float32)
            x_max = np.asarray([x_max], dtype=np.float32)

        # Stack x_min and x_max to form candidate tensor
        if block_size > 0:
            # For per-block quantization, always stack along axis=0 -> shape: (2, ...)
            cand = np.stack((x_min, x_max), axis=0)

        # For per-tensor/per-channel, stack based on channel axis
        else:
            if channel_axis == 0:
                # Channels along axis 0 -> shape: (num_channels, 2)
                cand = np.stack((x_min, x_max), axis=1)
            elif channel_axis == 1:
                # Channels along axis 1 -> shape: (2, num_channels)
                cand = np.stack((x_min, x_max), axis=0)
            else:
                raise ValueError(f"Unsupported channel_axis: {channel_axis}")

        # Reset and update encodings statistics with the candidate tensor
        quantizer.reset_encoding_stats()
        quantizer.update_encoding_stats(cand)

        # Compute final encodings and set QDQ mode
        quantizer.compute_encodings()
        quantizer.op_mode = TensorQuantizerOpMode.quantizeDequantize

    def _set_candidates(
        self,
        layers: List[SeqMseLayer],
        initial_min_max: Dict[str, Tuple[np.ndarray, np.ndarray]],
        candidate_index: int,
    ):
        """
        Set the encodings of the candidate at an index for the layers of a level.

        :param layers: Layers of the level.
        :param initial_min_max: Initial (min, max) per layer name.
        :param candidate_index: Index of candidate
        """
        for layer in layers:
            init_min_val, init_max_val = initial_min_max[layer.node.name]
            cand_min, cand_max = self._get_candidate(
                candidate_index, init_min_val, init_max_val
            )
            self._compute_encoding_from_candidate(layer, cand_min, cand_max)

    def _freeze_encodings(self, layer: SeqMseLayer):
        """
        Freezes the encoding after the node is optimized
        :param layer: Optimized layer
        """
        weight_name = get_weight_name(layer.node)
        quantize_op = self.sim.qc_quantize_op_dict[weight_name]
        quantize_op.freeze_encodings()

    @staticmethod
    def neg_sqnr(pred: torch.Tensor, target: torch.Tensor, eps=1e-10, reduction="none"):
        """
        Loss function to minimize negative SQNR which is equivalent to maximizing SQNR.

        :param pred: X^Q^ quantized-dequantized values
        :param target: XW FP32 values
        :param eps: epsilon
        :param reduction: unused arg added only to have the same signature as that of functional losses of pytorch library
        :return: Negative SQNR
        """
        # pylint: disable=unused-argument
        quant_error = target - pred
        exp_noise = torch.mean(quant_error**2, 0, keepdim=True) + eps
        exp_signal = torch.mean(target**2, 0, keepdim=True)
        sqnr = exp_signal / exp_noise
        sqnr_db = 10 * torch.log10(sqnr)
        return -sqnr_db

    # Losses measured on the layer outputs
    _OUTPUT_LOSSES = {
        "mse": torch.nn.functional.mse_loss,
        "l1": torch.nn.functional.l1_loss,
        "sqnr": neg_sqnr,
    }

    def _compute_recon_loss(
        self,
        fp_outputs: torch.Tensor,
        sim_outputs: torch.Tensor,
        layer: SeqMseLayer,
        loss_fn: Callable,
    ) -> torch.Tensor:
        """
        Compute reconstruction loss and return the sum by reducing over all the dimensions except last channel dimension.

        :param fp_outputs: fp_outputs (X^W)
        :param sim_outputs: sim_outputs (X^W^)
        :param layer: Layer the outputs are of
        :param loss_fn: Elementwise loss function
        :return: loss
        """
        xqwq = sim_outputs
        xqw = fp_outputs

        weight_name = get_weight_name(layer.node)
        quantizer = self.sim.qc_quantize_op_dict[weight_name]

        if quantizer is None:
            raise KeyError(f"Quantizer not found for {weight_name}")

        tensor_shape = quantizer.tensor_quantizer_params.tensor_shape
        block_size = quantizer.quant_info.blockSize
        channel_axis = quantizer.quant_info.channelAxis
        block_axis = quantizer.quant_info.blockAxis

        # Handle block-wise quantization
        if block_size > 0:
            if layer.node.op_type == "Conv":
                loss = loss_fn(xqwq, xqw, reduction="none").sum(dim=(0, 2, 3))
                loss = loss.reshape(tensor_shape[block_axis] // block_size, -1)
                loss = loss.permute(1, 0)
            elif layer.node.op_type in ["Gemm", "MatMul"]:
                loss = loss_fn(xqwq, xqw, reduction="none").sum(dim=1)
                if block_axis > channel_axis:
                    loss = loss.permute(1, 0)  # For transposed form of Gemm
            else:
                raise NotImplementedError(
                    f"Unsupported op type with block quantization: {layer.node.op_type}"
                )
            return loss

        # Handle per-tensor and per-channel case
        if layer.node.op_type == "Conv":
            # Permute to move channel dimension to the end
            xqwq = xqwq.transpose(1, xqwq.dim() - 1)
            xqw = xqw.transpose(1, xqw.dim() - 1)

        # Flatten all dimensions except channel
        channel_dim = xqwq.shape[-1]
        xqwq = xqwq.reshape(-1, channel_dim)
        xqw = xqw.reshape(-1, channel_dim)

        # Compute channel-wise loss
        loss = loss_fn(xqwq, xqw, reduction="none").sum(0)
        return loss

    def _run_seq_mse(
        self,
        model: onnx_ir.Model,
        layers: List[SeqMseLayer],
        progress: SeqMseProgress,
        sim_inputs: Dict[str, List[np.ndarray]],
    ):
        """
        Run Sequential MSE for all the layers of one level.

        :param model: Model the layers are in: the sim's, or one of its If branches.
        :param layers: Layers of the level.
        :param progress: Progress report of the run this group belongs to.
        :param sim_inputs: Input name -> its array per calibration sample, for every input of
            the nodes.
        """
        progress.start_phase("build")

        # Cache the initial min and max values
        initial_min_max = {}
        for layer in layers:
            init_min_val, init_max_val = self._get_min_and_max_for_candidate_selection(
                layer
            )
            initial_min_max[layer.node.name] = (init_min_val, init_max_val)
        # For now, we only expose "symqt" input symmetry.
        assert self.params.inp_symmetry == "symqt", (
            "Only symmetric quantsim inputs ('symqt') are supported."
        )
        total_loss = self._candidate_losses(
            model, layers, initial_min_max, sim_inputs, progress
        )
        self._select_and_freeze(layers, total_loss, initial_min_max, progress)

    def _candidate_losses(
        self,
        model: onnx_ir.Model,
        layers: List[SeqMseLayer],
        initial_min_max: Dict[str, Tuple[np.ndarray, np.ndarray]],
        sim_inputs: Dict[str, List[np.ndarray]],
        progress: SeqMseProgress,
    ) -> Dict[str, List[torch.Tensor]]:
        """
        Compute the loss of every candidate with the method params.loss_fn selects.

        :param model: Model the layers are in: the sim's, or one of its If branches.
        :param layers: Layers of the level.
        :param initial_min_max: Initial (min, max) per layer name.
        :param sim_inputs: Input name -> its array per calibration sample, for every input of
            the nodes.
        :param progress: Progress report of the run this group belongs to.
        :return: Loss of each candidate, in candidate order, per layer name.
        """
        if self.params.loss_fn in self._OUTPUT_LOSSES:
            return self._candidate_losses_by_inference(
                model,
                layers,
                initial_min_max,
                sim_inputs,
                progress,
                self._OUTPUT_LOSSES[self.params.loss_fn],
            )

        hessian_layers, fallback_layers = [], []
        for layer in layers:
            reason = self._hessian_unsupported_reason(layer)
            if reason is None:
                hessian_layers.append(layer)
                continue
            fallback_layers.append(layer)
            progress.notice_once(
                f"hessian fallback: {reason}",
                "SeqMSE: ops with %s are scored with the mse loss on their outputs instead of "
                "the hessian loss (first one: %s)",
                reason,
                display_name(layer.node),
            )
        total_loss = {}
        if fallback_layers:
            # Every input given is bound to the subgraph, which reads only these layers' inputs
            fallback_inputs = {
                layer.op_input_names[0]: sim_inputs[layer.op_input_names[0]]
                for layer in fallback_layers
            }
            total_loss.update(
                self._candidate_losses_by_inference(
                    model,
                    fallback_layers,
                    initial_min_max,
                    fallback_inputs,
                    progress,
                    torch.nn.functional.mse_loss,
                )
            )
        if hessian_layers:
            total_loss.update(
                self._candidate_losses_by_hessian(
                    model, hessian_layers, initial_min_max, sim_inputs, progress
                )
            )
        return total_loss

    def _hessian_unsupported_reason(self, layer: SeqMseLayer) -> Optional[str]:
        """
        Why the hessian loss cannot be computed for a layer.

        The hessian loss requires the layer output to be its cached input multiplied by its
        weight, with one input vector per output pixel or token.

        :param layer: Layer to check
        :return: Description of the unsupported property, or None if the layer is supported
        """
        node = layer.node
        weight, _ = get_weight_value(node)
        quantizer = self.sim.qc_quantize_op_dict[weight.name]

        # A disabled quantizer leaves the weight of the sim unquantized, which quantizing the
        # weight directly would not reflect.
        if not quantizer.enabled:
            return "a disabled weight quantizer"

        # The Hessian is built from the first cached input, which must be the one multiplied
        # with the weight. It is not for e.g. a Gemm with a constant A and a dynamic bias.
        if node.inputs[0].name != layer.op_input_names[0]:
            return "an input that is not cached as is"

        weight_shape = quantizer.tensor_quantizer_params.tensor_shape
        if node.op_type == "Conv":
            if any(dim != 1 for dim in weight_shape[2:]):
                return "a kernel larger than 1x1"
            if node.attributes.get_int("group", 1) != 1:
                return "groups"
            if node.attributes.get_string("auto_pad", "NOTSET") not in (
                "NOTSET",
                "VALID",
            ):
                return "auto_pad"
        else:
            if len(weight_shape) != 2:
                return "a weight that is not a matrix"
            if node.op_type == "Gemm" and node.attributes.get_int("transA", 0) != 0:
                return "transA"
            if weight is not node.inputs[1]:
                transpose = node.inputs[1].producer()
                if list(transpose.attributes.get_ints("perm", [1, 0])) != [1, 0]:
                    return "a weight transposed with a perm other than [1, 0]"

        # The Hessian of a block covers the input channels of the block
        block_size = quantizer.quant_info.blockSize
        block_axis = quantizer.quant_info.blockAxis % len(weight_shape)
        if block_size > 0 and block_axis != _input_channel_axis(node):
            return "blocks that are not along the input channels"
        return None

    def _candidate_losses_by_hessian(
        self,
        model: onnx_ir.Model,
        layers: List[SeqMseLayer],
        initial_min_max: Dict[str, Tuple[np.ndarray, np.ndarray]],
        sim_inputs: Dict[str, List[np.ndarray]],
        progress: SeqMseProgress,
    ) -> Dict[str, List[torch.Tensor]]:
        """
        Compute the loss of every candidate as dW H dW^T, where dW is the error of the
        candidate-quantized weight and H is the Hessian of the layer input, built once from the
        cached inputs. This equals the mse loss on the layer outputs (up to Gemm's alpha^2, the
        same for every candidate), without running the layers.

        :param model: Model the layers are in: the sim's, or one of its If branches.
        :param layers: Layers of the level that the hessian loss supports.
        :param initial_min_max: Initial (min, max) per layer name.
        :param sim_inputs: Input name -> its array per calibration sample, for every input of
            the nodes.
        :param progress: Progress report of the run this group belongs to.
        :return: Loss of each candidate, in candidate order, per layer name. The loss has the
            same layout as the one computed on the layer outputs.
        """
        progress.start_phase("build")
        # The sim's own quantizers of the weights, run in a session of their own, give exactly
        # the weights the sim computes with, on the device it runs on.
        quantized_names = [
            _weight_quantizer_output(model.graph, get_weight_name(layer.node))
            for layer in layers
        ]
        subgraph_path = self._split_onnx_graph([], quantized_names, model)
        total_loss = defaultdict(list)
        with self._create_session(subgraph_path) as session:
            device = get_torch_device(session)
            binding = session.io_binding()
            hessian_layers, hessians = [], {}
            for layer, name in zip(layers, quantized_names):
                quantizer = self.sim.qc_quantize_op_dict[get_weight_name(layer.node)]
                hessian_layer = _HessianLayer(layer, quantizer, device)
                hessian_layers.append(hessian_layer)
                binding.bind_output(
                    name=name,
                    device_type=device.type,
                    device_id=device.index or 0,
                    element_type=_onnx_element_type(hessian_layer.weight_dtype),
                    shape=hessian_layer.quantized.shape,
                    buffer_ptr=hessian_layer.quantized.data_ptr(),
                )

                # Layers reading the same input in the same way (e.g. q/k/v) share one Hessian
                key = hessian_layer.hessian_key
                if key not in hessians:
                    input_name, strides, pads, block_size = key
                    c_in = hessian_layer.weight_matrix.shape[1]
                    hessians[key] = zeros_hessian(c_in, block_size, device)
                    # Each sample is moved in its own dtype and converted on the device
                    for sample in sim_inputs[input_name]:
                        inp = _numpy_to_torch(sample).to(device)
                        accumulate_hessian(
                            hessians[key], input_as_rows(inp, strides, pads)
                        )
                hessian_layer.hessian = hessians[key]
            progress.start_phase("search")
            for candidate_index in range(self.params.num_candidates):
                self._set_candidates(layers, initial_min_max, candidate_index)
                session.run_with_iobinding(binding)

                for layer, hessian_layer in zip(layers, hessian_layers):
                    loss = hessian_layer.loss()
                    total_loss[layer.node.name].append(loss)

                # The losses run on the torch stream and the quantizers on the ORT one, so
                # the losses must finish before the next run overwrites the weights they read
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                _logger.debug("Finished candidate %d", candidate_index)

        return total_loss

    def _candidate_losses_by_inference(
        self,
        model: onnx_ir.Model,
        layers: List[SeqMseLayer],
        initial_min_max: Dict[str, Tuple[np.ndarray, np.ndarray]],
        sim_inputs: Dict[str, List[np.ndarray]],
        progress: SeqMseProgress,
        loss_fn: Callable,
    ) -> Dict[str, List[torch.Tensor]]:
        """
        Compute the reconstruction loss of every candidate by running the subgraph of the
        layers with full-precision and with candidate-quantized weights.

        :param model: Model the layers are in: the sim's, or one of its If branches.
        :param layers: Layers of the level.
        :param initial_min_max: Initial (min, max) per layer name.
        :param sim_inputs: Input name -> its array per calibration sample, for every input of
            the nodes.
        :param progress: Progress report of the run this group belongs to.
        :param loss_fn: Elementwise loss function applied to the fp and sim outputs.
        :return: Loss of each candidate, in candidate order, per layer name.
        """

        def _compute_loss(
            all_fp_outputs: List[torch.Tensor], all_sim_outputs: List[torch.Tensor]
        ) -> Dict[str, torch.Tensor]:
            """
            Helper function to compute reconstruction loss for ops at same level.

            :param all_fp_outputs: FP Outputs of all ops at same level
            :param all_sim_outputs: Sim Outputs of all ops at same level
            """
            candidate_loss = {}

            for i, layer in enumerate(layers):
                loss = self._compute_recon_loss(
                    all_fp_outputs[i], all_sim_outputs[i], layer, loss_fn
                )
                candidate_loss[layer.node.name] = loss

            return candidate_loss

        def _get_layer_io_names(layers: List[SeqMseLayer]):
            """
            Helper function to get the input and output names of subgraph.

            :param layers: Layers of the level.
            :return: Subgraph input and output names.
            """
            subgraph_inputs = []
            subgraph_outputs = []
            for layer in layers:
                subgraph_inputs.append(layer.op_input_names[0])
                subgraph_outputs.append(layer.op_output_names[0])

            subgraph_inputs = list(set(subgraph_inputs))
            return subgraph_inputs, subgraph_outputs

        subgraph_inp_names, subgraph_outs_names = _get_layer_io_names(layers)
        subgraph_path = self._split_onnx_graph(
            subgraph_inp_names, subgraph_outs_names, model
        )
        subgraph_model = onnx.load_model(subgraph_path, load_external_data=False)

        # Transform graph for bq/lpbq quantizers
        subgraph_model, sim_inputs, num_blocks = (
            self._transform_graph_for_block_quantization(subgraph_model, sim_inputs)
        )
        # Re-save transformed graph
        onnx.save_model(subgraph_model, subgraph_path)

        # Determine which axis carries the sequence dimension:
        #   3-D inputs (num_blocks, seq_len, block_size)  -> Linear BQ, chunk along dim 1
        #   4-D inputs (batch, c_in, 1,       seq_len)    -> Conv BQ,   chunk along dim 3
        first_input = next(iter(sim_inputs.values()))[0]
        chunk_dim = 3 if first_input.ndim == 4 else 1
        dataset_len = len(next(iter(sim_inputs.values())))

        with self._create_session(subgraph_path) as session:
            all_out_shapes, all_out_dtypes = self._infer_bq_output_shapes(
                session, subgraph_model, sim_inputs, num_blocks, chunk_dim, dataset_len
            )

            torch_device = get_torch_device(session)
            device_type = torch_device.type
            device_id = torch_device.index if torch_device.index is not None else 0

            output_names = [out.name for out in session.get_outputs()]

            # Sequence chunking splits sim_inputs along the sequence dimension so each
            # "batch" is a smaller chunk.
            chunk_size = _compute_seq_chunk_size(
                num_blocks,
                sim_inputs,
                all_out_shapes,
                all_out_dtypes,
                torch_device,
                chunk_dim,
            )
            if chunk_size is not None:
                progress.notice_once(
                    "sequence chunking",
                    "Large block-quantized outputs: chunking the sequence (first chunk_size=%d) "
                    "to fit both fp and quantized block outputs on the GPU.",
                    chunk_size,
                )
                _logger.debug("Sequence chunking with chunk_size=%d", chunk_size)
                sim_inputs, all_out_shapes, all_out_dtypes = _rechunk_seq_inputs(
                    sim_inputs, chunk_size, all_out_shapes, all_out_dtypes, chunk_dim
                )
                dataset_len = len(next(iter(sim_inputs.values())))

            # Store accumulated loss per layer across candidates
            total_loss = defaultdict(list)

            progress.start_phase("search")
            for candidate_index in range(self.params.num_candidates):
                self._set_candidates(layers, initial_min_max, candidate_index)

                # Initialize per layer loss accumulator
                accumulated_loss = defaultdict(lambda: 0)

                for batch_idx in range(dataset_len):
                    # Create OrtValues per batch and bind them immediately
                    # to avoid memory reuse issues in ORT
                    binding = session.io_binding()

                    # Bind all inputs
                    for name, data in sim_inputs.items():
                        inp_ort_value = _ortvalue_from_numpy(
                            data[batch_idx], device_type, device_id
                        )
                        binding.bind_input(
                            name=name,
                            device_type=device_type,
                            device_id=device_id,
                            element_type=_onnx_element_type(data[batch_idx].dtype),
                            shape=data[batch_idx].shape,
                            buffer_ptr=inp_ort_value.data_ptr(),
                        )

                    # Bind outputs dynamically
                    shared_outputs = []
                    for out_name, out_shape, out_dtype in zip(
                        output_names,
                        all_out_shapes[batch_idx],
                        all_out_dtypes[batch_idx],
                    ):
                        torch_dtype = map_np_dtype_to_torch(out_dtype)
                        shared_tensor = torch.empty(
                            out_shape, dtype=torch_dtype, device=torch_device
                        )
                        shared_outputs.append(shared_tensor)
                        binding.bind_output(
                            name=out_name,
                            device_type=device_type,
                            device_id=device_id,
                            element_type=_onnx_element_type(out_dtype),
                            shape=out_shape,
                            buffer_ptr=shared_tensor.data_ptr(),
                        )
                    # Run fp inference
                    with self._disable_subgraph_quantizers(subgraph_model):
                        session.run_with_iobinding(binding)
                    fp_outputs = [out.clone() for out in shared_outputs]

                    # Run sim inference
                    session.run_with_iobinding(binding)
                    sim_outputs = [out for out in shared_outputs]

                    batched_loss = _compute_loss(fp_outputs, sim_outputs)
                    for node_name, b_loss in batched_loss.items():
                        accumulated_loss[node_name] += b_loss

                    del binding, fp_outputs, sim_outputs, shared_outputs

                torch.cuda.empty_cache()

                # After all batches, append the accumulated loss for this candidate
                for node_name, loss in accumulated_loss.items():
                    total_loss[node_name].append(loss)

                _logger.debug(f"Finished candidate {candidate_index}")

        del sim_inputs

        return total_loss

    def _select_and_freeze(
        self,
        layers: List[SeqMseLayer],
        total_loss: Dict[str, List[torch.Tensor]],
        initial_min_max: Dict[str, Tuple[np.ndarray, np.ndarray]],
        progress: SeqMseProgress,
    ):
        """
        Pick the candidate with the lowest loss for each channel/block, then compute and freeze
        the corresponding parameter encodings.

        :param layers: Layers of the level.
        :param total_loss: Loss of each candidate, in candidate order, per layer name.
        :param initial_min_max: Initial (min, max) per layer name.
        :param progress: Progress report of the run this group belongs to.
        """
        progress.start_phase("finalize")
        results = []
        # Postprocessing (not vectorized)
        for layer in layers:
            loss = total_loss[layer.node.name]
            stacked_loss = torch.stack(
                loss, dim=0
            )  # Resulting shape depends on granularity: per-tensor and per-channel: (num_candidates, num_channels) and per-block: (num_candidates, num_channels, num_blocks)

            # Find the index of the minimum loss along the candidate axis (axis=0)
            best_indices = stacked_loss.min(0)[1]
            results.append(
                weight_result(
                    display_name(layer.node),
                    stacked_loss,
                    best_indices,
                    self.params.num_candidates,
                )
            )
            init_min, init_max = initial_min_max[layer.node.name]

            # Unsqueeze best_indices until it matches dim length of max_val
            while best_indices.ndim < init_max.ndim:
                best_indices = best_indices[..., None]
            best_indices = best_indices.cpu().numpy()

            # Use the best indices to compute corresponding best candidate min and max tensors
            best_min, best_max = self._get_candidate(best_indices, init_min, init_max)

            # Compute and freeze parameter encodings using best candidate
            self._compute_encoding_from_candidate(layer, best_min, best_max)
            self._freeze_encodings(layer)

        layer_names = [layer.node.name for layer in layers]
        _logger.debug(
            "Computed optimal parameter encodings for ops: %s",
            ", ".join(layer_names),
        )
        progress.end_group(results)

    @staticmethod
    def _infer_bq_output_shapes(
        session: OrtInferenceSession,
        subgraph_model: onnx.ModelProto,
        sim_inputs: Dict[str, List[np.ndarray]],
        num_blocks: int,
        chunk_dim: int,
        dataset_len: int,
    ):
        """
        Infer output shapes and dtypes for a block-quantized subgraph.

        For BQ subgraphs, uses a single-token probe along chunk_dim to avoid ORT's CUDA arena retaining a large allocation equal to the full
        grouped output size, then scales the probed shapes back to the full sequence length.

        :param session: ORT inference session for the subgraph.
        :param subgraph_model: ONNX model proto of the subgraph.
        :param sim_inputs: Dict mapping input name -> list of numpy arrays.
        :param num_blocks: Number of BQ blocks (0 means no block quantization).
        :param chunk_dim: Axis carrying the sequence dimension (1 for Linear BQ, 3 for Conv BQ).
        :param dataset_len: Number of dataset samples.
        :return: Tuple of (all_out_shapes, all_out_dtypes) each a list of length dataset_len.
        """
        first_input = next(iter(sim_inputs.values()))[0]

        if num_blocks > 0 and _has_unit_kernel_only(subgraph_model):
            slices = [slice(None)] * first_input.ndim
            slices[chunk_dim] = slice(None, 1)
            probe_input = {
                name: [arr_list[0][tuple(slices)]]
                for name, arr_list in sim_inputs.items()
            }
            probe_shapes, probe_dtypes = _infer_out_shapes_and_dtypes(
                session, probe_input
            )

            full_seq_len = first_input.shape[chunk_dim]
            scaled_shapes = [
                s[:chunk_dim] + (full_seq_len,) + s[chunk_dim + 1 :]
                for s in probe_shapes[0]
            ]
            all_out_shapes = [scaled_shapes] * dataset_len
            all_out_dtypes = [probe_dtypes[0]] * dataset_len
        else:
            all_out_shapes, all_out_dtypes = _infer_out_shapes_and_dtypes(
                session, sim_inputs
            )

        return all_out_shapes, all_out_dtypes

    def _split_onnx_graph(
        self,
        input_names: List[str],
        output_names: List[str],
        model: Optional[onnx_ir.Model] = None,
    ) -> str:
        """
        Splits the onnx graph from input names to output names. The subgraph references the
        external data of the saved model.

        NOTE: Unlike onnx.utils.Extractor, onnx_ir also keeps the producers of values that
        subgraph attributes (e.g. Scan bodies) read from the outer scope.

        :param input_names: input names of split graph
        :param output_names: output names of split graph
        :param model: Model to split: the sim's (default), or one of its If branches.
        :return: path to the subgraph
        """
        if model is None:
            model = self._ir_model
        graph = onnx_ir.convenience.extract(
            model.graph, list(input_names), list(output_names)
        )
        # ORT requires every graph input and output to have a type.
        for value in itertools.chain(graph.inputs, graph.outputs):
            if value.dtype is None:
                value.dtype = onnx_ir.DataType.from_numpy(
                    self.sim.activation_dtypes[value.name]
                )
        split = onnx_ir.Model(
            graph,
            ir_version=model.ir_version,
            functions=list(model.functions.values()),
        )
        with tempfile.NamedTemporaryFile(
            suffix=".onnx", dir=self._model_dir.name, delete=False
        ) as f:
            subgraph_path = f.name

        # self._ir_model's initializers reference model.onnx.data (written once in __init__),
        # so saving without external_data= writes only those references; keep splits in this
        # directory.
        onnx_ir.save(split, subgraph_path)
        return subgraph_path

    def _frontier_traversal(self, plan: FrontierPlan, names_to_optimize: List[str]):
        """
        Optimize the layers level by level, sampling each level's inputs with a
        BlockwiseSampler that advances a cache of the frontier tensors from one level to the
        next. A level is optimized on inputs computed with every earlier level frozen.

        :param plan: Frontier plan giving the levels to optimize and the tensors to sample
        :param names_to_optimize: Param quantizer names optimized by seq mse
        """
        progress = SeqMseProgress(
            [[layer.node for layer in level] for level in plan.all_levels() if level],
            num_candidates=self.params.num_candidates,
            num_batches=len(self._inputs),
            loss_fn=self.params.loss_fn,
            excluded=self._excluded_weight_names(),
        )
        may_update = functools.partial(
            _is_unfrozen, set(names_to_optimize), self.sim.qc_quantize_op_dict
        )

        # The summary still reports what was done if a group fails
        try:
            self._optimize(self._ir_model, plan, self._inputs, may_update, progress)
        finally:
            progress.finish()

    def _optimize(
        self,
        model: onnx_ir.Model,
        plan: FrontierPlan,
        inputs: List[Dict[str, np.ndarray]],
        may_update: Callable[[str], bool],
        progress: SeqMseProgress,
    ):
        """
        Optimize the layers of ``plan`` on ``model`` level by level. At an If step's level, each
        of its branches with layers is optimized the same way, as a model of its own, on the
        samples that take it.

        :param model: Model the plan is of: the sim's, or one of its If branches
        :param plan: Frontier plan of ``model``
        :param inputs: Samples of the inputs of ``model``
        :param may_update: Whether sequential MSE may still change an initializer's encodings
        :param progress: Progress report of the run
        """
        _logger.debug(
            "Frontier sampling plan of %s: %d levels, block inputs %s",
            model.graph.name,
            len(plan.levels),
            plan.block_inputs,
        )
        sampler = BlockwiseSampler(
            model,
            SamplingPlan(model.graph, plan.block_inputs, plan.block_outputs),
            inputs,
            self.sim.providers,
            may_update=may_update,
            session_options=self.sim._ort_session_options,  # pylint: disable=protected-access
        )
        for idx, (level, steps) in enumerate(zip(plan.levels, plan.if_steps)):
            progress.start_phase("cache inputs")
            samples = sampler.sample_block(idx)
            position = {name: i for i, name in enumerate(plan.block_inputs[idx])}
            # Each layer's subgraph is split on its first activation input
            sim_inputs = {
                layer.op_input_names[0]: [
                    sample[position[layer.op_input_names[0]]] for sample in samples
                ]
                for layer in level
            }
            branches = [
                (
                    step,
                    takes,
                    branch,
                    [
                        {
                            value.name: sample[position[value.name]]
                            for value in branch.model.graph.inputs
                        }
                        for sample in samples
                        if bool(sample[position[step.inputs[0]]].reshape(-1)[0])
                        == takes
                    ],
                )
                for step in steps
                for takes, branch in step.branches.items()
            ]
            del samples
            if level:
                self._run_seq_mse(model, level, progress, sim_inputs)
            # Free this level's inputs so the next level's sampling doesn't hold two levels
            del sim_inputs
            for step, takes, branch, branch_inputs in branches:
                if not branch_inputs:
                    raise RuntimeError(
                        f"No input sample runs {'then' if takes else 'else'}_branch of If "
                        f"node {step.node.name}, so sequential MSE can't optimize the weights "
                        "in it. Optimize with inputs that run every branch of every If, e.g. "
                        "for MoE experts, force every expert active."
                    )
                self._optimize(
                    branch.model, branch.plan, branch_inputs, may_update, progress
                )
            del branches

    def _frontier_plan(self) -> FrontierPlan:
        """Levels of the layers to optimize, and the tensors to sample for each level."""
        layers = find_layers(_sim_nodes(self.sim), self._nodes_to_exclude)
        layer_names = {layer.node.name for layer in layers}
        return plan_model(
            self._ir_model,
            layers,
            weighted_op_names=[
                node.name
                for node in _sim_nodes(self.sim)
                if is_supported_op(node) and node.name not in layer_names
            ],
        )

    def _excluded_weight_names(self) -> List[str]:
        """Names of the excluded ops sequential MSE would otherwise optimize."""
        excluded = set(self._nodes_to_exclude)
        return [
            node.name
            for node in _sim_nodes(self.sim)
            if node.name in excluded and is_supported_op(node)
        ]

    @contextmanager
    def _create_session(self, model: Union[onnx.ModelProto, str]):
        """
        Build and return onnxruntime inference session

        :param model: onnx model or path to onnx model
        :return: Session
        """
        try:
            session = OrtInferenceSession(
                model,
                self.sim.providers,
                session_options=self.sim._ort_session_options,
                path=self.sim._path,
                save_as_external_data=self.sim._use_external_data,
            )
            yield session
        finally:
            del session

    def _transform_graph_for_block_quantization(
        self, model: onnx.ModelProto, sim_inputs: Dict
    ):
        """
        Identifies BQ/LPBQ quantizers in the given subgraph and modifies the graph
        to compute block-wise reconstruction loss based on the detected quantization configurations.

        NOTE: If no BQ/LPBQ quantizers are found, the model is returned unchanged.

        Assumptions:
         - If block-wise quantizer(s) are found, all of them should be block-wise quantizers.
         - All block-wise quantizers in the subgraph must have the same `block_size` and `block_axis`.
         - The subgraph must either contain Conv ops or Gemm/MatMul ops, but not both.
         - With the above assumptions satisfied, graph transformation can be performed in a single pass
          across all the relevant ops in the subgraph.

        :param model: Model containing subgraph
        :return: Tuple of (modified model, sim_inputs, num_blocks).
                 num_blocks == 0  -> no BQ quantizers found; skip sequence chunking.
                 num_blocks > 0 for linear BQ: equals the first dimension of the transformed
                 sim_inputs (num_blocks, seq_len, block_size).
                 num_blocks == 1 for Conv BQ: sim_inputs are not reshaped, but
                 the grouped-conv output is large enough to require sequence chunking.
        """
        param_names = set(self.sim.param_names)

        quantizer_keys = [
            node.input[0]
            for node in model.graph.node
            if node.op_type == "QcQuantizeOp" and node.input[0] in param_names
        ]

        # Filter only weight quantizers
        quantizers = {
            name: self.sim.qc_quantize_op_dict[name]
            for name in quantizer_keys
            if self.sim.qc_quantize_op_dict[name].enabled
        }

        bq_quantizers = [
            quantizer
            for quantizer in quantizers.values()
            if quantizer.quant_info.blockSize > 0
        ]

        # Early exit if no block quantizers found
        if not bq_quantizers:
            return model, sim_inputs, 0

        # If some quantizers are block-wise and non block-wise raise an error
        # Add support later
        if len(quantizers) != len(bq_quantizers):
            raise NotImplementedError(
                f"Mixed usage of block-wise and non block-wise quantizers is not supported"
            )

        ref_block_size = bq_quantizers[0].quant_info.blockSize
        ref_block_axis = bq_quantizers[0].quant_info.blockAxis

        for quantizer in bq_quantizers[1:]:
            q_info = quantizer.quant_info
            if q_info.blockAxis != ref_block_axis or q_info.blockSize != ref_block_size:
                raise RuntimeError(
                    f"All block quantizers in the subgraph should have the same quantization configuration"
                )

        conv_ops = {"Conv"}
        linear_ops = {"MatMul", "Gemm"}

        op_types = {node.op_type for node in model.graph.node}
        has_conv = bool(op_types.intersection(conv_ops))
        has_linear = bool(op_types.intersection(linear_ops))

        if has_conv and has_linear:
            raise RuntimeError(f"Subgraph contains both Conv and linear ops.")

        # Transform graph only for block quantization
        if has_conv:
            modify_graph_with_grouped_conv(model, ref_block_size, ref_block_axis)
            # sim_inputs are not reshaped for Conv (no per-block input decomposition needed).
            # Return num_blocks=1 to trigger sequence chunking in _compute_seq_chunk_size;
            # the grouped-conv output shape (1, num_blocks*c_out, 1, seq_len)
            return model, sim_inputs, 1
        elif has_linear:
            sim_inputs = prepare_linear_inputs(sim_inputs, block_size=ref_block_size)
            modify_graph_with_grouped_linear(model, ref_block_size, ref_block_axis)
            # num_blocks is the first dimension of the transformed inputs
            # (num_blocks, seq_len, block_size).
            num_blocks = next(iter(sim_inputs.values()))[0].shape[0]
            return model, sim_inputs, num_blocks
        else:
            raise RuntimeError(f"Subgraph contains no conv or linear ops.")


class _HessianLayer:
    """What the hessian loss needs about a layer it supports."""

    def __init__(
        self, layer: SeqMseLayer, quantizer: QcQuantizeOp, device: torch.device
    ):
        """
        :param layer: Layer supported by the hessian loss
        :param quantizer: Quantizer of the weight of the layer
        :param device: Device to compute the loss on
        """
        node = layer.node
        weight_value, _ = get_weight_value(node)
        # The sim's graph shares its tensors with the sim's model, which the quantizer quantizes
        weight = static_tensor(weight_value).numpy()
        block_size = quantizer.quant_info.blockSize

        self.weight_dtype = weight.dtype
        # Every run of the quantizer writes the quantized weight into this tensor
        self.quantized = torch.empty(
            weight.shape, dtype=map_np_dtype_to_torch(weight.dtype), device=device
        )
        self.channel_axis = 1 - _input_channel_axis(node)
        # (C_out, C_in) in float32
        self.weight_matrix = weight_as_matrix(
            torch.from_numpy(weight.astype(np.float32)).to(device), self.channel_axis
        )
        # The loss on the outputs follows the layout of the weight encodings
        self.transpose_loss = (
            block_size > 0
            and quantizer.quant_info.blockAxis % weight.ndim < self.channel_axis
        )
        strides = pads = None
        if node.op_type == "Conv":
            num_spatial = weight.ndim - 2
            strides = tuple(node.attributes.get_ints("strides", [1] * num_spatial))
            pads = tuple(node.attributes.get_ints("pads", [0] * 2 * num_spatial))
        # Identifies the Hessian of the layer input
        self.hessian_key = (layer.op_input_names[0], strides, pads, block_size)
        # Hessian of the layer input, set once it is built
        self.hessian: Optional[torch.Tensor] = None

    def loss(self) -> torch.Tensor:
        """
        Loss of the candidate weight that the last run of the quantizer wrote into
        self.quantized.

        :return: Loss per output channel (C_out,), or per block (C_out, num_blocks), transposed
            if the weight encodings are laid out (num_blocks, C_out)
        """
        weight_error = (
            weight_as_matrix(self.quantized.float(), self.channel_axis)
            - self.weight_matrix
        )
        # Gemm scales the output error by alpha. That scales the loss of every candidate the
        # same, so it does not change which one is chosen and is left out.
        loss = hessian_loss(weight_error, self.hessian)
        return loss.T if self.transpose_loss else loss


def _weight_quantizer_output(graph: onnx_ir.Graph, weight_name: str) -> str:
    """
    Name of the output of the quantizer of a weight in a graph with quantizers. The output is
    given the dtype of the weight if it has none, which a graph output needs.

    :param graph: Graph with quantizers, e.g. the sim's model
    :param weight_name: Name of the weight
    :return: Name of the quantized weight
    """
    weight = graph.initializers[weight_name]
    for consumer in weight.consumers():
        if consumer.op_type == "QcQuantizeOp":
            output = consumer.outputs[0]
            if output.dtype is None:
                output.dtype = weight.dtype
            return output.name
    raise RuntimeError(f"No quantizer found for weight {weight_name}")


def _input_channel_axis(node: onnx_ir.Node) -> int:
    """
    Axis of the input channels in the stored weight layout of a MatMul, Gemm or Conv.

    :param node: Node with a weight
    :return: 1 for a Conv weight and a weight stored as (C_out, C_in), else 0
    """
    if node.op_type == "Conv":
        return 1
    _, is_transposed = get_weight_value(node)
    return 1 if is_transposed else 0


def _sim_nodes(sim: QuantizationSimModel) -> List[onnx_ir.Node]:
    """
    The nodes of the sim's model from before quantizers were inserted, which are named like its
    quantizers: the nodes the sim quantizes, so those of If branches only if it quantizes them.
    """
    # pylint: disable=protected-access
    graphs = _iterate_graphs_recursive_ir(
        sim.connected_graph.model.graph, include_if=sim._quantize_subgraphs
    )
    return [node for graph in graphs for node in graph]


@contextmanager
def _remove_session(sim: QuantizationSimModel):
    """
    Deletes sim.session for the duration of the context to save GPU memory. Rebuilds the session upon exiting.
    """
    try:
        del sim.session
        yield
    finally:
        sim._rebuild_session()  # pylint:disable = protected-access


@contextmanager
def _temporarily_disable_block_grouping(sim: QuantizationSimModel):
    """
    Set all grouped block quantizers to regular block-wise quantization for the duration of the context manager.

    NOTE: disabling scale quantization is equivalent to standard block-wise quantization, as each block has its own encodings.

    :param sim: QuantizationSimModel object
    """
    quantizers = [
        sim.qc_quantize_op_dict[name]
        for name in sim.param_names
        if sim.qc_quantize_op_dict[name].enabled
        and sim.qc_quantize_op_dict[name]._scale_quantizer is not None
    ]

    original_scale_quantizers = {
        quantizer: quantizer._scale_quantizer for quantizer in quantizers
    }

    try:
        for quantizer in quantizers:
            quantizer._scale_quantizer = None
        yield
    finally:
        for quantizer, original_scale_quantizer in original_scale_quantizers.items():
            quantizer._scale_quantizer = original_scale_quantizer


@contextmanager
def _use_min_max_quant_scheme(quantizers: List[QcQuantizeOp]):
    """
    Set the given quantizers to the min-max quant scheme for the duration of the context manager.

    NOTE: Sequential MSE derives encodings by passing exact candidate min/max values through the
          quantizer, which histogram-based schemes such as TF-Enhanced would distort.

    :param quantizers: Quantizers to be set to min-max
    """
    original_quant_schemes = {
        quantizer: quantizer.quant_scheme
        for quantizer in quantizers
        if quantizer.quant_scheme != QuantScheme.post_training_tf
        and not quantizer.is_encoding_frozen()
    }

    try:
        for quantizer in original_quant_schemes:
            quantizer.set_quant_scheme(QuantScheme.post_training_tf)
        yield

    finally:
        for quantizer, quant_scheme in original_quant_schemes.items():
            # set_quant_scheme discards the encodings, so carry over the ones computed under min-max.
            encodings = quantizer.get_encodings()
            was_frozen = quantizer.is_encoding_frozen()
            quantizer._is_encoding_frozen = False  # pylint: disable=protected-access
            quantizer.set_quant_scheme(quant_scheme)
            if encodings:
                quantizer.load_encodings(encodings)
            if was_frozen:
                quantizer.freeze_encodings()


def _has_unit_kernel_only(model: onnx.ModelProto) -> bool:
    """
    Return True if every Conv node in the model has all-ones kernel_shape (e.g. 1×1).

    The single-token probe used to infer output shapes assumes output_W == input_W, which
    only holds when the kernel does not reduce the spatial dimension.  Non-unit kernels
    (e.g. 3×3) change the output size, making the probe's scaled shapes incorrect.

    :param model: Model containing subgraph
    :return: True if every Conv has an all-ones kernel, False otherwise.
    """
    initializer_shapes = {
        init.name: list(init.dims) for init in model.graph.initializer
    }

    for node in model.graph.node:
        if node.op_type != "Conv":
            continue

        # Prefer the explicit kernel_shape attribute.
        kernel_shape = None
        for attr in node.attribute:
            if attr.name == "kernel_shape":
                kernel_shape = list(attr.ints)
                break

        if kernel_shape is None:
            # Fall back to the weight initializer: input[1] is the weight tensor,
            # whose shape is [C_out, C_in/group, *spatial_dims].
            if len(node.input) >= 2:
                weight_name = node.input[1]
                weight_dims = initializer_shapes.get(weight_name)
                if weight_dims is not None and len(weight_dims) >= 3:
                    kernel_shape = weight_dims[2:]

        if kernel_shape is None:
            # Cannot determine kernel shape — assume non-unit.
            return False

        if any(k != 1 for k in kernel_shape):
            return False

    return True


def _compute_seq_chunk_size(
    num_blocks: int,
    sim_inputs: Dict[str, List[np.ndarray]],
    all_out_shapes: List,
    all_out_dtypes: List,
    torch_device: torch.device,
    chunk_dim: int = 1,
) -> Optional[int]:
    """
    Compute the sequence chunk size needed to hold both fp and quantized block outputs for
    (BQ/LPBQ) subgraphs.

    :param num_blocks: Number of blocks.
                       0 means no block transformation was applied (chunking skipped).
    :param sim_inputs: Inputs dict.
    :param all_out_shapes: Per-batch list of output shapes.
    :param all_out_dtypes: Per-batch list of output dtypes.
    :param torch_device: PyTorch device.
    :param chunk_dim: Axis that represents the sequence dimension.
                      1 for 3-D Linear inputs (num_blocks, seq_len, block_size);
                      3 for 4-D Conv inputs (batch, c_in, 1, seq_len).
    :return: Chunk size (number of tokens per chunk), or None if chunking is not needed.
    """
    if num_blocks == 0 or torch_device.type != "cuda":
        return None

    # Bytes per token across all outputs.
    bytes_per_token = sum(
        int(np.prod(shape)) // shape[chunk_dim] * np.dtype(dtype).itemsize
        for shape, dtype in zip(all_out_shapes[0], all_out_dtypes[0])
    )
    if bytes_per_token == 0:
        return None

    free_mem, _ = torch.cuda.mem_get_info(torch_device)
    avail_mem = max(0, free_mem)

    # fp_outputs + sim_outputs + mse_loss(reduction='none') output are all alive simultaneously.
    # Unlike PyTorch SeqMSE (which processes one block at a time and uses factor 2)
    max_tokens = max(int(avail_mem * _GPU_ALLOC_MARGIN / (3 * bytes_per_token)), 1)

    # cuDNN uses int32 indexing, so each output tensor must contain at most
    # 2**31 - 1 elements.
    elems_per_token = max(
        int(np.prod(shape)) // shape[chunk_dim] for shape in all_out_shapes[0]
    )
    max_tokens = min(
        max_tokens,
        max(np.iinfo(np.int32).max // elems_per_token, 1),
    )

    first_input = next(iter(sim_inputs.values()))[0]
    seq_len = first_input.shape[chunk_dim]

    # Full sequence fits
    if max_tokens >= seq_len:
        return None

    return max_tokens


def _rechunk_seq_inputs(
    sim_inputs: Dict[str, List[np.ndarray]],
    chunk_size: int,
    all_out_shapes: List,
    all_out_dtypes: List,
    chunk_dim: int = 1,
) -> Tuple[Dict, List, List]:
    """
    Splits inputs along the sequence dimension into chunks of at most chunk_size tokens.
    Returns updated sim_inputs, all_out_shapes, and all_out_dtypes sized to match the chunks.

    :param sim_inputs: Inputs dict.
    :param chunk_size: Maximum number of tokens (seq_len steps) per chunk.
    :param all_out_shapes: Per-batch list of output shapes.
    :param all_out_dtypes: Per-batch list of output dtypes.
    :param chunk_dim: Axis that represents the sequence dimension.
                      1 for 3-D Linear inputs (num_blocks, seq_len, block_size);
                      3 for 4-D Conv inputs (batch, c_in, 1, seq_len).
    :return: Tuple of (new sim_inputs, new all_out_shapes, new all_out_dtypes).
    """
    new_sim_inputs: Dict[str, List[np.ndarray]] = {}
    for key, arr_list in sim_inputs.items():
        new_arr_list = []
        for arr in arr_list:
            splits = list(range(chunk_size, arr.shape[chunk_dim], chunk_size))
            new_arr_list.extend(np.array_split(arr, splits, axis=chunk_dim))
        new_sim_inputs[key] = new_arr_list

    # Derive per-chunk output shapes by replacing shape[chunk_dim] with the chunk seq_len.
    template_shapes = all_out_shapes[0]
    template_dtypes = all_out_dtypes[0]
    first_key = next(iter(new_sim_inputs))
    new_all_out_shapes = []
    new_all_out_dtypes = []
    for chunk_arr in new_sim_inputs[first_key]:
        chunk_seq_len = chunk_arr.shape[chunk_dim]
        new_all_out_shapes.append(
            [
                s[:chunk_dim] + (chunk_seq_len,) + s[chunk_dim + 1 :]
                for s in template_shapes
            ]
        )
        new_all_out_dtypes.append(template_dtypes)

    return new_sim_inputs, new_all_out_shapes, new_all_out_dtypes


def _ortvalue_from_numpy(
    array: np.ndarray, device_type: str, device_id: int
) -> onnxruntime.OrtValue:
    """
    Copy ``array`` to an OrtValue on the given device, as a buffer to bind by pointer.

    ``OrtValue.ortvalue_from_numpy`` rejects bfloat16 arrays, so those are copied as their
    raw bits; the bfloat16 element type is given when the buffer is bound.
    """
    if array.dtype == _BFLOAT16:
        array = np.ascontiguousarray(array).view(np.uint16)
    return onnxruntime.OrtValue.ortvalue_from_numpy(
        array, device_type=device_type, device_id=device_id
    )


def _infer_out_shapes_and_dtypes(
    session: OrtInferenceSession, data: Dict[str, List[torch.Tensor]]
) -> Tuple[List, List]:
    """

    Infers output shapes and data types for each batch of inputs using the provided ONNX Runtime session.

    This function runs the model on each batch of input tensors
    and collects the output shapes and dtypes for later use in output buffer allocation.

    TODO: Instead of running inference, just consider inspecting the graph for dynamic shapes.

    :param session: ORT inference session.
    :param data: Dictionary of input tensors.
    :return: List of output shapes and dtypes per batch of inputs.
    """
    dataset_len = len(next(iter(data.values())))
    all_out_shapes = []
    all_out_dtypes = []

    for batch_idx in range(dataset_len):
        input_batch = {name: array_list[batch_idx] for name, array_list in data.items()}
        outputs = _run_session_to_numpy(session, input_batch)
        all_out_shapes.append([out.shape for out in outputs])
        all_out_dtypes.append([out.dtype for out in outputs])
        del outputs

    return all_out_shapes, all_out_dtypes


def _collect_inputs(
    inputs: Iterable[Dict[str, np.ndarray]], input_names: List[str]
) -> List[Dict[str, np.ndarray]]:
    """
    The calibration samples, each a dict of every graph input.

    :param inputs: Calibration samples
    :param input_names: Names of the graph inputs
    :return: The samples, restricted to the graph inputs
    """
    samples = []
    for sample in inputs:
        if not isinstance(sample, dict):
            raise TypeError(
                f"Expected each input sample to be type `Dict[str, np.ndarray]` but got type {type(sample)}. "
                "To resolve this, ensure that `inputs` argument is type `Iterable[Dict[str, np.ndarray]]`"
            )
        for name in input_names:
            if name not in sample:
                raise ValueError(
                    f"All inputs to the graph must be present in the dataloader. {name} is missing in the dataloader"
                )
        samples.append({name: sample[name] for name in input_names})
    return samples


def _is_unfrozen(
    names_to_optimize: Collection[str],
    quantizer_dict: Dict[str, QcQuantizeOp],
    name: str,
) -> bool:
    """Whether sequential MSE may still change the encodings of the quantizer of ``name``."""
    return name in names_to_optimize and not quantizer_dict[name].is_encoding_frozen()
