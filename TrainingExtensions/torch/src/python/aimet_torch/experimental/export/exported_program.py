# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=protected-access
from aimet_torch.common.utils import AimetLogger
from contextlib import ExitStack, contextmanager
from typing import Optional, Callable
import torch
from torch.export.graph_signature import TensorArgument
from torch.export import ExportedProgram
from aimet_torch.quantization.affine import QuantizeDequantize, AffineEncoding
from aimet_torch.experimental.export.export import _post_process
from aimet_torch.experimental.export._utils import (
    _remove_dangling_nodes,
    _eval_node,
    _insert_placeholder,
    _refresh_output_specs,
    _refresh_output_specs_ctx,
    _is_torch_ao_qdq_node,
    _is_aimet_qdq_node,
    _get_aimet_qdq_module,
)
from aimet_torch.experimental.export.qnn import _qnn_decompositions
from aimet_torch.experimental.backends import BackendDescription
from .passes.quantization import concretize_int32_bias_encodings


logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.Quant)


class AIMETExportedProgram(ExportedProgram):
    """
    Quantization-friendly ExportedProgram subclass for QNN.

    Conceptually,

                                 Export   (`torch.export`)
                                   |
                          ATen ... |
                                   |
                                   V
                                 Lower    (`from_exported_program`)
                                   |
    quantization-friendly ATen ... |
                                   |
                                   V
                                 Quantize (`compute_encodings`)
                                   |
                quantized ATen ... |
                                   |
                                   V
                                 Lower
                                   |
           quantized core ATen ... |
                                   |
                                   V
                                 (...)
    """

    backend_description: Optional[BackendDescription]

    @classmethod
    def from_exported_program(cls, ep: ExportedProgram) -> "AIMETExportedProgram":
        """
        Convert a PyTorch ExportedProgram to AIMETExportedProgram,
        lowering ATen IR to quantization-friendly IR for QNN
        """
        # Run QNN decompositions to perform post-export quantization based on QNN-friendly IR
        ep = cls._shallow_copy_as_subclass(ep)
        return ep.run_decompositions(_qnn_decompositions())

    def run_decompositions(
        self,
        decomp_table: Optional[dict[torch._ops.OperatorBase, Callable]] = None,
        decompose_custom_triton_ops: bool = False,
    ) -> "AIMETExportedProgram":
        ep = super().run_decompositions(decomp_table, decompose_custom_triton_ops)

        # super().run_decompositions() can ambiguate metadata of some constant nodes
        # that is useful for determining whether the constant originated from
        # Tensor or non-Tensor constant (numpy array, python scalar, etc) in the
        # original model. To avoid such ambiguity, restore the original metadata
        # of placeholder nodes from the original ExportedProgram.
        original_node_metadata = {
            node.name: node.meta
            for node in self.graph_module.graph.nodes
            if node.op == "placeholder"
        }
        for node in ep.graph_module.graph.nodes:
            orig_metadata = original_node_metadata.get(node.name)
            if orig_metadata is not None:
                node.meta.clear()
                node.meta.update(original_node_metadata[node.name])

        # super().run_decompositions returns the base ExportedProgram classs.
        # Cast it back to subclass to access additional methods and properties
        return self._shallow_copy_as_subclass(ep)

    @classmethod
    def _shallow_copy_as_subclass(cls, ep: ExportedProgram):
        """
        Cast a shallow-copy of PyTorch ExprotedProgram to aimet subclass
        """
        if type(ep) == cls:
            return ep

        new_ep = cls.__new__(cls)  # pylint: disable=no-value-for-parameter
        new_ep.__dict__ = ep.__dict__
        new_ep.backend_description = None
        return new_ep

    def configure(
        self,
        qtzn_profile: str | dict[str, list[str]],
        target_backends: str | set[str] = "htp_v69",
    ) -> "AIMETExportedProgram":
        """
        Configure AIMETExportedProgram for quantization with the given
        quantization profile and target backends.
        This method modifies the graph in-place.

        Args:
            qtzn_profile: Quantization profile, which can be either:

                1. Name of a predefined quantization profile
                   e.g. "w4a16", "w8a16", ...

                2. Mapping from op types to desired kernel tags
                   e.g. {
                     "aten::linear": ["w4a16"],
                     "*":            ["w16a16", "a16"],
                   }

            target_backends: Target backends for the quantized model.
                The model will be configured to be portable across all specified backends.

        Example:
            >>> ep.configure("w4a16", target_backends="htp_v69")
        """
        if isinstance(target_backends, str):
            target_backends = {target_backends}

        target_backends = set(target_backends)

        if not (target_backends <= {"htp_v69", "htp_v73"}):
            raise NotImplementedError(
                "Currently only 'htp_v69' and 'htp_v73' backends are supported. "
                f"Got {sorted(target_backends)}"
            )

        if len(target_backends) != 1:
            raise NotImplementedError(
                "Currently only one target backend is supported at a time. "
                f"Got {sorted(target_backends)}"
            )

        # Add QuantizeDequantize module after
        # every floating-point op whose output isn't already quantized.
        self.backend_description = BackendDescription.from_backend_id(
            target_backends.pop()
        )
        with _refresh_output_specs_ctx(self):
            self.backend_description.configure(self.graph_module, qtzn_profile)

        # TODO: Replace the following logging with more detailed diagnostics
        newly_added_qtzrs = [
            node.name
            for node in self.graph_module.graph.nodes
            if _is_aimet_qdq_node(node)
        ]

        logger.info(
            "Added and calibrated encodings for the following missing quantizers: %s",
            newly_added_qtzrs,
        )

        return self

    @contextmanager
    def compute_encodings(self):
        """
        Observe input/output of each quantized node and
        compute quantization encoding based on the observed statistics.
        While the control flow is yielded to the user,
        the user is expected to run forward passes with calibration dataset
        """
        # Quantizers that take static inputs (e.g. weight, bias)
        static_quantizers: dict[QuantizeDequantize, list[torch.Tensor]] = {}
        # Quantizers that take dynamic inputs (e.g. activation)
        dynamic_quantizers: set[QuantizeDequantize] = set()

        for node in self.graph.nodes:
            qdq = _get_aimet_qdq_module(node)

            if not qdq:
                continue

            inp, *_ = node.all_input_nodes
            static_input = self._get_static_tensor(inp)

            if static_input is None:
                dynamic_quantizers.add(qdq)
            else:
                static_quantizers.setdefault(qdq, []).append(static_input)

        for qdq, static_inputs in static_quantizers.items():
            if qdq in dynamic_quantizers:
                # Edge case: A tied quantizer can take static and dynamic at the same time.
                # For example:
                #
                #    (dynamic)
                #        x1 -> QDQ ->
                #                    cat -> ...
                #        x2 -> QDQ ->
                #    (static)
                #
                # In this case, treat the tied quantizer as dynamic.
                continue

            with qdq.compute_encodings():
                for static_input in static_inputs:
                    qdq(static_input)

        with ExitStack() as stack:
            for qdq in dynamic_quantizers:
                stack.enter_context(qdq._compute_encodings(passthrough=True))
            yield

    def finalize(self) -> "AIMETExportedProgram":
        """
        Finalize AIMETExportedProgram for export, inlining QuantizeDequantize.
        This method modifies the graph in-place.
        """
        # Concretize int32 bias encodings for quantized linear and conv ops
        concretize_int32_bias_encodings(self.graph_module)

        # Inline QuantizeDequantize modules into torch.ao Q/DQ operators
        # (torch.ops.quantized_decomposed.(de)quantize_per_*)
        self._inline_qdq()

        # Post-processing
        _post_process(self)
        self._fold_param_qantizers()
        _remove_dangling_nodes(self)
        return self

    @torch.no_grad()
    @_refresh_output_specs
    def _inline_qdq(self):
        """
        Inline AIMET QuantizeDequantize nodes into torch.ops.quantized_decomposed.(de)quantize_per_*
        """
        uncalibrated_qtzrs = [
            name
            for name, qtzr in self.graph_module.named_modules()
            if isinstance(qtzr, QuantizeDequantize) and not qtzr.is_initialized()
        ]

        if uncalibrated_qtzrs:
            raise RuntimeError(
                f"Following quantizers are not calibrated:\n{uncalibrated_qtzrs}\n"
                "Please make sure to run forward passes with "
                "calibration dataset inside the context manager."
            )

        for qdq_node in self.graph_module.graph.nodes:
            if _is_aimet_qdq_node(qdq_node):
                self._inline_aimet_qdq_node(qdq_node)

    def _inline_aimet_qdq_node(self, qdq_node: torch.fx.Node):
        """
        Inline AIMET QuantizeDequantize node by replacing it with canonical
        torch.ops.quantize_decomposed.quantize and dequantize nodes.
        """

        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        from aimet_torch.quantization.affine.backends.torch_builtins import _get_dtype

        qtzr = _get_aimet_qdq_module(qdq_node)
        if not isinstance(qtzr, QuantizeDequantize):
            raise RuntimeError(
                f"Node {qdq_node.name} is not an AIMET QuantizeDequantize node"
            )

        if not qtzr.is_initialized():
            raise RuntimeError(f"Quantizer {qdq_node.name} is not calibrated.")

        encoding: AffineEncoding = qtzr.get_encodings()
        scale = encoding.scale
        zero_point = -encoding.offset.to(torch.int32)
        qmin = encoding.qmin
        qmax = encoding.qmax
        dtype = _get_dtype(qmin, qmax)

        if scale.shape != zero_point.shape:
            raise ValueError(
                f"Scale and zero_point must have the same shape, "
                f"but got scale.shape={scale.shape} and zero_point.shape={zero_point.shape}"
            )

        if scale.dim() == zero_point.dim() == 0:
            q = torch.ops.quantized_decomposed.quantize_per_tensor.default
            dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default
            qtzn_args = (
                scale.item(),
                zero_point.item(),
                qmin,
                qmax,
                dtype,
            )
        else:
            non_singleton_axes = [
                axis for axis, dim in enumerate(scale.shape) if dim > 1
            ]
            if len(non_singleton_axes) > 1:
                raise NotImplementedError(
                    "Block-wise quantization is not supported yet"
                )
            else:
                (channel_axis,) = non_singleton_axes or [0]

            q = torch.ops.quantized_decomposed.quantize_per_channel.default
            dq = torch.ops.quantized_decomposed.dequantize_per_channel.default

            with self.graph.inserting_before(qdq_node):
                scale_node = _insert_placeholder(
                    self,
                    scale.flatten(),
                    node_name=f"{qdq_node.name}_scale",
                    tensor_name=f"{qdq_node.name}_scale",
                )
                zero_point_node = _insert_placeholder(
                    self,
                    zero_point.flatten(),
                    node_name=f"{qdq_node.name}_zero_point",
                    tensor_name=f"{qdq_node.name}_zero_point",
                )

            qtzn_args = (
                scale_node,
                zero_point_node,
                channel_axis,
                qmin,
                qmax,
                dtype,
            )

        (input_node,) = qdq_node.all_input_nodes

        with self.graph.inserting_after(qdq_node):
            q_node = self.graph.create_node(
                op="call_function",
                target=q,
                args=(*qdq_node.args, *qtzn_args),
                name=f"{input_node.name}_q",
            )
            q_node.meta["val"] = input_node.meta["val"].to(dtype, copy=True)
            q_node.meta["tensor_meta"] = _extract_tensor_metadata(q_node.meta["val"])

        with self.graph.inserting_after(q_node):
            dq_node = self.graph.create_node(
                op="call_function",
                target=dq,
                args=(q_node, *qtzn_args),
                name=f"{input_node.name}_dq",
            )
            dq_node.meta["val"] = input_node.meta["val"].clone()
            dq_node.meta["tensor_meta"] = _extract_tensor_metadata(dq_node.meta["val"])

        qdq_node.replace_all_uses_with(dq_node)
        self.graph.erase_node(qdq_node)

    def _get_static_tensor(self, node: torch.fx.Node) -> torch.Tensor | None:
        """
        Args:
            node: A placeholder node in the graph
        Returns:
            The static tensor value corresponding to the placeholder node
        """
        if node.op != "placeholder":
            return None

        try:
            param_name = next(
                input_spec.target
                for input_spec in self.graph_signature.input_specs
                if isinstance(input_spec.arg, TensorArgument)
                and input_spec.arg.name == node.name
            )
        except StopIteration:
            param_name = None

        if param_name is None:
            return None

        return self.state_dict.get(param_name, None)

    def _is_static_tensor(self, node: torch.fx.Node) -> bool:
        return self._get_static_tensor(node) is not None

    def _fold_param_qantizers(self):
        for node in self.graph_module.graph.nodes:
            if self._is_static_tensor(node):
                self._do_fold_param_qantizers(node)

    def _do_fold_param_qantizers(self, node: torch.fx.Node):
        if not self._is_static_tensor(node):
            raise RuntimeError

        if len(node.users) != 1:
            return

        (q,) = node.users

        if not _is_torch_ao_qdq_node(q):
            return

        if len(q.users) != 1:
            return

        (dq,) = q.users

        if not _is_torch_ao_qdq_node(dq):
            return

        Wq: torch.Tensor = _eval_node(dq.all_input_nodes[0], self)
        _, dtype_str = str(Wq.dtype).split(".")

        Wq_placeholder: torch.fx.Node = _insert_placeholder(
            self,
            val=Wq,
            node_name=f"{node.name}_{dtype_str}",
            tensor_name=f"{node.name}_{dtype_str}",
            consumers=[dq],
        )
        q.replace_all_uses_with(Wq_placeholder)
