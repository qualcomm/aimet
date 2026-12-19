# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=protected-access
import itertools
from functools import lru_cache
from dataclasses import dataclass
from typing import Callable
from pathlib import Path
import yaml
import torch
from torch._subclasses.fake_tensor import FakeTensor
import torch.fx.node

from aimet_torch.common.experimental.backends.schema import (  # pylint: disable=unused-import
    qtype as _qtype,
    OpSchema as _OpSchema,
    OpSignature as _OpSignature,
    Argument as _Argument,
    FixedRange as _FixedRange,
    EqualRange as _EqualRange,
)
from aimet_torch.experimental.export._utils import (
    _is_torch_ao_q_node,
    _is_torch_ao_dq_node,
    _is_torch_ao_qdq_node,
    _is_aimet_qdq_node,
    _get_aimet_qdq_module,
)
from aimet_torch.experimental.export.passes import (
    cleanup_duplicate_aimet_qdq_nodes,
    resolve_aimet_qdq_constraints,
)
from aimet_torch.quantization.affine.quantizer import (
    QuantizeDequantize,
    QuantizeDequantizePlaceholder,
)


@dataclass(frozen=True)
class FixedRange(_FixedRange):
    # Overwrite parent type hint
    arg: "Argument"

    def apply(self, qdq_nodes: dict["Argument", tuple[torch.fx.Node, ...]]):
        for qdq_node in qdq_nodes.get(self.arg, []):
            qdq_module = _get_aimet_qdq_module(qdq_node)

            if not qdq_module:
                # qdq_module=None indicatese this argument is not quantized.
                # Skip applying constraints
                return

            if not isinstance(
                qdq_module, (QuantizeDequantize, QuantizeDequantizePlaceholder)
            ):
                raise RuntimeError(
                    "Expected QuantizeDequantize or QuantizeDequantizePlaceholder, "
                    f"got {type(qdq_module)}"
                )

            if self.min is not None or self.max is not None:
                if isinstance(qdq_module, QuantizeDequantizePlaceholder):
                    raise RuntimeError(
                        "QuantizeDequantizePlaceholder doesn't support fixing min/max range."
                    )
                else:
                    qdq_module.set_range(self.min, self.max)
                    qdq_module.allow_overwrite(
                        min=self.min is None,
                        max=self.max is None,
                    )

            if self.zero_point is not None:
                symmetric_zero_point = round((qdq_module.qmin + qdq_module.qmax) / 2)

                if self.zero_point == symmetric_zero_point:
                    qdq_module.symmetric = True
                else:
                    # In theory, we could switch `qdq_module` into a scale-offset quantizer
                    # and fix offset to -zero_point, but we don't do it for the following reasons:
                    # 1. Scale-offset quantizer is not an officially documented feature
                    # 2. Fixing zero_point is practically only useful for symmetric quantization
                    raise ValueError(
                        f"Cannot fix zero_point={self.zero_point} for {self.arg.name}: "
                        f"only zero_point={symmetric_zero_point} is supported for "
                        f"qmin={qdq_module.qmin}, qmax={qdq_module.qmax}"
                    )


@dataclass(frozen=True)
class EqualRange(_EqualRange):
    # Overwrite parent type hint
    arg1: "Argument"
    arg2: "Argument"

    def apply(self, qdq_nodes: dict["Argument", tuple[torch.fx.Node, ...]]):
        qdq_nodes_1 = qdq_nodes.get(self.arg1, [])
        qdq_nodes_2 = qdq_nodes.get(self.arg2, [])

        for qdq_node_1, qdq_node_2 in itertools.product(qdq_nodes_1, qdq_nodes_2):
            if qdq_node_1 and qdq_node_2 and qdq_node_1.graph is not qdq_node_2.graph:
                raise RuntimeError(
                    "Cannot apply EqualRange constraint between nodes "
                    f"in different graphs: {qdq_node_1} and {qdq_node_2}"
                )

            qdq_module_1 = _get_aimet_qdq_module(qdq_node_1)
            qdq_module_2 = _get_aimet_qdq_module(qdq_node_2)

            if not qdq_module_1 and not qdq_module_2:
                # qdq_module=None indicatese this argument is not quantized.
                # Skip applying constraints
                return

            if (qdq_module_1 is None) != (qdq_module_2 is None):
                raise RuntimeError(
                    "Cannot apply EqualRange constraint between a quantized and a non-quantized argument"
                )

            # At this point, both qdq_module_1 and qdq_module_2 are not None
            if not (
                isinstance(qdq_module_1, QuantizeDequantize)
                and isinstance(qdq_module_2, QuantizeDequantize)
            ):
                raise RuntimeError(
                    f"Expected QuantizeDequantize, got {type(qdq_module_1)} and {type(qdq_module_2)}"
                )

            # torch.fx.Node's `target` attribute (str) indicates the name of nn.Module
            # associated with this node. Overwriting one node's `target` attribute with another's
            # will make them share the same underlying QuantizeDequantize module.
            qdq_node_1.target = qdq_node_2.target


@dataclass(frozen=True)
class qtype(_qtype):
    def instantiate_quantize_dequantize(
        self, input_shape: tuple[int, ...]
    ) -> QuantizeDequantize:
        if self.dtype.startswith("int"):
            bitwidth = int(self.dtype[3:])
            qmin = -(2 ** (bitwidth - 1))
            qmax = 2 ** (bitwidth - 1) - 1
        elif self.dtype.startswith("uint"):
            bitwidth = int(self.dtype[4:])
            qmin = 0
            qmax = 2**bitwidth - 1
        else:
            raise NotImplementedError

        if self.channel_axis is None:
            shape = ()
        else:
            shape = tuple(
                dim if axis == self.channel_axis else 1
                for axis, dim in enumerate(input_shape)
            )

        return QuantizeDequantize(
            shape=shape,
            qmin=qmin,
            qmax=qmax,
            # Symmetry will be overwritten later by FixedRange constraint
            symmetric=False,
        )


@dataclass(frozen=True)
class Argument(_Argument):
    # Overwrite parent type hint
    qtype: "qtype | None" = None


@dataclass(frozen=True)
class OpSignature(_OpSignature):
    # Overwrite parent type hint
    inputs: tuple[Argument, ...]
    outputs: tuple[Argument, ...]
    tag: str  # Name of the quantization profile (e.g. "w8a8", "w8a16", "a16")

    @classmethod
    @lru_cache(None)
    def allowed_tags(cls):
        return {
            "fp",
            "w4a16",
            "w8a8",
            "w8a16",
            "w16a16",
            "a8",
            "a16",
            "a8xa8",
            "a16xa8",
            "a16xa16",
        }


_affine_operators = {
    torch.ops.aten.conv1d.default,
    torch.ops.aten.conv2d.default,
    torch.ops.aten.conv3d.default,
    torch.ops.aten.conv_transpose1d.default,
    torch.ops.aten.conv_transpose2d.input,
    torch.ops.aten.conv_transpose3d.input,
    torch.ops.aten.linear.default,
}


@dataclass(frozen=True)
class OpSchema(_OpSchema):
    # Overwrite parent type hint
    signature: OpSignature

    def configure_node(self, node: torch.fx.Node):
        """
        Insert QuantizeDequantize or FloatQuantizeDequantize nodes as specified in the schema.

        For example, given aten::conv2d(input, weight, bias, ...) -> Tensor,

        Before:
            input --------->
            weight --------> conv2d --------> ...
            bias ---------->

        After:
            input --> QDQ ->
            weight -> QDQ -> conv2d -> QDQ -> ...
            bias ---> QDQ ->


        Args:
            node (torch.fx.Node): Main node to be configured.
                Corresponds to "conv2d" in the example above.

        Local Variables:
            target_node (torch.fx.Node): The node to which the QDQ will be attached.
                Corresponds to "input", "weight", "bias", and "conv2d" in the example above.
            qdq_node (torch.fx.Node): The newly created quantize-dequantize nodes,
                each of which is associated with one QuantizeDequantize module.
                Corresponds to the QDQ nodes in the example above.
            qdq_module (QuantizeDequantize | QuantizeDequantizePlaceholder):
                The QuantizeDequantize module associated with the qdq_node.
        """

        def replace(args, old: torch.fx.Node, new: torch.fx.Node):
            return torch.fx.node.map_arg(args, lambda arg: new if arg is old else arg)

        graph = node.graph

        if node.graph.owning_module:
            graph_module: torch.fx.GraphModule = node.graph.owning_module
        else:
            raise RuntimeError("Node is not part of a GraphModule")

        quantization_specs: dict[Argument, tuple[torch.fx.Node, ...]] = {
            # NOTE: One arg_spec can correspond to multiple target_nodes if
            # the argument is a tuple of tensors, as in aten::cat or aten::stack.
            arg_spec: target_nodes
            for arg_spec, arg in zip(self.signature.inputs, node.args)
            if (target_nodes := _as_tuple_of_nodes(arg)) is not None
        }

        if isinstance(node.meta["val"], (tuple, list)):
            # Node returns a list of tensors.
            # In this case, `node` will be followed by getitem nodes for each output tensor as below
            #
            #                              +-------> getitem --------> y0
            #   x -> node -> (y0, y1, y2) -+-------> getitem --------> y1
            #                              +-------> getitem --------> y2
            #                                  (`all_output_nodes`)
            all_output_nodes = list(node.users)
        else:
            all_output_nodes = [node]

        quantization_specs |= {
            arg_spec: (target_node,)
            for arg_spec, target_node in zip(self.signature.outputs, all_output_nodes)
        }

        for arg_spec, target_nodes in quantization_specs.items():
            if not arg_spec.qtype:
                # qtype=None indicates that the argument should not be quantized
                continue

            for target_node in target_nodes:
                if _is_torch_ao_dq_node(target_node):
                    # Input is already quantized; skip
                    #
                    # ----> dq -----------> conv2d
                    #  (`target_node`)     (`node`)
                    #
                    # NOTE: This is a temporary hack to avoid overwriting
                    # existing encoding of a partially quantized node.
                    # More robust solution is WIP
                    continue

                if all(_is_torch_ao_q_node(user) for user in target_node.users):
                    # Output is already quantized; skip
                    #
                    # -------> conv2d ---------------------> q
                    #  (`node` = `target_node`)     (`target_node.users`)
                    #
                    # NOTE: This is a temporary hack to avoid overwriting
                    # existing encoding of a partially quantized node.
                    # More robust solution is WIP
                    continue

                fake_input: FakeTensor = target_node.meta["val"]

                if not fake_input.is_floating_point():
                    continue

                qdq_module = arg_spec.qtype.instantiate_quantize_dequantize(
                    fake_input.shape
                )

                if (
                    node.target in _affine_operators
                    and arg_spec.role == "bias"
                    and qdq_module.bitwidth == 32
                ):
                    # Replace int32 bias quantizers with placeholder.
                    # Int32 bias qdq placeholders will not be simulated, but
                    # they will be exported as int32 encoding with scale derived
                    # from input and weight scale in export time.
                    qdq_module = QuantizeDequantizePlaceholder(qdq_module)

                qdq_module.to(fake_input.device)
                graph_module.add_module(f"{target_node.name}_qdq", qdq_module)

                with graph.inserting_after(target_node):
                    qdq_node = graph.call_module(
                        f"{target_node.name}_qdq", args=(target_node,)
                    )
                    qdq_node.meta["val"] = fake_input.clone().detach()

                for user in list(target_node.users):
                    if user is qdq_node:
                        continue

                    if _is_torch_ao_qdq_node(user):
                        continue

                    user.args = replace(user.args, old=target_node, new=qdq_node)
                    user.kwargs = replace(user.kwargs, old=target_node, new=qdq_node)

        self.apply_constraints(node)

    def apply_constraints(self, node: torch.fx.Node):
        qdq_nodes: dict[Argument, tuple[torch.fx.Node, ...]] = {
            arg_spec: _qdq_nodes
            for arg_spec, arg in zip(self.signature.inputs, node.args)
            if (_qdq_nodes := _as_tuple_of_nodes(arg)) is not None
            and all(_is_aimet_qdq_node(qdq_node) for qdq_node in _qdq_nodes)
        }

        if isinstance(node.meta["val"], (tuple, list)):
            # Node returns a list of tensors.
            # In this case, `node` will be followed by getitem nodes for each output tensor as below
            #
            #                                     +-------> getitem --------> QDQ -> y0
            #   x -> QDQ -> node -> (y0, y1, y2) -+-------> getitem --------> QDQ -> y1
            #                                     +-------> getitem --------> QDQ -> y2
            #                                         (`all_output_nodes`)
            all_output_nodes = list(node.users)
        else:
            all_output_nodes = [node]

        qdq_nodes |= {
            arg_spec: (qdq_node,)
            for arg_spec, output_node in zip(self.signature.outputs, all_output_nodes)
            if len(output_node.users) == 1
            and _is_aimet_qdq_node(qdq_node := next(iter(output_node.users)))
        }

        self._apply_fixed_range_constraints(qdq_nodes)
        self._apply_equal_range_constraints(qdq_nodes)

    def _apply_fixed_range_constraints(
        self, qdq_nodes: dict[Argument, tuple[torch.fx.Node, ...]]
    ):
        for constraint in self.value_constraints:
            if isinstance(constraint, FixedRange):
                constraint.apply(qdq_nodes)

    def _apply_equal_range_constraints(
        self, qdq_nodes: dict[Argument, tuple[torch.fx.Node, ...]]
    ):
        for constraint in self.value_constraints:
            if isinstance(constraint, EqualRange):
                constraint.apply(qdq_nodes)


class BackendDescription:
    def __init__(
        self,
        all_ops: set[OpSchema],
        name: str | None = None,
    ):
        self.name = name
        self.all_ops: dict[tuple[str, str], set[OpSchema]] = {}

        for schema in all_ops:
            signature = schema.signature
            key = (signature.domain, signature.op_type)
            self.all_ops.setdefault(key, set()).add(schema)

    def __repr__(self) -> str:
        return f"BackendDescription(name={self.name})"

    @classmethod
    def from_backend_id(cls, backend_id: str) -> "BackendDescription":
        with open(Path(__file__).parent / f"{backend_id}.yaml", "r") as f:
            yaml_config = yaml.safe_load(f)

        return cls.from_yaml(yaml_config)

    @classmethod
    def from_yaml(cls, yaml_config: dict) -> "BackendDescription":
        from aimet_torch.experimental.backends.parser import (
            parse_aten_op,
            merge_op_schemas,
        )

        all_ops: dict[str, set[OpSchema]] = {}

        # Parse wildcard first and overwrite it with specific ops later
        for op_entry in yaml_config["ops"]:
            if op_entry["op_type"] == "*":
                all_ops |= parse_aten_op(op_entry)

        for op_entry in yaml_config["ops"]:
            if op_entry["op_type"] != "*":
                all_ops |= parse_aten_op(op_entry)

        name = yaml_config.get("name", None)

        if "inherits" in yaml_config:
            parent_path = (Path(__file__).parent / yaml_config["inherits"]).resolve()
            with open(parent_path, "r") as f:
                parent_yaml_config = yaml.safe_load(f)

            parent = cls.from_yaml(parent_yaml_config)
            parent_ops: dict[str, set[OpSchema]] = {
                f"{domain}::{op_type}": schemas
                for (domain, op_type), schemas in parent.all_ops.items()
            }
            all_ops = merge_op_schemas(parent_ops, all_ops)

            if name is None:
                name = parent.name

        return cls(set.union(*all_ops.values()), name=name)

    def get_schema(self, op: torch._ops.OpOverload, tags: list[str]) -> OpSchema:
        """
        Get the schema for a given operator and a list of tags.

        Args:
            op (torch._ops.OpOverload): The operator for which to retrieve the schema.
            tags (list[str]): List of tags to match against the schema's tag, sorted in order of preference.
                Each tag can be one of "w8a16", "a16", "a16xa16", "a16xa8", etc.
        """
        domain, op_type = op.name().split("::")
        schemas = self.all_ops.get((domain, op_type), None)

        if not schemas:
            raise _OpNotFound(f"Op {op.name()} not found in backend {self.name}")

        for tag in tags:
            for schema in schemas:
                if schema.signature.tag == tag:
                    return schema

        raise _SchemaNotFound(
            f"Op {op.name()} found in backend {self.name}, "
            f"but no matching schema found for tags {tags}."
        )

    def configure(
        self,
        graph_module: torch.fx.GraphModule,
        qtzn_profile: str | dict[str, list[str]],
    ):
        """
        Configure graph module for quantization according to the backend description.

        Args:
            graph_module: The graph module to be configured.
            qtzn_profile: Quantization profile, which can be either:

                1. Name of a predefined quantization profile
                   e.g. "w8a8", "w8a16", "w16a16", ...

                2. Mapping from op types to desired kernel tags
                   e.g. {
                     "aten::linear": ["w8a16"],
                     "*":            ["w16a16", "a16"],
                   }

            target_backends: Target backends for the quantized model.
                The model will be configured to be portable across all specified backends.
        """
        if isinstance(qtzn_profile, str):
            qtzn_profile = get_qtzn_profile(qtzn_profile)

        matched_schemas: dict[torch.fx.Node, OpSchema] = {}
        op_not_found: set[torch._ops.OpOverload | str] = set()
        schema_not_found: set[torch._ops.OpOverload | str] = set()

        for node in graph_module.graph.nodes:
            if _is_aimet_qdq_node(node):
                continue

            if _is_torch_ao_qdq_node(node):
                continue

            if not isinstance(node.target, torch._ops.OpOverload):
                continue

            try:
                tags = qtzn_profile.get(node.target.name(), qtzn_profile["*"])
                schema: OpSchema = self.get_schema(node.target, tags)
                matched_schemas[node] = schema
            except _OpNotFound:
                op_not_found.add(node.target)
            except _SchemaNotFound:
                schema_not_found.add(node.target)

        if op_not_found or schema_not_found:
            self._throw_not_found_error(op_not_found, schema_not_found)

        for node, schema in matched_schemas.items():
            schema.configure_node(node)

        resolve_aimet_qdq_constraints(graph_module)
        cleanup_duplicate_aimet_qdq_nodes(graph_module)

    def _throw_not_found_error(
        self,
        op_not_found: set[torch._ops.OpOverload | str],
        schema_not_found: set[torch._ops.OpOverload | str],
    ):
        def listify(targets: set[torch._ops.OpOverload | str]) -> list[str]:
            return [
                f"  - {op_type}"
                for op_type in sorted(str(target) for target in targets)
            ]

        msg = []

        if op_not_found:
            msg += [
                "Following ops are not defined in quantization IR:",
                *listify(op_not_found),
            ]

        if schema_not_found:
            msg += [
                f"Following ops are supported in quantization IR, but no matching schema found for {self.name}:",
                *listify(schema_not_found),
            ]

        raise RuntimeError("\n".join(msg))


class _OpNotFound(RuntimeError): ...


class _SchemaNotFound(RuntimeError): ...


def _as_tuple_of_nodes(arg: torch.fx.node.Argument) -> tuple[torch.fx.Node, ...] | None:
    if isinstance(arg, torch.fx.Node):
        return (arg,)
    elif isinstance(arg, (list, tuple)) and all(
        isinstance(elem, torch.fx.Node) for elem in arg
    ):
        return tuple(arg)
    return None


_qtzn_profile_registry: dict[str, Callable[[], dict[str, list[str]]]] = {}


def register_qtzn_profile(name: str):
    """
    Decorator to register quantization profile.

    Args:
        name (str): Name of the quantization profile.
    """

    def decorator(func: Callable[[], dict[str, list[str]]]):
        if name in _qtzn_profile_registry:
            raise ValueError(f"Quantization profile '{name}' is already registered.")
        _qtzn_profile_registry[name] = func
        return func

    return decorator


def get_qtzn_profile(name: str) -> dict[str, list[str]]:
    """
    Get quantization profile by name.

    Args:
        name (str): Name of the quantization profile.

    Returns:
        dict[str, list[str]]: Quantization profile.
    """
    if name not in _qtzn_profile_registry:
        raise ValueError(f"Quantization profile '{name}' is not registered.")
    return _qtzn_profile_registry[name]()


@register_qtzn_profile("w8a8")
def w8a8():
    return {
        "*": ["w8a8", "a8", "a8xa8"],
    }


@register_qtzn_profile("w8a16")
def w8a16():
    return {
        "aten::conv1d": ["w8a16"],
        "aten::conv2d": ["w8a16"],
        "aten::conv3d": ["w8a16"],
        "aten::conv_transpose1d": ["w8a16"],
        "aten::conv_transpose2d": ["w8a16"],
        "aten::conv_transpose3d": ["w8a16"],
        "aten::linear": ["w8a16"],
        # HTP V69 or older don't support a16xa16 matmul. Fall back to a16xa8 in that case.
        "aten::mm": ["a16xa16", "a16xa8"],
        "aten::bmm": ["a16xa16", "a16xa8"],
        # HTP V69 or older don't support w16a16 batch/layer_norm
        "aten::_native_batch_norm_legit_no_training": ["w16a16", "w8a16"],
        "aten::native_layer_norm": ["w16a16", "w8a16"],
        "*": ["w16a16", "a16"],
    }


@register_qtzn_profile("w4a16")
def w4a16():
    return {
        "aten::conv1d": ["w4a16"],
        "aten::conv2d": ["w4a16"],
        "aten::conv3d": ["w4a16"],
        "aten::conv_transpose1d": ["w4a16"],
        "aten::conv_transpose2d": ["w4a16"],
        "aten::conv_transpose3d": ["w4a16"],
        "aten::linear": ["w4a16"],
        # HTP V69 or older don't support a16xa16 matmul. Fall back to a16xa8 in that case.
        "aten::mm": ["a16xa16", "a16xa8"],
        "aten::bmm": ["a16xa16", "a16xa8"],
        # HTP V69 or older don't support w16a16 batch/layer_norm
        "aten::_native_batch_norm_legit_no_training": ["w16a16", "w8a16"],
        "aten::native_layer_norm": ["w16a16", "w8a16"],
        "*": ["w16a16", "a16"],
    }


@register_qtzn_profile("w16a16")
def w16a16():
    return {
        # HTP V69 or older don't support a16xa16 matmul. Fall back to a16xa8 in that case.
        "aten::mm": ["a16xa16", "a16xa8"],
        "aten::bmm": ["a16xa16", "a16xa8"],
        # HTP V69 or older don't support w16a16 batch/layer_norm
        "aten::_native_batch_norm_legit_no_training": ["w16a16", "w8a16"],
        "aten::native_layer_norm": ["w16a16", "w8a16"],
        "*": ["w16a16", "a16"],
    }
