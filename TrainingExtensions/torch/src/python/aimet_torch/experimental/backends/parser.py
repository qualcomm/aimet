# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import re
import torch
from torch._C import _jit_get_all_schemas

from aimet_torch.experimental.export.qnn import _qualcomm_aten_ir_ops
from aimet_torch.experimental.backends.schema import (
    qtype,
    OpSchema,
    OpSignature,
    Argument,
    FixedRange,
    EqualRange,
)


def _fullname(schema: torch.FunctionSchema) -> str:
    if schema.overload_name:
        return f"{schema.name}.{schema.overload_name}"
    else:
        return schema.name


_all_qualcomm_aten_function_schemas: dict[str, torch.FunctionSchema] = {}
_qualcomm_aten_ir_op_names = {op.name() for op in _qualcomm_aten_ir_ops()}
_all_qualcomm_aten_function_schemas = {
    _fullname(s): s
    for s in _jit_get_all_schemas()  # pylint: disable=not-an-iterable
    if _fullname(s) in _qualcomm_aten_ir_op_names
}
del _qualcomm_aten_ir_op_names, _qualcomm_aten_ir_ops


# fmt: off
_tensor_roles = {
    #                                    op_type | arg_name | role
    # -------------------------------------------------------------------
    (                              "aten::conv1d", "weight"): "weight",
    (                              "aten::conv1d", "bias"  ): "bias",
    (                              "aten::conv2d", "weight"): "weight",
    (                              "aten::conv2d", "bias"  ): "bias",
    (                              "aten::conv3d", "weight"): "weight",
    (                              "aten::conv3d", "bias"  ): "bias",
    (                    "aten::conv_transpose1d", "weight"): "weight",
    (                    "aten::conv_transpose1d", "bias"  ): "bias",
    (              "aten::conv_transpose2d.input", "weight"): "weight",
    (              "aten::conv_transpose2d.input", "bias"  ): "bias",
    (              "aten::conv_transpose3d.input", "weight"): "weight",
    (              "aten::conv_transpose3d.input", "bias"  ): "bias",
    (                              "aten::linear", "weight"): "weight",
    (                              "aten::linear", "bias"  ): "bias",
    ("aten::_native_batch_norm_legit_no_training", "weight"): "weight",
    ("aten::_native_batch_norm_legit_no_training", "bias"  ): "bias",
    (                       "aten::instance_norm", "weight"): "weight",
    (                       "aten::instance_norm", "bias"  ): "bias",
    (                   "aten::native_layer_norm", "weight"): "weight",
    (                   "aten::native_layer_norm", "bias"  ): "bias",
}
# fmt: on


def _is_tensor_type(arg: torch.Argument) -> bool:
    type_str = str(arg.type)
    return type_str in ("Tensor", "List[Tensor]", "Optional[Tensor]")


_VALUE_CONSTRAINT_ATTRS = {"min": float, "max": float, "zero_point": int}
_TYPE_CONSTRAINT_PATTERN = re.compile(r"^(?P<dtype>\w+)(?:\[(?P<attrs>.*)\])?$")
_ATTR_PATTERN = re.compile(r"^(?P<key>\w+)\s*[:=]\s*(?P<value>.+)$")


def parse_type_constraint(type_str: str) -> tuple[qtype, dict[str, float | int]]:
    """
    Parse a type constraint string that may embed a fixed value range and/or a fixed
    zero_point, e.g. "uint8[min=0.0, max=1.0]" or "int8[zero_point=0]", into the
    underlying qtype ("uint8"/"int8") and the embedded bounds
    ({"min": 0.0, "max": 1.0} or {"zero_point": 0}).

    This is because the internal dataclass `qtype` is only meant to describe
    the runtime data type of a tensor, and does not include any value range information.
    The value range information is instead represented by the `FixedRange` dataclass

    Args:
        type_str (str): The type constraint string to parse, e.g. "uint8[min=0.0, max=1.0]".

    Returns:
        tuple[qtype, dict[str, float | int]]: A tuple containing the parsed qtype and
        a dictionary of value constraints (min, max, and/or zero_point) if present.
    """
    match = _TYPE_CONSTRAINT_PATTERN.match(type_str.strip())
    if match is None:
        raise ValueError(f"Invalid type string: {type_str}")

    if not match.group("attrs"):
        return qtype.from_str(type_str), {}

    qtype_attrs = []
    bounds: dict[str, float | int] = {}
    for pair in match.group("attrs").split(","):
        pair = pair.strip()
        attr_match = _ATTR_PATTERN.match(pair)
        if attr_match is None:
            raise ValueError(
                f"Invalid attribute syntax {pair!r} in type string {type_str!r}"
            )

        key = attr_match.group("key")
        if key in _VALUE_CONSTRAINT_ATTRS:
            bounds[key] = _VALUE_CONSTRAINT_ATTRS[key](
                attr_match.group("value").strip()
            )
        else:
            qtype_attrs.append(pair)

    dtype = match.group("dtype")
    qtype_str = f"{dtype}[{', '.join(qtype_attrs)}]" if qtype_attrs else dtype
    return qtype.from_str(qtype_str), bounds


def _concretize_wildcard_type_constraint(
    aten_schema: torch.FunctionSchema,
    type_constraint: dict,
) -> dict:
    """
    Replace wildcard argument names in the type constraint with the actual argument
    names from the ATen schema. Any other explicit keys alongside the wildcard are
    treated as per-argument overrides of the wildcard-derived default.
    """
    if "*" not in type_constraint:
        return type_constraint

    wildcard_value = type_constraint["*"]
    concrete_type_constraint = {
        arg.name: wildcard_value if _is_tensor_type(arg) else None
        for arg in aten_schema.arguments
    }
    concrete_type_constraint |= {
        f"$ret[{i}]": wildcard_value if _is_tensor_type(ret) else None
        for i, ret in enumerate(aten_schema.returns)
    }
    overrides = {k: v for k, v in type_constraint.items() if k != "*"}
    concrete_type_constraint |= overrides
    return concrete_type_constraint


def _concretize_wildcard_tie_group(
    aten_schema: torch.FunctionSchema,
    tie_group: list[str],
) -> list[str]:
    """Replace wildcard argument name in the tie constraint with the actual argument names from the ATen schema."""
    if "*" not in tie_group:
        return tie_group

    if len(tie_group) > 1:
        raise ValueError(
            f"{_fullname(aten_schema)}: tie constraint {tie_group} contains a wildcard '*' "
            "and must not contain any other argument names"
        )

    concrete_input_names = [
        arg.name for arg in aten_schema.arguments if _is_tensor_type(arg)
    ]
    concrete_output_names = [
        f"$ret[{i}]"
        for i, ret in enumerate(aten_schema.returns)
        if _is_tensor_type(ret)
    ]
    return [
        *concrete_input_names,
        *concrete_output_names,
    ]


def _validate_against_aten_schema(
    aten_schema: torch.FunctionSchema,
    type_constraint: dict,
) -> None:
    expected_names = [
        *(arg.name for arg in aten_schema.arguments),
        *(f"$ret[{i}]" for i, _ in enumerate(aten_schema.returns)),
    ]
    actual_names = set(type_constraint.keys())

    if actual_names != set(expected_names):
        raise ValueError(
            f"{_fullname(aten_schema)}: argument names {sorted(actual_names)} do not match "
            f"torch FunctionSchema {expected_names}"
        )

    for arg in itertools.chain(aten_schema.arguments, aten_schema.returns):
        is_tensor_type = _is_tensor_type(arg)
        qtype_specified = type_constraint.get(arg.name)

        if not is_tensor_type and qtype_specified:
            raise ValueError(
                f"{_fullname(aten_schema)}: tensor {arg.name!r} (type: {arg.type}) is not a Tensor argument "
                f"and must not declare a qtype, got {type_constraint.get(arg.name)!r}"
            )


def merge_op_schemas(
    parent_ops: dict[str, set[OpSchema]], child_ops: dict[str, set[OpSchema]]
) -> dict[str, set[OpSchema]]:
    """
    Merge op schemas parsed from a child backend description into the op schemas of
    the backend description it "inherits" from.

    For an op_type defined in both ``parent_ops`` and ``child_ops``, schemas in
    ``child_ops`` take precedence over schemas in ``parent_ops`` that share the same
    quantization profile tag (e.g. "w8a16"), while schemas of other tags are carried
    over from ``parent_ops`` unchanged. An op_type defined in only one of the two
    mappings is carried over as-is.

    Args:
        parent_ops (dict[str, set[OpSchema]]): Op schemas of the inherited backend
            description, keyed by fully qualified op_type (e.g. "aten::linear").
        child_ops (dict[str, set[OpSchema]]): Op schemas defined in the inheriting
            backend description, keyed the same way as ``parent_ops``.

    Returns:
        dict[str, set[OpSchema]]: Merged op schemas.
    """
    merged = {op_type: set(schemas) for op_type, schemas in parent_ops.items()}

    for op_type, child_schemas in child_ops.items():
        child_tags = {schema.signature.tag for schema in child_schemas}
        inherited_schemas = {
            schema
            for schema in merged.get(op_type, set())
            if schema.signature.tag not in child_tags
        }
        merged[op_type] = inherited_schemas | child_schemas

    return merged


def parse_aten_op(op_entry: dict) -> dict[str, set[OpSchema]]:
    op_type_fullname = op_entry["op_type"]

    # Syntactic sugar: "op_a | op_b" expands to multiple op entries sharing the same constraints
    if "|" in op_type_fullname:
        schemas = {}
        for name in op_type_fullname.split("|"):
            schemas |= parse_aten_op({**op_entry, "op_type": name.strip()})
        return schemas

    # Wildcard: Match with all ATen ops
    if op_type_fullname == "*":
        schemas = {}
        for schema in _all_qualcomm_aten_function_schemas.values():
            schemas |= parse_aten_op({**op_entry, "op_type": _fullname(schema)})
        return schemas
    else:
        schemas = {op_type_fullname: set()}

    torch_schema = _all_qualcomm_aten_function_schemas.get(op_type_fullname)
    if torch_schema is None:
        raise ValueError(f"Unknown ATen op_type: {op_type_fullname!r}")

    input_names = [arg.name for arg in torch_schema.arguments]
    output_names = [f"$ret[{i}]" for i, _ in enumerate(torch_schema.returns)]

    value_constraints_config = op_entry.get("value_contraints") or {}
    tie_constraints = value_constraints_config.get("tie") or []

    for tag, type_constraint in op_entry["type_constraints"].items():
        if tag not in OpSignature.allowed_tags():
            raise ValueError(
                f"{op_type_fullname}: invalid quantization profile {tag!r}. "
                f"Allowed profiles are: {sorted(OpSignature.allowed_tags())}"
            )

        type_constraint = _concretize_wildcard_type_constraint(
            torch_schema, type_constraint
        )
        _validate_against_aten_schema(torch_schema, type_constraint)

        args = {}
        bounds_by_arg: dict[str, dict[str, float | int]] = {}
        for arg_name in itertools.chain(input_names, output_names):
            type_str = type_constraint.get(arg_name)
            if type_str:
                arg_qtype, bounds = parse_type_constraint(type_str)
                if bounds:
                    bounds_by_arg[arg_name] = bounds
            else:
                arg_qtype = None

            args[arg_name] = Argument(
                name=arg_name,
                qtype=arg_qtype,
                role=_tensor_roles.get((op_type_fullname, arg_name)),
            )

        value_constraints = tuple(
            FixedRange(
                arg=args[arg_name],
                min=bounds.get("min"),
                max=bounds.get("max"),
                zero_point=bounds.get("zero_point"),
            )
            for arg_name, bounds in bounds_by_arg.items()
        ) + tuple(
            EqualRange(arg1=args[arg1_name], arg2=args[arg2_name])
            for tie_group in tie_constraints
            for arg1_name, arg2_name in itertools.combinations(
                _concretize_wildcard_tie_group(torch_schema, tie_group), 2
            )
        )

        domain, op_type = op_type_fullname.split("::")
        inputs = tuple(args[name] for name in input_names)
        outputs = tuple(args[name] for name in output_names)
        signature = OpSignature(
            domain=domain,
            op_type=op_type,
            inputs=inputs,
            outputs=outputs,
            tag=tag,
        )
        schemas[op_type_fullname].add(
            OpSchema(signature=signature, value_constraints=value_constraints)
        )

    return schemas
