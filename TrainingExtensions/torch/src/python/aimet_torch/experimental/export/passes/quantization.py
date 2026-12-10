# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
"""
Collection of quantization-related graph passes
"""

from dataclasses import dataclass
from operator import getitem
import torch
from aimet_torch.quantization.affine.quantizer import (
    QuantizeDequantize,
    QuantizeDequantizePlaceholder,
)
from .._utils import _get_aimet_qdq_module


__all__ = [
    "cleanup_duplicate_aimet_qdq_nodes",
    "resolve_aimet_qdq_constraints",
    "concretize_int32_bias_encodings",
]


def cleanup_duplicate_aimet_qdq_nodes(gm: torch.fx.GraphModule):
    """
    Clean up adjacent QDQ nodes associated with identical QuantizeDequantize object

    Before:
        ... ---> q1 ---> q2 -> ...
               (qdq1)  (qdq1)
    After:
        ... ---> q1 --> ...
               (qdq1)

    where  q1  denotes qdq1 node "q" associated with QuantizeDequantize nn.Module "qdq1"
         (qdq1)
    """
    q1: torch.fx.Node
    q2: torch.fx.Node
    qdq1: QuantizeDequantize | None
    qdq2: QuantizeDequantize | None

    for q2 in gm.graph.nodes:
        if not (qdq2 := _get_aimet_qdq_module(q2)):
            continue

        q1, *_ = q2.all_input_nodes

        if not (qdq1 := _get_aimet_qdq_module(q1)):
            continue

        if qdq1 is qdq2:
            q2.replace_all_uses_with(q1)

    gm.graph.eliminate_dead_code()
    gm.recompile()
    gm.delete_all_unused_submodules()


def resolve_aimet_qdq_constraints(gm: torch.fx.GraphModule, reverse: bool = False):
    """
    Resolve constraints of two adjacent QuantizeDequantize nodes.

    When two adjacent QDQ nodes are both constrained, they can't be deduplicated
    simply by dropping one of them.
    Instead, the two constrained QDQ nodes should be properly "resolved"
    to minimize unnecessary requantization while preserving both constraints

    Example 1. qdq1 tied / qdq2 tied

        Before:
            qdq1 -> maxpool -> qdq1 -> qdq2 -+
                                             +-> cat -> qdq2 ->
                                ... -> qdq2 -+

        After:
            qdq2 -> maxpool -> qdq2 -> qdq2 -+
                                             +-> cat -> qdq2 ->
                                ... -> qdq2 -+

        Replaced qdq1 with qdq2.
        This removes unnecessary requantization from qdq1 to qdq2,
        while preserving the tie constraints of both maxpool and cat

    Example 2. qdq1 fixed / qdq2 tied

        Before:
                      [0, 1]
            softmax -> qdq1 -> qdq2 -+
                                     +-> cat -> qdq2 ->
            sigmoid -> qdq3 -> qdq2 -+
                      [0, 1]

        After:
                      [0, 1]  [0, 1]
            softmax -> qdq1 -> qdq1 -+
                                     +-> cat -> qdq1 ->
            sigmoid -> qdq1 -> qdq1 -+         [0, 1]
                      [0, 1]  [0, 1]

        Replaced qdq2 with qdq1.
        This removes unnecessary requantization from qdq1 to qdq2,
        while preserving all the constraints of softmax, sigmoid, and cat


    Args:
        gm: The GraphModule to be modified in-place
        reverse: If True, the graph is traversed in reverse topological order.

    Preconditions:
        The graph is in "canonical form" representation,
        where every qdq node is in the following form:
            input_provider -> qdq -> user

        where exactly one of the following is true:
            - `input_provider` is graph input or another qdq node
            - `user` is a graph output or another qdq node

        e.g. (graph_in) -> qdq1 -> conv2d -> qdq2 -> qdq3 -> softmax -> qdq4 -> (graph_out)
    """
    module_to_nodes: dict[QuantizeDequantize, set[torch.fx.Node]] = {}
    for node in gm.graph.nodes:
        if qdq := _get_aimet_qdq_module(node):
            module_to_nodes.setdefault(qdq, set()).add(node)

    encoding_domains: dict[QuantizeDequantize, EncodingDomain] = {
        qdq: EncodingDomain.from_qdq_nodes(qdq_nodes)
        for qdq, qdq_nodes in module_to_nodes.items()
    }
    del module_to_nodes

    node_qdq1: torch.fx.Node
    node_qdq2: torch.fx.Node
    qdq1: QuantizeDequantize | None
    qdq2: QuantizeDequantize | None

    all_nodes = gm.graph.nodes

    if reverse:
        all_nodes = reversed(all_nodes)

    for node_qdq2 in all_nodes:
        if not (qdq2 := _get_aimet_qdq_module(node_qdq2)):
            continue

        node_qdq1, *_ = node_qdq2.all_input_nodes

        if not (qdq1 := _get_aimet_qdq_module(node_qdq1)):
            continue

        if qdq1 is qdq2:
            continue

        # Can't resolve if qdq1 and qdq2 have different settings
        if _get_setting(qdq1) != _get_setting(qdq2):
            continue

        # GLOSSARY
        #   "range-preserving op"
        #     A function f is a range-preserving op <-> Range(f(x)) ⊆ Range(x)
        #     e.g. relu, maxpool, reshape, concat, split, etc.
        #
        #   "encoding domain"
        #     Encoding domain is a subgraph that is governed by one encoding
        #     and only consists of zero or more range-preserving ops.
        #     For example:
        #
        #             qdq_i's encoding domain
        #           ┌─────────────────────────┐
        #           │                +-> qdq_i│-> ...
        #     ... ->│qdq_i -> split -+        │
        #           │                +-> qdq_i│-> ...
        #           └─────────────────────────┘
        #
        #   "encoding switch"
        #     An encoding switch occurs at the boundary of two encoding domains.
        #
        #      qdq1's encoding domain
        #     ┌────────────────────────┐
        #     │                +-> qdq1│           qdq2's encoding domain
        #     │qdq1 -> split -+        │          ┌────────────────────────┐
        #     │                +-> qdq1│─────────>│qdq2 -+                 │
        #     └────────────────────────┘ (switch) │      +-> concat -> qdq2│
        #                                         │qdq2 -+                 │
        #                                         └────────────────────────┘
        #
        # OPTIMIZATION GOAL
        #   Remove unnecessary encoding switches wherever possible.
        #   Removing unnecessary encoding switches is strictly good for both
        #   accuracy and performance, as (qdq2∘qdq1)(x) will only increase
        #   quantization error and runtime cost compared to qdq1(x) or qdq2(x).
        qdq1_domain = encoding_domains[qdq1]
        qdq2_domain = encoding_domains[qdq2]
        winner = None

        if not _is_value_constrained(qdq2):
            if all(
                (provider_module := _get_aimet_qdq_module(input_provider_node))
                and _are_equal(encoding_domains[provider_module], qdq1_domain)
                for qdq2_domain_input_node in qdq2_domain.input_nodes
                for input_provider_node in qdq2_domain_input_node.all_input_nodes
            ):
                # Encoding switch to qdq2 only occurs in the form of (qdq2∘qdq1)
                # In other words, qdq2's only role is adding more quantization error
                # to the output of qdq1.
                #
                #   qdq1 domain        qdq2 domain
                # ┌─────────────┐    ┌─────────────┐
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # │qdq1 ... qdq1│─┐  └───────┐ qdq2│
                # └─────────────┘ └─> ...    └─────┘
                #
                # Decision: Absorb qdq2 domain into qdq1 domain
                #
                #             qdq1 domain
                # ┌────────────────────────────────┐
                # │qdq1 ...                ... qdq1│
                # │qdq1 ...     ┌────┐     ... qdq1│
                # │qdq1 ... qdq1│─┐  └───────┐ qdq1│
                # └─────────────┘ └─> ...    └─────┘
                winner = qdq1
            else:
                # Otherwise, can't merge.
                # The effect of replacing qdq1 with qdq2 or vice versa
                # stretches beyond the connections between qdq1 and qdq2.
                #
                #   qdq1 domain
                # ┌─────────────┐ ┌─> qdq3
                # │qdq1 ... qdq1│─┘  ┌─────────────┐
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # └─────────────┘ ┌─>│qdq2 ... qdq2│
                #           qdq4 ─┘  └─────────────┘
                #                      qdq2 domain
                pass

        if not winner and not _is_value_constrained(qdq1):
            if all(
                (user_module := _get_aimet_qdq_module(user_node))
                and _are_equal(encoding_domains[user_module], qdq2_domain)
                for qdq1_domain_output_node in qdq1_domain.output_nodes
                for user_node in qdq1_domain_output_node.users
            ):
                # Encoding switch from qdq1 only occurs in the form of (qdq2∘qdq1)
                # In other words, qdq1's only role is adding quantization error
                # only to be overwritten by qdq2.
                #
                #   qdq1 domain        qdq2 domain
                # ┌─────────────┐    ┌─────────────┐
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # └─────────────┘ ┌─>│qdq2 ... qdq2│
                #             ... ┘  └─────────────┘
                #
                # Decision: Absorb qdq1 domain into qdq2 domain
                #
                #            qdq2 domain
                # ┌────────────────────────────────┐
                # │qdq2                        qdq2│
                # │qdq2         ┌────┐         qdq2│
                # └─────────────┘ ┌─>│qdq2 ... qdq2│
                #             ... ┘  └─────────────┘
                winner = qdq2
            else:
                # Otherwise, can't merge.
                # The effect of replacing qdq1 with qdq2 or vice versa
                # stretches beyond the connections between qdq1 and qdq2.
                #
                #   qdq1 domain
                # ┌─────────────┐ ┌─> qdq3
                # │qdq1 ... qdq1│─┘  ┌─────────────┐
                # │qdq1 ... qdq1│───>│qdq2 ... qdq2│
                # └─────────────┘ ┌─>│qdq2 ... qdq2│
                #           qdq4 ─┘  └─────────────┘
                #                      qdq2 domain
                pass

        if not winner:
            # If qdq1 and qdq2 are already fixed to the same encoding,
            # we can always trivially replace one with the other
            if _are_equal(qdq1_domain, qdq2_domain):
                winner = qdq1

        if not winner:
            continue

        del encoding_domains[qdq1]
        del encoding_domains[qdq2]

        target_module_name = node_qdq1.target if winner is qdq1 else node_qdq2.target

        for node in (
            all_qdq_nodes := qdq1_domain.all_qdq_nodes | qdq2_domain.all_qdq_nodes
        ):
            node.target = target_module_name

        encoding_domains[winner] = EncodingDomain.from_qdq_nodes(all_qdq_nodes)

    gm.graph.eliminate_dead_code()
    gm.recompile()
    gm.delete_all_unused_submodules()


def _is_value_constrained(qdq: QuantizeDequantize) -> bool:
    """
    Return True if qdq's encoding is fully or partially constrained.

    An encoding is partially constrained if one of (min, max, scale, or offset) is fixed.
    An encoding is fully constrained if two of (min, max, scale, and offset) are fixed.
    Note that vector (min, max, scale, offset) has only 2 degrees of freedom;
    once any two elements are fixed, the other two are automatically determined.
    """
    min_fixed = qdq.is_initialized("min") and not qdq.is_overwrite_allowed("min")
    max_fixed = qdq.is_initialized("max") and not qdq.is_overwrite_allowed("max")

    # Currently, there is no way to fix scale in AIMET.
    scale_fixed = False
    # Symmetry is a constraint on zero_point, where
    #   zero_point == 0                ... if signed
    #   zero_point == 2^(bitwidth-1)   ... if unsigned
    offset_fixed = qdq.symmetric

    return min_fixed or max_fixed or scale_fixed or offset_fixed


def _get_setting(qdq: QuantizeDequantize):
    """
    Return a tuple of settings that determine the encoding of qdq
    """
    return (
        qdq.shape,
        qdq.qmin,
        qdq.qmax,
        qdq.block_size,
        qdq.zero_point_shift,
    )


def _are_equal(qdq1_domain: "EncodingDomain", qdq2_domain: "EncodingDomain") -> bool:
    """
    Return True if qdq1 domain and qdq2 domain have the same encoding.
    """
    qdq1 = qdq1_domain.module
    qdq2 = qdq2_domain.module

    # Edge case: if qdq1 and qdq2 are the same object, they are equal
    # even if they are not initialized yet
    if qdq1 is qdq2:
        return True

    # Encodings are only comparable if qdq1 and qdq2 have the same settings
    if _get_setting(qdq1) != _get_setting(qdq2):
        return False

    # qdq1 and qdq2 are set to the same encoding
    if bool(
        (qdq1_encoding := qdq1.get_encodings())
        and (qdq2_encoding := qdq2.get_encodings())
        and torch.allclose(qdq1_encoding.scale, qdq2_encoding.scale)
        and torch.equal(qdq1_encoding.offset, qdq2_encoding.offset)
    ):
        return True

    qdq1_is_fixed = _is_value_constrained(qdq1)
    qdq2_is_fixed = _is_value_constrained(qdq2)

    if qdq1_is_fixed != qdq2_is_fixed:
        # Only one of qdq1 and qdq2 is constrained; not equal
        return False

    if qdq1_is_fixed and qdq2_is_fixed and not _are_equally_constrained(qdq1, qdq2):
        # qdq1 and qdq2 are both partially constrained with different constraints; not equal
        return False

    qdq1_domain_input_providers: set[QuantizeDequantize | torch.fx.Node] = {
        qdq_module
        if (qdq_module := _get_aimet_qdq_module(input_provider))
        else input_provider
        for qdq1_domain_input_node in qdq1_domain.input_nodes
        for input_provider in qdq1_domain_input_node.all_input_nodes
    }
    qdq2_domain_input_providers: set[QuantizeDequantize | torch.fx.Node] = {
        qdq_module
        if (qdq_module := _get_aimet_qdq_module(input_provider))
        else input_provider
        for qdq2_domain_input_node in qdq2_domain.input_nodes
        for input_provider in qdq2_domain_input_node.all_input_nodes
    }

    # At this point, qdq1 and qdq2 are either
    #   a) both unconstrained or
    #   b) both partially constrained under the same constraint (e.g. min=0 or symmetric=True)
    #
    # In this case, qdq1 and qdq2 will get the same encoding if one of the following is true:
    return (
        # 1. qdq1 and qdq2 take inputs from the exactly same set of nodes
        #
        #            [symm]
        #         +-> qdq1
        #   qdq3 -+
        #         +-> qdq2
        #            [symm]
        qdq1_domain_input_providers == qdq2_domain_input_providers
        # 2. qdq1 is the only input provider of qdq2, or vice versa
        #
        #   qdq1 -> qdq2   or   qdq2 -> qdq1
        #  [symm]  [symm]      [symm]  [symm]
        or qdq2_domain_input_providers == {qdq1}
        or qdq1_domain_input_providers == {qdq2}
    )


def _are_equally_constrained(
    qdq1: QuantizeDequantize, qdq2: QuantizeDequantize
) -> bool:
    # Encodings are only comparable if qdq1 and qdq2 have the same settings
    if _get_setting(qdq1) != _get_setting(qdq2):
        return False

    if qdq1.symmetric != qdq2.symmetric:
        return False

    qdq1_fixed_min = (
        qdq1.min
        if qdq1.is_initialized("min") and not qdq1.is_overwrite_allowed("min")
        else None
    )
    qdq2_fixed_min = (
        qdq2.min
        if qdq2.is_initialized("min") and not qdq2.is_overwrite_allowed("min")
        else None
    )

    match qdq1_fixed_min, qdq2_fixed_min:
        case None, None:
            pass
        case _, None:
            return False
        case None, _:
            return False
        case _, _:
            if not torch.allclose(qdq1_fixed_min, qdq2_fixed_min):
                return False

    qdq1_fixed_max = (
        qdq1.max
        if qdq1.is_initialized("max") and not qdq1.is_overwrite_allowed("max")
        else None
    )
    qdq2_fixed_max = (
        qdq2.max
        if qdq2.is_initialized("max") and not qdq2.is_overwrite_allowed("max")
        else None
    )

    match qdq1_fixed_max, qdq2_fixed_max:
        case None, None:
            pass
        case _, None:
            return False
        case None, _:
            return False
        case _, _:
            if not torch.allclose(qdq1_fixed_max, qdq2_fixed_max):
                return False

    return True


@dataclass(frozen=True)
class EncodingDomain:
    module: QuantizeDequantize
    input_nodes: frozenset[torch.fx.Node]
    output_nodes: frozenset[torch.fx.Node]
    all_qdq_nodes: frozenset[torch.fx.Node]

    @classmethod
    def from_qdq_nodes(
        cls, qdq_nodes: set[torch.fx.Node] | frozenset[torch.fx.Node]
    ) -> "EncodingDomain":
        """
        Return the input and output nodes of qdq's encoding domain.

        For example, given an encoding domain as below:

                     ┌─────────────┐
        provider_0 ->│q0 ...     q2│-> user_0
        provider_1 ->│q1 ...     q3│-> user_1
                     └───────┐   q4│-> user_2
                             └─────┘

        q0, q1 are the input nodes of the encoding domain
        q2, q3, q4 are the output nodes of the encoding domain

        Args:
            qdq_nodes: A set of qdq nodes that belong to the same encoding domain
        """
        if not qdq_nodes:
            raise ValueError("qdq_nodes must not be empty")

        qdq_modules = {_get_aimet_qdq_module(qdq_node) for qdq_node in qdq_nodes}

        if len(qdq_modules) != 1:
            raise ValueError(
                "qdq_nodes must belong to the same QuantizeDequantize module"
            )

        (qdq_module,) = qdq_modules

        if not qdq_module:
            raise ValueError(
                "qdq_nodes must be associated with a QuantizeDequantize module"
            )

        # all_input_providers = {provider_0-1} U {all nodes in the encoding domain}
        all_input_providers: set[torch.fx.Node] = {
            input_provider
            for qdq_node in qdq_nodes
            for input_provider in qdq_node.all_input_nodes
        }
        all_input_providers |= qdq_nodes

        # NOTE: Ops that return tuple of tensors, such as split, are followed by
        # getitem nodes to unpack the tuple into individual tensors. In this case,
        # the getitem nodes should also be treated as input providers of qdq
        #
        # qdq -> split -+-> getitem_0 -> qdq
        #               +-> getitem_1 -> qdq
        all_input_providers |= {
            input_provider.all_input_nodes[0]
            for input_provider in all_input_providers
            if input_provider.target == getitem
        }

        # all_users = {user_0-2} U {all nodes in the encoding domain}
        all_users: set[torch.fx.Node] = {
            user for provider in all_input_providers for user in provider.users
        }

        leaf_input_providers = all_input_providers - all_users  # == {provider_0-1}
        leaf_users = all_users - all_input_providers  # == {user_0-2}

        # All qdq nodes that directly consume leaf inputs are domain input nodes
        domain_input_nodes = {
            qdq_node
            for qdq_node in qdq_nodes
            if qdq_node.all_input_nodes[0] in leaf_input_providers
        }
        # All qdq nodes that provide input to consume leaf outputs are domain output nodes
        domain_output_nodes = {
            qdq_node
            for qdq_node in qdq_nodes
            if any(user in leaf_users for user in qdq_node.users)
        }

        return EncodingDomain(
            module=qdq_module,
            input_nodes=frozenset(domain_input_nodes),
            output_nodes=frozenset(domain_output_nodes),
            all_qdq_nodes=frozenset(qdq_nodes),
        )


def concretize_int32_bias_encodings(gm: torch.fx.GraphModule):
    """
    Concretize int32 bias qdq placeholders into actual QuantizeDequantize nodes.
    The scale will be derived as bias_scale = input_scale * weight_scale.

    Invariant:
      Only affine operators (conv/linear) have int32 bias qdq placeholders.
    """
    for node in gm.graph.nodes:
        if node.op != "call_module" or not isinstance(node.target, str):
            continue

        placeholder = gm.get_submodule(node.target)

        if not isinstance(placeholder, QuantizeDequantizePlaceholder):
            continue

        consumers = list(node.users)

        if len(consumers) != 1:
            raise RuntimeError(
                f"Expected int32 bias qdq placeholder node {node.name} to have exactly "
                f"one user, but got {len(consumers)}"
            )

        (consumer,) = consumers
        bias_idx = consumer.args.index(node)

        if bias_idx < 2:
            raise RuntimeError(
                f"Expected {consumer.name} to take bias argument {node.name} "
                "after input and weight arguments, but it is positioned at "
                f"index {bias_idx}"
            )

        input_node, weight_node, *_ = consumer.all_input_nodes
        input_qdq = _get_aimet_qdq_module(input_node)
        weight_qdq = _get_aimet_qdq_module(weight_node)

        if input_qdq is None or weight_qdq is None:
            raise RuntimeError(
                f"Failed to derive int32 bias encoding for {node.name}: "
                "input and weight of the corresponding operation must be "
                "quantized with concrete QuantizeDequantize modules."
            )

        input_scale = input_qdq.get_scale()
        weight_scale = weight_qdq.get_scale()

        if input_scale is None or weight_scale is None:
            raise RuntimeError(
                f"Failed to derive int32 bias encoding for {node.name}: "
                "input and weight quantizers must be calibrated before "
                "concretizing int32 bias encodings."
            )

        bias_qdq = placeholder.instantiate()
        bias_scale = (input_scale * weight_scale).reshape(bias_qdq.shape)
        bias_qdq.to(device=bias_scale.device)
        bias_qdq.set_range(bias_scale * bias_qdq.qmin, bias_scale * bias_qdq.qmax)

        # Replace the placeholder with the actual QuantizeDequantize module
        gm.set_submodule(node.target, bias_qdq)
