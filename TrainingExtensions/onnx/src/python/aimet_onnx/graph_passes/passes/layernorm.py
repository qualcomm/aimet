# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


# pylint: disable=missing-module-docstring

from typing import List
from aimet_onnx.common.connected_graph.operation import Op
from aimet_onnx.graph_passes.graph_pass import SupergroupGraphPass
from aimet_onnx.graph_passes.pass_registry import register_pass
from aimet_onnx.graph_passes.utils import (
    check_consecutive_ops,
    get_op_from_outputs,
    match_and_get_next_op,
)


@register_pass("LayerNormalization")
class LayerNormalization(SupergroupGraphPass):
    """
    Disable output quantizers for LayerNormalization intermediate ops:

    LayerNormalization(x) = (x - E(x)) / Sqrt(Var(x) + ε) * γ + β

    Expected graph:
                x
            +---+---+
            |       |
        ReduceMean  |
            |       |
            +---+---+
                Sub
            +---+---+
            |       |
            Pow     |
            |       |
        ReduceMean  |
            |       |
            Add     |
            |       |
            Sqrt    |
            +---+---+
                Div
                |
                Mul (if affine_transform=True)
                |
                Add (if bias=True)
    """

    # pylint: disable=too-many-branches, too-many-return-statements
    def match_pattern(self, op: Op) -> List[Op]:
        """
        Match LayerNormalization pattern and collect ops to disable output quantizers
        """
        # E[x]
        sub_1 = match_and_get_next_op(op, "ReduceMean")

        # x - E[x]
        if (
            sub_1 is None
            or sub_1.type != "Sub"
            or len(sub_1.output_ops) != 2
            or sub_1.inputs[0] != op.inputs[0]
        ):
            return []

        pow_1 = get_op_from_outputs(sub_1, "Pow")
        div_1 = get_op_from_outputs(sub_1, "Div")
        if pow_1 is None or div_1 is None:
            return []

        # Sqrt(Var(x) + ε)
        match, denominator_ops = check_consecutive_ops(
            pow_1, ["Pow", "ReduceMean", "Add", "Sqrt"]
        )
        if not match:
            return []

        # (x - E(x)) / Sqrt(Var(x) + ε)
        if (
            div_1.inputs[0].producer != sub_1
            or div_1.inputs[1].producer != denominator_ops[-1]
        ):
            return []

        # Collect quantizers to disable.
        all_ops = [op, sub_1] + denominator_ops + [div_1]
        self.disable_output_quantizers(op_list=all_ops[:-1])
        self.disable_const_quantizers(op_list=all_ops)

        # LayerNormalization pattern has been matched.
        # Check if affine_transform is set.
        # (x - E(x)) / Sqrt(Var(x) + ε) * γ
        match, div_mul_ops = check_consecutive_ops(div_1, ["Div", "Mul"])
        if match:
            _, mul = div_mul_ops  # pylint: disable=unbalanced-tuple-unpacking
            all_ops.append(mul)
            weight = mul.inputs[1] if mul.inputs[0].producer == div_1 else mul.inputs[0]

            def set_symmetric(qtzr):
                qtzr.use_symmetric_encodings = True

            self._callbacks.append(
                lambda name, qtzr: (
                    set_symmetric(qtzr)
                    if name == weight.name and qtzr and qtzr.bitwidth == 16
                    else None
                )
            )
        else:
            return all_ops

        # NOTE: keep weights quantized
        self.disable_output_quantizers(op_list=[div_1])
        self.disable_const_quantizers(op_list=[div_1])

        # (x - E(x)) / Sqrt(Var(x) + ε) * γ + β
        match, mul_add_ops = check_consecutive_ops(
            div_mul_ops[-1], ["Mul", "Add"], validate_last_op_consumers=False
        )
        if match:
            all_ops += mul_add_ops[1:]
        else:
            return all_ops

        # NOTE: skip bias quantization
        self.disable_output_quantizers(op_list=mul_add_ops[:1])
        self.disable_const_quantizers(op_list=mul_add_ops[-1:])
        return all_ops
