# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""R1 Hadamard rotation pass.

R1 = H / sqrt(hidden_size) rotates the backbone residual stream
(``h_rot = h @ R1``). Each weight that reads from or writes to the residual
stream absorbs the rotation so the model output is unchanged.

R1 also rotates:

* the external embedding tensor (for VLM backbones exported with
  ``use_inputs_embeds=True``);
* the PatchMerger ``linear_fc2`` in the visual encoder (R_L), since its outputs
  must land in the rotated backbone residual stream space.

Reading vs writing layers:

* reading layer: takes input from the residual stream
  (qkv, gate_up, a Mamba mixer's in_proj, lm_head)
* writing layer: adds output back to the residual stream
  (o_proj, down_proj, a Mamba mixer's out_proj, embed_tokens)
"""

from typing import List, Mapping, Optional, Tuple

import numpy as np
import onnx_ir
import torch

from aimet_onnx.common.utils import AimetLogger
from aimet_onnx.common.onnx._utils import _is_grid_preserving_op
from aimet_onnx.ir_utils import static_tensor

from aimet_onnx.llm_topology.ir_adapter import IrLlmTopology
from aimet_onnx.llm_topology.ir_analysis import get_weight_value
from aimet_onnx.llm_topology.topology_types import BlockKind
from aimet_onnx.spinquant.model_analysis import (
    find_post_writing_norms,
)
from aimet_onnx.spinquant.passes.base import (
    RotationPass,
    SpinquantContext,
)
from aimet_onnx.spinquant.transforms import (
    fuse_norm_layers_into_linears,
    hadamard_rotation_matrix,
    infer_value_dtypes,
    insert_online_hadamard_node,
    rotate_gather_weight,
    rotate_linear_weight,
)

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.SpinQuant)


class R1RotationPass(RotationPass):
    """R1 residual-stream Hadamard rotation."""

    @property
    def name(self) -> str:
        return "R1"

    def validate(self, ctx: SpinquantContext) -> None:
        """Verify R1 architectural pre-conditions and that all weights exist with the right shape."""
        _validate_backbone_weights(
            ctx.backbone_analysis_ir,
            ctx.backbone_topology,
            ctx.backbone_hidden_size,
        )
        if ctx.visual_ir is not None:
            assert ctx.visual_merger_linear2 is not None
            _validate_merger_linear2(
                ctx.visual_merger_linear2,
                ctx.backbone_hidden_size,
            )

    def apply(self, ctx: SpinquantContext) -> None:
        """Fuse norms, rotate backbone, optionally rotate external embedding and merger_linear2."""
        R1 = hadamard_rotation_matrix(ctx.backbone_hidden_size)

        # R1 absorbs RMSNorm scale into the downstream linears it reads from,
        # so norm fusion is part of R1 (not of every rotation).
        fuse_norm_layers_into_linears(ctx.backbone_active_norms)

        _logger.info(
            "Backbone: Applying R1 Hadamard rotation with backbone_hidden_size=%d.",
            ctx.backbone_hidden_size,
        )

        # Note: If external and internal embeddings are missing, add online rotation
        rotate_embeddings_online = not (
            ctx.backbone_topology.embed_tokens or ctx.embedding is not None
        )

        _rotate_backbone(
            ctx.backbone_ir,
            ctx.backbone_topology,
            R1,
            rotate_embeddings_online=rotate_embeddings_online,
        )

        if ctx.embedding is not None:
            _rotate_external_embedding(ctx.embedding, R1)

        # If online embedding rotation is already present, don't rotate visual model
        if ctx.visual_ir is not None and not rotate_embeddings_online:
            assert ctx.visual_merger_linear2 is not None
            _logger.info(
                "Visual: Applying R1 Hadamard rotation to merger_linear2 with backbone_hidden_size=%d.",
                ctx.backbone_hidden_size,
            )
            _rotate_merger_linear2(ctx.visual_merger_linear2, R1)


def _rotate_backbone(
    ir_model: onnx_ir.Model,
    role_map: IrLlmTopology,
    R1: np.ndarray,
    *,
    rotate_embeddings_online: bool = False,
) -> None:
    """Rotate every weight in ``role_map`` with R1 in-place."""
    # Online Hadamards need the dtype of the tensor they rotate. Typed once, before
    # any is inserted: inserting one retypes nothing.
    value_dtypes = (
        infer_value_dtypes(ir_model)
        if rotate_embeddings_online or not role_map.lm_head
        else None
    )
    if rotate_embeddings_online:
        _insert_embedding_hadamard_rotation(ir_model, role_map, R1, value_dtypes)
        # Qwen3-VL deepstack features enter between decoder blocks, bypassing
        # the input embedding rotation while the visual encoder stays unrotated.
        for value in ir_model.graph.inputs:
            name = value.name or ""
            if name == "deepstack_visual_embeds" or name.startswith(
                "deepstack_visual_embeds_"
            ):
                consumer_nodes = list(value.consumers())
                if consumer_nodes:
                    insert_online_hadamard_node(
                        ir_model,
                        target_value=value,
                        consumer_nodes=consumer_nodes,
                        H=R1,
                        name_prefix=f"spinquant_{name}_R1",
                        value_dtypes=value_dtypes,
                    )
    else:
        for node in role_map.embed_tokens:
            rotate_gather_weight(node, R1)

    if role_map.lm_head:
        for node in role_map.lm_head:
            rotate_linear_weight(node, R1, is_writing=False)
    else:
        # Headless backbone: no lm_head to absorb R1's inverse.
        _insert_final_hadamard_rotation(ir_model, role_map, R1, value_dtypes)

    for block_idx, block in enumerate(role_map.blocks):
        _logger.debug("Applying R1 to block %d.", block_idx)
        readers, writers = _residual_linears(block)
        for node in readers:
            rotate_linear_weight(node, R1, is_writing=False)
        for node in writers:
            rotate_linear_weight(node, R1, is_writing=True)


def _residual_linears(block) -> Tuple[List[onnx_ir.Node], List[onnx_ir.Node]]:
    """Return the linears of ``block`` that read from and write to the residual stream.

    Every block kind reads the stream through its norm(s) and adds its output back;
    only which projections do so differs by kind.
    """
    if block.kind is BlockKind.ATTENTION:
        return (
            [*block.qkv.nodes, *block.gate_up.nodes],
            [*block.o_proj, *block.down_proj],
        )
    if block.kind is BlockKind.MAMBA:
        return list(block.mixer.nodes), list(block.mixer_out_proj)
    if block.kind is BlockKind.ATTENTION_ONLY:
        return list(block.qkv.nodes), list(block.o_proj)
    if block.kind is BlockKind.MLP_ONLY:
        return list(block.gate_up.nodes), list(block.down_proj)
    raise ValueError(f"R1 does not support {block.kind.value} blocks.")


def _insert_embedding_hadamard_rotation(
    ir_model: onnx_ir.Model,
    role_map: IrLlmTopology,
    R1: np.ndarray,
    value_dtypes: Mapping[str, onnx_ir.DataType],
) -> None:
    """Place an online Hadamard onto the input embeddings."""
    embedding_tensor = _find_embedding_tensor(role_map)

    consumer_nodes = list(embedding_tensor.consumers())
    if not consumer_nodes:
        raise RuntimeError(
            f"Embedding tensor '{embedding_tensor.name}' has no consumers to rewire; "
            f"cannot rotate the residual stream."
        )
    _logger.info(
        "Backbone: Placing online R1 Hadamard rotation at tensor '%s'.",
        embedding_tensor.name,
    )
    insert_online_hadamard_node(
        ir_model,
        target_value=embedding_tensor,
        consumer_nodes=consumer_nodes,
        H=R1,
        name_prefix=f"spinquant_{embedding_tensor.name}_R1",
        value_dtypes=value_dtypes,
    )


def _find_embedding_tensor(role_map: IrLlmTopology) -> onnx_ir.Value:
    """
    Return the input-embedding tensor, skipping the input norm's leading Cast.

    TODO: Move this logic into LLM topology
    """
    embedding_tensor = role_map.blocks[0].residual_input
    if embedding_tensor is None:
        raise RuntimeError("Failed to find embedding tensor")

    # Propagate through data movement ops and casts
    while embedding_tensor.producer() is not None:
        producer = embedding_tensor.producer()
        if not (_is_grid_preserving_op(producer.op_type) or producer.op_type == "Cast"):
            break
        embedding_tensor = producer.inputs[0]
    return embedding_tensor


def _insert_final_hadamard_rotation(
    ir_model: onnx_ir.Model,
    role_map: IrLlmTopology,
    R1: np.ndarray,
    value_dtypes: Mapping[str, onnx_ir.DataType],
) -> None:
    """Splice an online Hadamard onto the last residual add to un-rotate the stream.

    Used for headless backbones with no lm_head to absorb R1's inverse. All
    consumers of the residual add are rewired through the inserted MatMul.
    """
    residual_value = role_map.blocks[-1].residual_output
    consumer_nodes = list(residual_value.consumers())
    if not consumer_nodes:
        raise RuntimeError(
            f"Residual tensor '{residual_value.name}' has no consumers to rewire; "
            f"cannot un-rotate the residual stream."
        )
    insert_online_hadamard_node(
        ir_model,
        target_value=residual_value,
        consumer_nodes=consumer_nodes,
        H=R1.T,
        name_prefix=f"spinquant_{residual_value.name}_R1",
        value_dtypes=value_dtypes,
    )


def _rotate_external_embedding(embedding: torch.Tensor, R1: np.ndarray) -> None:
    """Rotate an external embedding tensor in-place: ``W <- W @ R1``."""
    # Rotate in float64 with torch: .numpy() rejects bfloat16 tensors.
    W = embedding.detach().cpu().double()
    W_rot = W @ torch.from_numpy(R1)
    embedding.data.copy_(W_rot.to(device=embedding.device, dtype=embedding.dtype))
    _logger.info(
        "Backbone: Rotated external embedding weight with R_L (shape %s).", W.shape
    )


def _rotate_merger_linear2(merger_linear2: List[onnx_ir.Node], R_L: np.ndarray) -> None:
    """Rotate PatchMerger ``linear_fc2`` weights with R_L in-place."""
    for node in merger_linear2:
        rotate_linear_weight(node, R_L, is_writing=True)


def _check_lm_head_not_tied_to_embedding(role_map: IrLlmTopology) -> None:
    """Raise if an lm_head reads the same initializer as an embed_tokens table.

    R1 folds the final norm scale into lm_head and rotates the embedding table and
    lm_head weight differently. On a single shared (tied) initializer those writes
    collide, so the rotated model would no longer match the original.
    """
    embed_nodes = {
        node.inputs[0]: node for node in role_map.embed_tokens if node.inputs
    }
    for node in role_map.lm_head:
        weight_value, _ = get_weight_value(node)
        embed_node = embed_nodes.get(weight_value)
        if embed_node is None:
            continue
        raise RuntimeError(
            f"lm_head node '{node.name}' and embed_tokens node '{embed_node.name}' share "
            f"the weight initializer '{weight_value.name}' (tied word embeddings). R1 "
            "rotation needs a separate copy of this weight for each of them.\n"
            "Please call ``aimet_onnx.utils.duplicate_shared_initializers(onnx_model.graph)``"
            " before calling apply_spinquant, so that each consumer takes a unique copy"
            " of the initializer as input. (GenAI Lab's ONNX LLM pipeline already does"
            " this before applying SpinQuant.)"
        )


def _validate_backbone_weights(
    analysis_ir: onnx_ir.Model, role_map: IrLlmTopology, hidden_size: int
) -> None:
    """Verify R1 architectural compatibility and that every weight in ``role_map``
    exists with the correct shape.

    R1 absorption requires writing layers (o_proj, down_proj, out_proj) to feed
    directly into the residual add. An affine RMSNorm between the writing layer and the
    residual add breaks that property. That check reads the *analysis* IR, since
    it is the view where a decomposed RMSNorm appears as one recognizable node.

    Shapes are read off the static tensors without materializing them: an
    lm_head or embedding table can be hundreds of megabytes.
    """
    writing_output_tensors = [
        node.outputs[0].name
        for block in role_map.blocks
        for node in _residual_linears(block)[1]
        if node.outputs
    ]
    post_writing_norms = find_post_writing_norms(analysis_ir, writing_output_tensors)
    if post_writing_norms:
        raise ValueError(
            f"R1 rotation absorption requires writing layers (o_proj, down_proj, out_proj) "
            f"to feed directly into the residual add. Detected {len(post_writing_norms)} affine "
            f"RMSNorm(s) between writing layers and the residual add "
            f"- R1 absorption is not feasible for this architecture."
        )

    for node in role_map.embed_tokens:
        shape = _static_shape(node.inputs[0] if node.inputs else None)
        if shape is None:
            raise RuntimeError(
                f"embed_tokens node '{node.name}': no static embedding table found. "
                f"Can't apply R1 rotation."
            )
        if shape[-1] != hidden_size:
            raise RuntimeError(
                f"embed_tokens node '{node.name}': table '{node.inputs[0].name}' has "
                f"shape {shape}, but shape[-1]={shape[-1]} != hidden_size={hidden_size}."
            )

    _check_lm_head_not_tied_to_embedding(role_map)

    linear_nodes_with_role = [(node, False) for node in role_map.lm_head]
    for block in role_map.blocks:
        readers, writers = _residual_linears(block)
        linear_nodes_with_role += [(node, False) for node in readers]
        linear_nodes_with_role += [(node, True) for node in writers]

    for node, is_writing in linear_nodes_with_role:
        weight_value, is_transposed = get_weight_value(node)
        shape = _static_shape(weight_value)
        if shape is None:
            raise RuntimeError(
                f"Node '{node.name}': no static weight found. Can't apply R1 rotation."
            )

        if node.op_type == "Conv" or is_transposed:  # [out, in]
            rotated_axis = 0 if is_writing else 1
        else:  # [in, out]
            rotated_axis = -1 if is_writing else 0
        if shape[rotated_axis] != hidden_size:
            raise RuntimeError(
                f"Node '{node.name}': weight shape {shape}, axis {rotated_axis} "
                f"= {shape[rotated_axis]}, expected hidden_size={hidden_size}."
            )


def _validate_merger_linear2(
    merger_linear2: List[onnx_ir.Node], backbone_hidden_size: int
) -> None:
    """Verify that every merger_linear2 weight exists and writes into ``backbone_hidden_size``."""
    for node in merger_linear2:
        weight_value, is_transposed = get_weight_value(node)
        shape = _static_shape(weight_value)
        if shape is None:
            raise RuntimeError(
                f"merger_linear2 node '{node.name}': no static weight found. "
                f"Cannot apply R_L rotation."
            )
        # writing layer: output axis = backbone_hidden_size
        # Conv/transposed [out, in]: axis 0; MatMul [in, out]: axis -1
        rotated_axis = 0 if (node.op_type == "Conv" or is_transposed) else -1
        if shape[rotated_axis] != backbone_hidden_size:
            raise RuntimeError(
                f"merger_linear2 node '{node.name}': weight shape {shape}, axis "
                f"{rotated_axis} = {shape[rotated_axis]}, expected "
                f"backbone_hidden_size={backbone_hidden_size}."
            )


def _static_shape(value: Optional[onnx_ir.Value]) -> Optional[tuple]:
    """Return the shape of the static tensor behind ``value``, or None if dynamic.

    Reads the shape off the tensor without materializing its data.
    """
    tensor = static_tensor(value)
    if tensor is None:
        return None
    return tuple(int(dim) for dim in tensor.shape)
