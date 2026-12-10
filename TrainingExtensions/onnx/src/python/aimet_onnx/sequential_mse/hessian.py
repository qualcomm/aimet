# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
Reconstruction loss of Sequential MSE computed from the input Hessian.

Given the same inputs x_t for the float and the quantized layer, the squared output error of a
linear layer is a quadratic form of its weight error dW = W_q - W:

    sum_t ||x_t dW^T||^2 = sum_c dW_c H dW_c^T,    H = sum_t x_t^T x_t

so once H is built from the inputs, the loss of every candidate encoding follows from the
weights alone, without running the layer again.

With block-wise quantization, each block of input channels is scored by the output error it
causes on its own, which only needs the diagonal blocks H_bb of H. Those are kept as a
(num_blocks, block_size, block_size) tensor instead of the full (C_in, C_in) matrix.
"""

from typing import Optional, Sequence

import torch


def weight_as_matrix(weight: torch.Tensor, channel_axis: int) -> torch.Tensor:
    """
    Reshape a weight to (C_out, C_in), with one row per output channel.

    Covers the MatMul weight (C_in, C_out), the Gemm weight with or without transB, the
    (C_out, C_in) weight that reaches a MatMul through a Transpose, and the 1x1 Conv weight
    (C_out, C_in, 1, ...).

    :param weight: Weight in its stored layout
    :param channel_axis: Axis of the output channels in the stored layout
    :return: Weight of shape (C_out, C_in)
    """
    return weight.movedim(channel_axis, 0).reshape(weight.shape[channel_axis], -1)


def input_as_rows(
    inp: torch.Tensor,
    strides: Optional[Sequence[int]],
    pads: Optional[Sequence[int]],
) -> torch.Tensor:
    """
    Reshape a layer input to (num_rows, C_in), with one row per input vector that the layer
    multiplies with its weight.

    Without strides, the input is that of a MatMul/Gemm and every vector along its last axis is
    a row. With strides, the input (N, C_in, *spatial) is that of a 1x1 Conv and the rows are the
    pixels the kernel visits.

    :param inp: Layer input
    :param strides: Conv strides, one per spatial axis. None for MatMul/Gemm.
    :param pads: Conv pads in ONNX order (begin of every spatial axis, then end of every
        spatial axis). None for MatMul/Gemm.
    :return: Rows of shape (num_rows, C_in)
    """
    if strides is None:
        return inp.reshape(-1, inp.shape[-1])

    # Output pixel o of a 1x1 kernel reads input pixel o * stride - pad_begin. The padded pixels
    # it reads are zeros, which add nothing to H, so only the input pixels on that grid are kept.
    spatial = tuple(
        slice(-pad_begin % stride, None, stride)
        for stride, pad_begin in zip(strides, pads[: len(strides)])
    )
    inp = inp[(slice(None), slice(None)) + spatial]
    return inp.movedim(1, -1).reshape(-1, inp.shape[1])


def zeros_hessian(c_in: int, block_size: int, device: torch.device) -> torch.Tensor:
    """
    Create an empty float32 Hessian to accumulate inputs into.

    :param c_in: Number of input channels of the layer
    :param block_size: Number of input channels per block, or 0 without blocks
    :param device: Device of the Hessian
    :return: Zeros of shape (C_in, C_in), or (num_blocks, block_size, block_size) with blocks
    """
    if block_size == 0:
        return torch.zeros(c_in, c_in, dtype=torch.float32, device=device)
    num_blocks = c_in // block_size
    return torch.zeros(
        num_blocks, block_size, block_size, dtype=torch.float32, device=device
    )


def accumulate_hessian(hessian: torch.Tensor, rows: torch.Tensor):
    """
    Add rows^T rows to hessian in place, or only its diagonal blocks for a block-wise Hessian.

    :param hessian: Hessian accumulated so far, as created by :func:`zeros_hessian`
    :param rows: Input rows (num_rows, C_in)
    """
    rows = rows.to(hessian.dtype)
    if hessian.ndim == 2:
        hessian.addmm_(rows.T, rows)
        return

    num_blocks, block_size, _ = hessian.shape
    # (num_blocks, num_rows, block_size): the rows split into the input channels of each block
    blocks = rows.reshape(-1, num_blocks, block_size).transpose(0, 1)
    hessian.baddbmm_(blocks.transpose(1, 2), blocks)


def hessian_loss(weight_error: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    """
    Squared output error of a layer, per output channel or per block, from its weight error.

    :param weight_error: W_q - W, of shape (C_out, C_in)
    :param hessian: Hessian of the layer input, as created by :func:`zeros_hessian`
    :return: Loss of shape (C_out,), or (C_out, num_blocks) for a block-wise Hessian
    """
    if hessian.ndim == 2:
        return ((weight_error @ hessian) * weight_error).sum(-1)

    num_blocks, block_size, _ = hessian.shape
    blocks = weight_error.reshape(weight_error.shape[0], num_blocks, block_size)
    weighted = torch.einsum("cbi,bij->cbj", blocks, hessian)
    return (weighted * blocks).sum(-1)
