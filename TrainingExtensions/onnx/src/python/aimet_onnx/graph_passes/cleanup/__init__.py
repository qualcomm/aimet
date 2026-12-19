# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Cleanup passes for ONNX models."""

from .remove_duplicate_qdq_pairs import remove_duplicate_qdq_pairs
from .insert_requantize_pairs import (
    InsertRequantizePairsPass,
    RemoveRequantizePairsPass,
    remove_requantize_pairs,
)
