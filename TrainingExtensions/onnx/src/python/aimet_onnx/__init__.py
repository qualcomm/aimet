# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


# pylint: disable=missing-module-docstring

try:
    import onnxruntime as _onnxruntime
except ModuleNotFoundError as e:
    if e.name != "onnxruntime":
        raise
    raise ModuleNotFoundError(
        "aimet-onnx requires ONNX Runtime, which is not installed. Install it with "
        "`pip install 'aimet-onnx[gpu]'` (NVIDIA GPU) or `pip install 'aimet-onnx[cpu]'`."
    ) from e
del _onnxruntime

from aimet_onnx.common.defs import (
    qtype,
    int2,
    int4,
    int8,
    int16,
    float16,
    float8e4m3fn,
    float8e5m2,
)
from aimet_onnx.common.utils import _get_version_string

__version__ = _get_version_string()
del _get_version_string

from .quantsim import QuantizationSimModel, compute_encodings, encodings_to_onnx_qdq
from .adaround.adaround_weight import apply_adaround
from .sequential_mse.seq_mse import apply_seq_mse
from .quant_analyzer import analyze_per_layer_sensitivity
from .defs import QSpec
