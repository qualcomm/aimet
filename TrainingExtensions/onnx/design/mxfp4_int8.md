# MXFP4-INT8 weights in aimet-onnx

Tracking issue: [#8175](https://github.com/qcom-ai-hub/aimet/issues/8175)

## Goal

Let aimet-onnx simulate and export **MXFP4-INT8** weights, matching aimet-torch's
`QuantizationMixin.set_weight_quantizer_to_mxfp4_int8`. The main use case is ingesting
models whose weights another tool has already quantize-dequantized to MXFP4.

## The format

MXFP4 ([OCP Microscaling spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf))
stores `float4e2m1` elements (values 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6). Each block of
32 elements shares one power-of-two `float8e8m0` scale. In MXFP4-INT8, each weight goes
through two stages:

```
            one-time, in Python                       live in the sim (QcQuantizeOp)
W_float ──► snap to MXFP4 ──────────────────► W_fp4 ──► INT8 per-channel QDQ ──► MatMul/Gemm/Conv
            e2m1 values, one e8m0 (2^k) scale
            per block of input channels
```

- **The FP4 stage never runs as a quantizer.** Weights must already be MXFP4, so their values
  are the FP4 stage's output. The sim recovers each weight's `_MXFP4Encoding` once and keeps
  it for export. This mirrors aimet-torch, where the weight becomes a `DequantizedTensor` that
  carries an `_MXFP4Encoding`.
- **The INT8 stage is a normal per-channel symmetric `QcQuantizeOp`.** `compute_encodings`
  calibrates it.
- **No C++ changes.** The FP4 math is numpy plus `ml_dtypes.float4_e2m1fn`.

### Scale rule

Each block's scale follows the OCP rule `2**(floor(log2(block_amax)) - 2)`, where 2 is the
exponent of e2m1's largest value (6 = 1.5 * 2**2). This is the rule an MXFP4 tensor was
quantized with, so applying it to a tensor that is already MXFP4 recovers the exact scales
and changes no values. aimet-torch's calibration rule for `_MXFP4QuantizeDequantize`,
`round(log2(amax / 6))`, can't do this. On an MXFP4 weight it picks a different scale for
about 44% of blocks and changes values, which is why torch has the separate
`set_weight_quantizer_to_mxfp4_int8` API.

- Blocks span `block_size` elements of the input-channel axis and every element of the
  remaining non-channel axes. A Conv weight `(O, I, kH, kW)` has blocks of
  `block_size * kH * kW` elements and scales of shape `(O, I / block_size, 1, 1)`, as in
  aimet-torch.
- All-zero blocks get scale 1.
- Scales clamp to the e8m0 range (2**-127 to 2**127), as in the OCP spec. Blocks with
  absmax below 2**-125 flush to zero. aimet-torch doesn't clamp, and produces scales that
  its own export rejects.

## User-facing API

```python
import onnx
from aimet_onnx import QuantizationSimModel
from aimet_onnx.quantsim import set_mxfp4_int8_for_params

# Weights already quantize-dequantized to MXFP4 (values on the FP4 grid)
model = onnx.load("model_mxfp4_weights.onnx")
sim = QuantizationSimModel(model, param_type="int8", activation_type="int16")

# 1. Mark layers as MXFP4-INT8. Weights that aren't already MXFP4 are skipped with a
#    warning, or raise with strict=True or nodes_to_include.
set_mxfp4_int8_for_params(
    sim,
    block_size=32,
    op_types={"MatMul", "Gemm", "Conv"},   # or nodes_to_include={...}
    nodes_to_exclude={"/lm_head/MatMul"},
)

# 2. Calibrate as usual: INT8 per-channel weight scales plus activation encodings
sim.compute_encodings(calibration_data)

# 3. Export, with the same layout as aimet-torch
sim.export(out_dir, "model")    # JSON: float4e2m1 encoding on the weight, int8 on the FP4 DQ output
qdq_model = sim.to_onnx_qdq()
#   weight (FP4 grid) ─► Q/DQ(float4e2m1, e8m0 scales, axis, block_size)
#                     ─► Q/DQ(int8, per-channel) ─► MatMul
```

`set_mxfp4_int8_for_params` is only available after creating the sim; there is no
config-file or constructor option. Its signature and node selection rules mirror
`set_lpbq_for_params`. Nodes selected by `op_types` that can't be MXFP4-INT8 (an
unsupported op type, input channels not divisible by `block_size`, or a weight that isn't
MXFP4) are skipped unless `strict=True`; nodes named in `nodes_to_include` raise. Weights
skipped for not being MXFP4 are listed in a warning. Selecting by op type usually covers
more weights than the MXFP4 ones: in MoE models, often only the experts are MXFP4. It can't
be expressed through
`set_param_type` / `QSpec`, because it reads the weight values, which a `QcQuantizeOp` has
no access to.

### What `set_mxfp4_int8_for_params` does

```python
def set_mxfp4_int8_for_params(sim, block_size=32, *, op_types=None,
                              nodes_to_include=None, nodes_to_exclude=None, strict=None):
    # Check every weight before modifying any, so a failure leaves the sim unchanged
    encodings, not_mxfp4 = {}, {}
    for op in selected_ops(sim, op_types, nodes_to_include, nodes_to_exclude):
        weight_name, qtzr = weight_and_quantizer(sim, op)
        params = qtzr.tensor_quantizer_params    # Gemm/Conv [out, in]; MatMul [in, out]

        encoding, _, num_changed = snap_to_mxfp4(
            read_param(sim, weight_name), params.channel_axis, params.block_axis, block_size)
        if num_changed:
            not_mxfp4[weight_name] = num_changed     # elements off the MXFP4 grid
        else:
            encodings[weight_name] = (qtzr, encoding)

    if not_mxfp4:
        if strict:                                   # always True with nodes_to_include
            raise ValueError(f"Weights must already be MXFP4: {not_mxfp4}")
        logger.warning("Skipping weights that aren't MXFP4: %s", not_mxfp4)

    for weight_name, (qtzr, encoding) in encodings.items():
        qtzr.set_qspec(QSpec.per_channel(int8, symmetric=True))    # the live INT8 stage
        bias_quantizer_of(qtzr).enable_per_channel_quantization()  # as for LPBQ
        sim._mxfp4_param_encodings[weight_name] = encoding         # kept for export
```

Because only weights that are already MXFP4 are accepted, snapping them changes nothing, so
the weight initializers are never rewritten and the ORT session doesn't need rebuilding.

The MXFP4 encodings live on the sim, keyed by weight name, rather than on the weight
quantizers. An encoding describes the weight values, as it does in aimet-torch, where it
lives on the weight tensor. Keying by name also keeps it when `set_quantizers` replaces
quantizer objects. Export (PR 4) reads the encodings from there.

### INT8 scale

The INT8 stage can hold an MXFP4 channel exactly. In units of the half-step of the channel's
finest nonzero block, every value is an integer `m * 2**(k_b - k_min)`, with `m` in
{0, 1, 2, 3, 4, 6, 8, 12}. So the step `unit * gcd(values)` is an exact INT8 grid if the extreme
values fit in [-128, 127]. That typically means the channel's block scales span at most
3 octaves (`12 * 2**3 = 96`).

A min/max scale (`amax / 127`) is almost never such a step. On Gaussian weights it moves about
90% of the MXFP4 values. So after calibration, `compute_encodings` gives each MXFP4-INT8 channel
that fits its exact step, and leaves the other channels on min/max.

aimet-torch gets the same scales on most weights by trying a lossless decomposition
(`_decompose_prequantized_tensor`) before min/max calibration. The two differ when only some
channels fit. aimet-torch decides per tensor: if at least 90% of channels fit and the overall
reconstruction error is small, the channels that don't fit get a least-squares-refined scale;
otherwise every channel falls back to min/max. aimet-onnx decides per channel, so every channel
that fits stays exact.

NVFP4 can't be handled the same way. Its FP8 E4M3 block scales have 3-bit mantissas, which
generally share no common factor, so a channel needs `12 * 15` or more INT8 levels.

## Pull requests

| PR | Issue | Adds | Visibility |
|---|---|---|---|
| 1 | [#8476](https://github.com/qcom-ai-hub/aimet/issues/8476) | `float4e2m1` qtype alias, e2m1 max value of 6.0, `_MXFP4Encoding` (blockwise, e8m0 scales validated) | Internal |
| 2 | [#8477](https://github.com/qcom-ai-hub/aimet/issues/8477) | `_mxfp4.snap_to_mxfp4` (scale recovery and snapping) and MXFP4 quantize-dequantize, now `_MXFP4Encoding.quantize_dequantize` | Internal |
| 3 | [#8478](https://github.com/qcom-ai-hub/aimet/issues/8478) | `set_mxfp4_int8_for_params`; the MXFP4 encoding persists in the sim | Public |
| 4 | [#8479](https://github.com/qcom-ai-hub/aimet/issues/8479) | Back-to-back FP4 + INT8 Q/DQ export and JSON encodings; `from_onnx_qdq` rebuilds MXFP4-INT8 from that Q/DQ chain, so aimet-torch exports round-trip | Public behavior of the existing export and import APIs |

The PRs are stacked; each builds on the one before it.

## Known limitations

- **C++ still gives 4.0 for the e2m1 max value.** The C++ `QuantizationType::Float` applies
  the FP8 "fn" NaN convention to e2m1. That's harmless, because no `QcQuantizeOp` simulates
  FP4; FP4 encodings are rejected by `FloatEncoding.load_to`.
- **ONNX Runtime can't run the FP4 Q/DQ.** The exported FP4 Q/DQ is valid opset 23, but ORT
  1.23 on CPU can't load FLOAT4E2M1 tensors. The model is meant for QAIRT.
- **FP4 needs onnx >= 1.18 and ml_dtypes >= 0.5.** onnx 1.18 is the first with
  `TensorProto.FLOAT4E2M1`; ml_dtypes 0.5 is the first with `float4_e2m1fn`.
