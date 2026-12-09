# NVFP4-INT8 weights in aimet-onnx

Tracking issue: [#8508](https://github.com/qcom-ai-hub/aimet/issues/8508)

This builds on [MXFP4-INT8](mxfp4_int8.md) and reuses its structure: the FP4 stage is applied
once in Python, and the INT8 stage is a normal `QcQuantizeOp`. This doc covers what NVFP4
changes.

## Goal

Let aimet-onnx simulate and export **NVFP4-INT8** weights, matching aimet-torch's
`QuantizationMixin.set_weight_quantizer_to_nvfp4_int8`. The main use case is ingesting models
whose weights another tool, such as NVIDIA ModelOpt, has already quantize-dequantized to NVFP4.

## The format

NVFP4 stores `float4e2m1` elements (0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) in blocks of 16. Each
block has a scale that is itself quantized: a `float8e4m3fn` value times one `float32` scale for
the whole tensor (the "meta scale"):

```
s_b = scale_q_b * meta_scale        scale_q_b: float8e4m3fn, meta_scale: float32 per tensor
w   = e2m1 * s_b
```

```
            one-time, in Python                       live in the sim (QcQuantizeOp)
W_float ──► snap to NVFP4 ──────────────────► W_fp4 ──► INT8 per-channel QDQ ──► MatMul/Gemm/Conv
            e2m1 values, block scale =
            float8e4m3fn x float32 per tensor,
            per block of 16 input channels
```

| | MXFP4 | NVFP4 |
|---|---|---|
| Block size | 32 | 16 (fixed) |
| Block scale | `float8e8m0`, a power of two | `float8e4m3fn` x one `float32` per tensor |
| Is an already-quantized weight bit-exact after snapping? | Yes | Up to float rounding (see [Scale recovery](#scale-recovery)) |
| Exact INT8 grid | Most channels | Almost never; min/max scale instead (see [INT8 scale](#int8-scale)) |
| JSON encodings | 2.0.0 | 2.1.0 only (nested `y_scale`) |

As for MXFP4, Conv blocks span 16 input channels and the whole kernel window
(`16 * kH * kW` elements), and the scale shape is `(O, I / 16, 1, 1)`, as in aimet-torch.

### Scale recovery

aimet-torch's API takes the FP8 block scales and the meta scale as arguments. aimet-onnx only
has the weight values, so it recovers both from them, using the rule an NVFP4 tensor is
quantized with (NVIDIA's recipe, as in ModelOpt):

```
meta_scale = float32(tensor_amax / (6 * 448))         # 6: e2m1 max, 448: float8e4m3fn max
scale_q_b  = float8e4m3fn(block_amax / (6 * meta_scale))
```

On a weight that is already NVFP4, this gives back its scales. The block holding the tensor's
largest value has `scale_q = 448`, so `tensor_amax / (6 * 448)` returns the original meta
scale. Each block's largest value is `6 * s_b`, so `block_amax / (6 * meta_scale)` returns the
original `scale_q_b`. Other cases:

- **Subnormal FP8 scales.** A block whose scale is below 2^-6 gets a float8e4m3fn subnormal,
  with only 1 to 3 significant bits. Its largest value can then be `4 * s_b` or `3 * s_b`
  instead of `6 * s_b`. Each block that doesn't reproduce with 6 is retried with 4, then 3.
  Without that, about 0.7% of blocks fail on weights whose block magnitudes span 7 decades.
- **All-zero blocks** get `scale_q = 1`, as in ModelOpt.
- **Rounding tolerance.** NVFP4 scales are not powers of two, so `e2m1 * s_b` is rounded to the
  weight's dtype, and producers compute it in different orders. So "already NVFP4" means every
  element is within `4 * max(eps(dtype), eps(float32))` (relative) of its snapped value, rather
  than bit-exact as for MXFP4. Recovered FP8 scales still match exactly.

Checked against aimet-torch's `_NVFP4Encoding.quantize_dequantize` on Gaussian, heavy-tailed,
and 7-decade weights in float32, float16, and bfloat16: every FP8 block scale matched, and no
element changed. Unquantized weights have almost every element changed, and are rejected.

## User-facing API

```python
import onnx
from aimet_onnx import QuantizationSimModel
from aimet_onnx.quantsim import set_nvfp4_int8_for_params

# Weights already quantize-dequantized to NVFP4
model = onnx.load("model_nvfp4_weights.onnx")
sim = QuantizationSimModel(model, param_type="int8", activation_type="int16")

# 1. Mark layers as NVFP4-INT8. Weights that aren't already NVFP4 are skipped with a
#    warning, or raise with strict=True or nodes_to_include.
set_nvfp4_int8_for_params(
    sim,
    op_types={"MatMul", "Gemm", "Conv"},   # or nodes_to_include={...}
    nodes_to_exclude={"/lm_head/MatMul"},
)

# 2. Calibrate as usual: INT8 per-channel weight scales plus activation encodings
sim.compute_encodings(calibration_data)

# 3. Export, with the same layout as aimet-torch
sim.export(out_dir, "model", encoding_version="2.1.0")   # older versions raise
qdq_model = sim.to_onnx_qdq()
#   scale_q (float8e4m3fn) ─► DQ(meta_scale) ─► block scale ─┐
#   weight (FP4 grid) ─► Q/DQ(float4e2m1, block scale, axis, block_size=16)
#                     ─► Q/DQ(int8, per-channel) ─► MatMul
```

`set_nvfp4_int8_for_params` has the same signature and node selection rules as
`set_mxfp4_int8_for_params`, minus `block_size`, which NVFP4 fixes at 16. Both can be used on
one sim, for different layers. As for MXFP4, weights selected by `op_types` that aren't NVFP4
are skipped with a warning unless `strict=True`. The two APIs share their implementation:

```python
def set_nvfp4_int8_for_params(sim, *, op_types=None, nodes_to_include=None,
                              nodes_to_exclude=None, strict=None):
    _set_fp4_int8_for_params(sim, snap_to_nvfp4, block_size=16, ...)

def _set_fp4_int8_for_params(sim, snap, block_size, ...):
    # Check every weight before modifying any, so a failure leaves the sim unchanged
    for op in selected_ops(...):
        encoding, _, num_changed = snap(weight, channel_axis, block_axis, block_size)
        if num_changed:
            not_fp4[weight_name] = num_changed       # not already MXFP4/NVFP4
        else:
            encodings[weight_name] = (qtzr, encoding)
    if not_fp4:
        if strict:                                   # always True with nodes_to_include
            raise ValueError(...)
        logger.warning(...)                          # these weights are left as they are
    for weight_name, (qtzr, encoding) in encodings.items():
        qtzr.set_qspec(QSpec.per_channel(int8, symmetric=True))
        bias_quantizer_of(qtzr).enable_per_channel_quantization()
        sim._fp4_param_encodings[weight_name] = encoding    # MXFP4 or NVFP4, kept for export
```

Weights are not rewritten, as for MXFP4. An accepted weight is already NVFP4 up to float
rounding.

### INT8 scale

As for MXFP4, `compute_encodings` gives a channel an exact INT8 grid if one exists, and leaves
it on min/max otherwise. For NVFP4 the grid comes from integer codes. float8e4m3fn values are
integer multiples of 2^-9, so every value of a channel is an integer multiple of
`meta_scale * 2**-10`:

```
w = (2 * e2m1) * (scale_q * 2**9) * (meta_scale * 2**-10)
      [-12, 12]     [1, 229376]
```

The step is `meta_scale * 2**-10 * gcd(codes)`, and the channel fits if its extreme codes divided
by the gcd fit in [-128, 127]. The FP8 mantissas of different blocks rarely share a factor, so
that's rare. On Gaussian weights, no channel fits with 4096 input channels, 18% fit with 64,
and all fit with 16 (a single block). The others stay on the min/max scale, which is what
aimet-torch ends up with too.

Since NVFP4 weights are only NVFP4 up to rounding, an exact grid is only used if
`round(w / step)` reproduces the codes for every element of the channel.

### Runtime conversion

The conversion described in [MXFP4-INT8](mxfp4_int8.md#converting-mxfp4-to-int8-at-runtime)
applies unchanged, with `s_b = scale_q_b * meta_scale`. Because `s_b` is not a power of two,
the block ratio `r_b = (s_b / 2) / s_int8` is not one either, and with a min/max `s_int8`
rounding `fp4x2 * r_b` changes most weights.

### Export

- **2.1.0 JSON encodings (PR 4).** aimet-onnx accepts `encoding_version="2.1.0"`, but every
  encoding class raises for it. PR 4 adds it. As in aimet-torch, 2.1.0 is 2.0.0 except that
  double-quantized encodings nest their quantized scale in `y_scale`. For LPBQ:

  ```
  2.0.0: {"per_block_int_scale": [...], "per_channel_float_scale": [...], ...}
  2.1.0: {"y_scale": {"x": [...], "x_scale": [...], "axis": channel_axis}, ...}
  ```

- **`sim.export` (PR 5).** As for MXFP4, each NVFP4-INT8 weight is routed through an
  `Identity`, so the INT8 stage has a tensor to carry its encoding:

  ```
  weight [float4e2m1, NVFP4 y_scale] -> Identity -> weight_nvfp4 [int8] -> MatMul
  ```

  The weight's encoding:

  ```json
  {"name": "weight", "output_dtype": "float4e2m1", "axis": 1, "block_size": 16,
   "y_scale": {"x": [[448.0, 1.875, ...]], "x_scale": 0.00123, "input_dtype": "float8e4m3fn"}}
  ```

  Versions below 2.1.0 can't describe the FP8 block scales, so they raise.
- **`sim.to_onnx_qdq` (PR 5).** The block scale is a DequantizeLinear of the FP8 scales, which
  the shared `_add_onnx_qdq_nodes_ir` already builds for double-quantized encodings. The rest is
  the MXFP4 chain: the FP4 Q/DQs are inserted first, and the INT8 Q/DQ takes the FP4 DQ output,
  `<weight>_nvfp4_dq`. The opset is raised to at least 23.
- **`encodings_to_onnx_qdq` (PR 5).** Converting an exported FP4-INT8 model and its encodings
  needs the same handling, for MXFP4 too. It now raises the opset to 23 for FP4, and inserts
  the FP4 Q/DQs before the others. Otherwise, with `prequantize_constants`, the INT8 stage on
  the `Identity` alias counts as a constant and is folded straight from the weight, which
  drops the FP4 stage.

### Import

Not supported, as for MXFP4. `from_onnx_qdq` raises `NotImplementedError` for any
floating-point Q/DQ, which includes NVFP4's FP8 scale DequantizeLinear.

## Pull requests

| PR | Issue | Adds | Visibility |
|---|---|---|---|
| 1 | [#8509](https://github.com/qcom-ai-hub/aimet/issues/8509) | `_NVFP4Encoding` (FP8 block scales x float32 meta scale, 2.1.0 encoding dict) | Internal |
| 2 | [#8510](https://github.com/qcom-ai-hub/aimet/issues/8510) | `_nvfp4.snap_to_nvfp4` (scale recovery and snapping) and `_NVFP4Encoding.quantize_dequantize` | Internal |
| 3 | [#8511](https://github.com/qcom-ai-hub/aimet/issues/8511) | `set_nvfp4_int8_for_params`, sharing its implementation with MXFP4; exact INT8 grid from codes | Public |
| 4 | [#8512](https://github.com/qcom-ai-hub/aimet/issues/8512) | 2.1.0 JSON encodings export | Public behavior of `sim.export` |
| 5 | [#8513](https://github.com/qcom-ai-hub/aimet/issues/8513) | NVFP4-INT8 export to JSON (2.1.0) and ONNX QDQ | Public behavior of the existing export APIs |

The PRs are stacked on top of the MXFP4-INT8 PRs, in one GitHub stack.

## Known limitations

- **The meta scale must follow NVIDIA's recipe.** Recovery assumes the block with the largest
  value has `scale_q = 448`. A weight quantized with another meta scale is rejected, even if
  it is NVFP4.
- **"Already NVFP4" is checked up to rounding,** so a weight that is off the NVFP4 grid by less
  than the tolerance is accepted, and simulated with its own values.
- **The export can differ from the sim at the rounding level.** The sim's INT8 stage quantizes the
  stored weight. The exported INT8 stage quantizes the FP4 DequantizeLinear output, which can
  differ from it by the rounding tolerance above, and so can round differently at near-ties.
  INT8 ties are also tracked in [#8502](https://github.com/qcom-ai-hub/aimet/issues/8502).
- **ONNX Runtime can't run the FP4 Q/DQ,** as for MXFP4.
