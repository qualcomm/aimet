.. include:: ../abbreviation.txt

.. _genai-guide-spinquant:

###################################
Step 5: Recover activation accuracy
###################################

This step makes INT16 activations work and chooses the KV cache precision. Keep the weights at FP16 while you choose,
as in the *activations only* candidate of :ref:`step 3 <genai-guide-sensitivity>`, so that each result reflects the
activations alone. Try the options in this order, and :ref:`stop <genai-guide-stop>` as soon as the model is within
about 5 points of FP16 MMLU:

#. :ref:`SpinQuant <genai-guide-spinquant-apply>` rotations.
#. :ref:`Mixed precision <genai-guide-mixed-precision>`: some layers with FP16 activations.

Then choose the :ref:`KV cache precision <genai-guide-kv-cache>`.

.. _genai-guide-spinquant-apply:

Remove outliers with SpinQuant
==============================

LLM activations contain a few channels with values far larger than the rest. To cover them, the quantization grid
has to be wide, which wastes most of its levels on the remaining values. :ref:`SpinQuant <ptq-spinquant>` multiplies
weights and activations by orthogonal (Hadamard) rotation matrices that spread the outliers across all channels. In
floating point the model computes the same function, but the rotated tensors are much easier to quantize.

SpinQuant can insert rotations at three places:

- **R1** rotates the residual stream, after fusing the RMSNorm scales into the following linear layers. It is
  absorbed into the weights, so it adds no operations at inference time.
- **R2** applies a per-head rotation across the attention head dimension, absorbed into the value and output
  projections. It isn't supported for models with fused QKV projections (such as Phi-3) or linear-attention blocks
  (such as Qwen3.5).
- **R3** rotates the queries and keys after the rotary embedding. It can't be absorbed into weights, so it inserts
  new ``MatMul`` operations into the graph.

Start with R1. If it isn't enough, add R2 and R3. The published recipes use R1 for most models, R2 for Gemma 3, and
R2 + R3 for Qwen3-0.6B; see :ref:`Recipes and results <quantization-genai-recipe>` for a model close to yours.

SpinQuant rotates the **float** ONNX model in place, so apply it to a fresh copy of the float model for each
combination you try, and **before** you create the ``QuantizationSimModel``: R3 inserts new operations that only a
simulation built afterwards can quantize. Reuse the topology from step 1:

.. literalinclude:: ../snippets/onnx/apply_spinquant.py
    :language: python
    :start-after: # [spinquant-apply]
    :end-before: # End of [spinquant-apply]

For a VLM, also pass the vision encoder graph and the embedding table (``visual_model=`` and ``embedding=``) so that
the rotations stay consistent across them.

Then create the activations-only candidate from the rotated model, calibrate it, and evaluate it. For the full option
list, see :ref:`SpinQuant <ptq-spinquant>` and the :ref:`aimet_onnx.spinquant API <apiref-onnx-spinquant>`.

.. _genai-guide-mixed-precision:

Run sensitive layers with FP16 activations
==========================================

If SpinQuant doesn't bring the model within target, keep the activations of the most sensitive layers at FP16 and
quantize the rest to INT16.

Per-quantizer sensitivity analysis measures, for each quantizer, how much enabling it alone changes the model output
compared with the float model. For LLMs, the metric is the PSNR of the top-k logits. Run it on a calibrated
activations-only candidate (with SpinQuant applied, if it helped):

.. code-block:: python

    from aimet_onnx.analysis import (
        make_topk_logit_psnr_metric,
        analyze_per_quantizer_sensitivity,
        group_by_op_name,
    )

    metric = make_topk_logit_psnr_metric(fp_session, eval_feeds[:4], k=10)
    scores = analyze_per_quantizer_sensitivity(sim, metric, group_fn=group_by_op_name(sim))

``scores`` maps each ONNX node name to its sensitivity, most sensitive first. Raise the activations of the most
sensitive nodes to FP16 with :func:`~aimet_onnx.lite_mp.flip_layers_to_higher_precision`, then recalibrate and
evaluate:

.. code-block:: python

    from aimet_onnx.lite_mp import flip_layers_to_higher_precision

    flip_layers_to_higher_precision(sim, scores, percent_to_flip=5, override_precision=float16)

Increase ``percent_to_flip`` until the model is within target. Fewer FP16 layers run faster on target, so stop at the
smallest percentage that works, and keep ``scores``: step 6 applies the same layers to the combined model.

See the :ref:`aimet_onnx.analysis.sensitivity API <apiref-onnx-sensitivity>`.

.. _genai-guide-kv-cache:

Choose the KV cache precision
=============================

The KV cache is one of the largest tensors on device. An INT8 cache uses half the memory and bandwidth of an INT16
cache, so it runs faster on target. Try INT8 first:

.. code-block:: python

    configure_llm(sim, topology, kv_cache_type=int8)

Most models in :ref:`Recipes and results <quantization-genai-recipe>` stay within target with an INT8 cache. Some
don't: Qwen 2.5 (0.5B and 1.5B) has a wide dynamic range in its KV cache activations, which INT8's 256 levels can't
cover as well as INT16's 65,536. If INT8 costs too much MMLU, use ``kv_cache_type=int16``.

Next
====

:ref:`Step 6: Combine and verify <genai-guide-combine>`
