.. include:: ../abbreviation.txt

.. _genai-guide-baseline:

#######################################################
Step 2: Create the QuantizationSimModel and a reference
#######################################################

Every decision in this guide compares the accuracy of a quantized candidate with the accuracy of the same model at
FP16. This step shows how to create a candidate, and sets up that comparison.

Choose the evaluation metric
============================

Use a **task accuracy metric** such as `MMLU <https://huggingface.co/datasets/cais/mmlu>`_ to make precision
decisions. Perplexity (PPL) is cheap to compute, but small PPL differences don't reliably predict how much task
accuracy a model loses, so it can't tell you whether a recipe is good enough.

Full MMLU has about 14,000 questions and takes a long time to evaluate for each candidate. A fixed subset of 1,000
questions (*MMLU-1000*) is usually enough to compare candidates. Use the same subset, prompt format, and number of
shots for every candidate.

.. _genai-guide-reference:

Measure the FP16 reference
==========================

Evaluate the full model with FP16 weights and FP16 activations. Building it as a ``QuantizationSimModel`` keeps the
evaluation path identical for the reference and for every candidate:

.. code-block:: python

    from aimet_onnx import QuantizationSimModel, float16

    fp16_sim = QuantizationSimModel(
        model=onnx_model,
        param_type=float16,
        activation_type=float16,
        config_file="htp_v73",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    fp16_mmlu = evaluate_mmlu(fp16_sim.session)

``evaluate_mmlu`` is your evaluation function. It runs each prompt through the session as consecutive ``SL``-token
calls with the KV cache carried over, and compares the logits of the answer tokens (``A``, ``B``, ``C``, ``D``) at the
last position with the correct answer.

The rest of the guide aims for a recipe whose MMLU is within about **5 points absolute** of ``fp16_mmlu``.

Create a candidate
==================

Each candidate is a ``QuantizationSimModel`` with the weight and activation precisions you want to try. Creating a
``QuantizationSimModel`` is cheap compared with evaluating it, so create a new one and calibrate it for every
candidate, rather than changing the precisions of an existing one. Then
:func:`~aimet_onnx.llm_configurator.configure_llm` sets the parts of an LLM that need their own precision, using the
topology from step 1:

.. code-block:: python

    from aimet_onnx import QuantizationSimModel, int4, int8, int16
    from aimet_onnx.defs import QSpec
    from aimet_onnx.llm_configurator import configure_llm

    sim = QuantizationSimModel(
        model=onnx_model,
        param_type=int4,
        activation_type=int16,
        quant_scheme="min_max",
        config_file="htp_v73",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    configure_llm(
        sim,
        topology,
        kv_cache_type=int8,                                # KV cache
        backbone_weight_type=QSpec.lpbq(int4, block_size=32),  # decoder weights
        lm_head_weight_type=QSpec.per_channel(int8),       # LM head
    )

- **Backbone weights.** The INT4 scheme for every weighted ``MatMul``, ``Gemm``, and ``Conv`` except the LM head. See
  :ref:`step 4 <genai-guide-weight-scheme>`.
- **LM head: INT8 per-channel.** The final projection to the vocabulary is very sensitive, and INT8 costs little.
- **KV cache: INT8 or INT16.** ``configure_llm`` also ties each ``past_*_in`` quantizer to its ``past_*_out``, so the
  cache is written and read with the same encoding. See :ref:`step 5 <genai-guide-kv-cache>`.
- **Embedding.** The embedding table is quantized at the activation precision.

..
   TODO(docs-restructure): confirm the embedding table gets an activation-precision quantizer by default (inferred
   from code, not covered by a test).

Calibrate and evaluate
======================

Calibrate the candidate with the input dictionaries you prepared in step 1, then evaluate it the same way as the
reference:

.. code-block:: python

    from aimet_onnx import compute_encodings

    with compute_encodings(sim):
        for feed in calibration_feeds:
            sim.session.run(None, feed)

    drop = fp16_mmlu - evaluate_mmlu(sim.session)

When a step applies a weight technique such as SeqMSE or AdaScale, run it before this calibration: those techniques set
the weight encodings, and calibration then computes the activation encodings.

Next
====

:ref:`Step 3: Find what's sensitive <genai-guide-sensitivity>`
