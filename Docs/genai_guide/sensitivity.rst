.. include:: ../abbreviation.txt

.. _genai-guide-sensitivity:

#############################
Step 3: Find what's sensitive
#############################

Weight quantization and activation quantization lose accuracy for different reasons, and AIMET fixes them with
different techniques. Before you apply any technique, find out which one your model is sensitive to. Quantize one
side while the other stays at FP16, and compare each result with the :ref:`FP16 reference <genai-guide-reference>`:

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Candidate
     - Weights
     - Activations
     - Measures
   * - Weights only
     - INT4 blockwise, ``block_size=16``
     - FP16
     - Loss from weight quantization
   * - Activations only
     - FP16
     - INT16
     - Loss from activation quantization

Weights only
============

INT4 blockwise with small blocks is the most accurate INT4 scheme, so this candidate shows the loss from INT4 weights
at its smallest:

.. code-block:: python

    sim = QuantizationSimModel(onnx_model, param_type=int4, activation_type=float16,
                               quant_scheme="min_max", config_file="htp_v73", providers=providers)
    configure_llm(sim, topology,
                  backbone_weight_type=QSpec.blockwise(int4, block_size=16, symmetric=True),
                  lm_head_weight_type=QSpec.per_channel(int8))

Activations only
================

.. code-block:: python

    sim = QuantizationSimModel(onnx_model, param_type=float16, activation_type=int16,
                               quant_scheme="min_max", config_file="htp_v73", providers=providers)
    configure_llm(sim, topology, kv_cache_type=int16)

Calibrate and evaluate both candidates as in :ref:`step 2 <genai-guide-baseline>`.

Read the results
================

- **Both are within about 5 points of FP16 MMLU.** Go to :ref:`step 6 <genai-guide-combine>` and check the combined
  model at INT4 blockwise weights and INT16 activations. Continue with steps 4 and 5 only if you need better
  on-target performance, or if the combination falls short.
- **Weights only is too far from FP16.** The model is sensitive to weight quantization. Work through
  :ref:`step 4 <genai-guide-weight-scheme>`.
- **Activations only is too far from FP16.** The model is sensitive to activation quantization. Work through
  :ref:`step 5 <genai-guide-spinquant>`.
- **Both are too far.** Work through both steps. Each one keeps the other side at FP16, so you can tune them
  independently.

Next
====

:ref:`Step 4: Recover weight accuracy <genai-guide-weight-scheme>`
