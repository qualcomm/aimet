.. include:: ../abbreviation.txt

.. _genai-guide-weight-scheme:

###############################
Step 4: Recover weight accuracy
###############################

This step chooses the INT4 weight scheme and, where needed, a technique that optimizes the weight encodings. Keep the
activations at FP16 while you choose, as in the *weights only* candidate of :ref:`step 3 <genai-guide-sensitivity>`,
so that each result reflects the weights alone.

Weight options
==============

The options are ordered from the finest granularity, which is the most accurate, to the best on-target performance:

.. list-table::
   :header-rows: 1
   :widths: 22 30 24 24

   * - Scheme
     - ``backbone_weight_type``
     - Pair with
     - On target
   * - INT4 blockwise, block size 16 or 32
     - ``QSpec.blockwise(int4, block_size=16, symmetric=True)``
     - Nothing
     - One scale per block. Check that your target runtime supports it.
   * - INT4 LPBQ, block size 16 or 32
     - ``QSpec.lpbq(int4, block_size=16)``
     - SeqMSE, if needed
     - Runs on per-channel kernels, with an INT4 to INT8 decoding step.
   * - INT4 per-channel (PCQ)
     - ``QSpec.per_channel(int4)``
     - SeqMSE first, then AdaScale if needed
     - Best token rate and time to first token.

Start with INT4 blockwise. It needs no extra technique and shows what INT4 weights can reach on your model. If you need
better on-target performance, move down the table to LPBQ, then PCQ, and use the paired technique to recover the
accuracy that the coarser scheme loses. A smaller block size is more accurate; a larger one is faster.

As soon as an option is within about 5 points of FP16 MMLU and meets your performance needs,
:ref:`stop <genai-guide-stop>` and continue to the activations.

Each option is one ``configure_llm`` call on a new ``QuantizationSimModel``:

.. code-block:: python

    sim = QuantizationSimModel(onnx_model, param_type=int4, activation_type=float16,
                               quant_scheme="min_max", config_file="htp_v73", providers=providers)
    configure_llm(sim, topology,
                  backbone_weight_type=QSpec.lpbq(int4, block_size=16),
                  lm_head_weight_type=QSpec.per_channel(int8))

The LM head stays at INT8 per-channel for every option. For how LPBQ works, see
:ref:`Low-Power Blockwise Quantization <techniques-lpbq>`.

.. _genai-guide-weight-optimization:

Optimize the weight encodings
=============================

LPBQ and PCQ usually need a technique that optimizes the weight encodings using the calibration data. Neither needs a
training pipeline.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - SeqMSE
     - AdaScale
   * - What it does
     - For each layer, searches for the weight encoding that minimizes the error of that layer's output
     - For each decoder block, learns weight quantizer scales by matching the block's float output (blockwise
       knowledge distillation)
   * - Use with
     - LPBQ or PCQ
     - PCQ, when SeqMSE isn't enough
   * - Cost
     - Tens of minutes for 1B to 4B models
     - About 1 to 7 hours, depending on model size and iterations
   * - Data
     - About 20 input dictionaries
     - 32 to 128 samples

Try SeqMSE first: it's much faster. See the Time and CUDA columns in :ref:`Recipes and results
<quantization-genai-recipe>` for measured costs.

Both techniques set the **weight** encodings only. Run them on the new ``QuantizationSimModel`` after
``configure_llm``, then calibrate and evaluate as in :ref:`step 2 <genai-guide-baseline>`.

.. tab-set::

    .. tab-item:: SeqMSE

        Exclude the LM head, which stays at INT8:

        .. code-block:: python

            import aimet_onnx

            aimet_onnx.apply_seq_mse(
                sim,
                feeds[:20],
                num_candidates=20,
                nodes_to_exclude=topology.lm_head,
            )

        See :ref:`Sequential MSE <ptq-seq-mse>` and the :ref:`API <apiref-onnx-seq-mse>`.

    .. tab-item:: AdaScale

        Pass the topology, so that AdaScale knows the decoder block boundaries, and the per-model learning rates
        from ``adascale_model_config_dict``:

        .. code-block:: python

            from aimet_onnx.adascale import apply_adascale, adascale_model_config_dict

            apply_adascale(
                sim,
                feeds,  # up to 128 samples
                adascale_model_config_dict[hf_model.config.model_type],
                num_iterations=2048,  # reduce for larger models
                topology=topology,
            )

        Don't call ``compute_encodings`` before AdaScale. See :ref:`AdaScale <ptq-adascale>` and the
        :ref:`API <apiref-onnx-adascale>`.

.. tip::

   Both techniques save copies of the full model to a temporary directory while they run. For multi-billion
   parameter models, set ``TMPDIR`` to a disk with enough space for several copies.

..
   TODO(docs-restructure): the published recipes also set private knobs (quantsim.op_types_to_tie_qtzrs,
   _quantize_subgraphs, op_outputs_to_ignore, _low_memory_ort_sessions, adascale _BLOCKWISE_SAMPLING /
   _COMPILE_WEIGHT_QDQ) and pre-compute param encodings with sim._compute_param_encodings. Decide which become
   public defaults or arguments so this guide can reproduce the recipe numbers with public APIs only.

Next
====

:ref:`Step 5: Recover activation accuracy <genai-guide-spinquant>`
