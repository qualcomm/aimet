.. include:: ../abbreviation.txt

.. _genai-guide-combine:

##########################
Step 6: Combine and verify
##########################

Steps 4 and 5 chose the weight and activation recipes separately, each with the other side at FP16. Quantization
errors from weights and activations add up, so check the combination before you export it.

Build the combined candidate
============================

Start from the float model, with the SpinQuant rotations from step 5 if you chose any, and create one
``QuantizationSimModel`` with both choices:

.. code-block:: python

    apply_spinquant(onnx_model, topology=topology)  # if step 5 chose SpinQuant

    sim = QuantizationSimModel(onnx_model, param_type=int4, activation_type=int16,
                               quant_scheme="min_max", config_file="htp_v73", providers=providers)
    configure_llm(sim, topology,
                  kv_cache_type=int8,                               # from step 5
                  backbone_weight_type=QSpec.per_channel(int4),     # from step 4
                  lm_head_weight_type=QSpec.per_channel(int8))

    # From step 5, if it chose mixed precision: FP16 activations on the same layers.
    # Passing the current weight type leaves the weight quantizers unchanged.
    flip_layers_to_higher_precision(sim, scores, percent_to_flip=5, override_precision=(int4, float16))

    # From step 4, if it chose SeqMSE or AdaScale.
    aimet_onnx.apply_seq_mse(sim, feeds[:20], num_candidates=20, nodes_to_exclude=topology.lm_head)

Then calibrate the activation encodings and evaluate, as in :ref:`step 2 <genai-guide-baseline>`.

Verify
======

- **Within about 5 points of FP16 MMLU.** The recipe is done. :ref:`Export and deploy it <genai-guide-deploy>`.
- **Too far from FP16.** Go back to whichever of step 4 or step 5 had the smaller margin, and try its next option.
  For example, use a smaller block size, switch from SeqMSE to AdaScale, add SpinQuant rotations, or raise the
  percentage of FP16 activation layers.

Next
====

:ref:`Step 7: Export and deploy <genai-guide-deploy>`
