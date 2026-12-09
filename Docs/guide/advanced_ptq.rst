.. include:: ../abbreviation.txt

.. _guide-advanced-ptq:

###############################
Step 6: Advanced PTQ techniques
###############################

If the model is sensitive to **weight** quantization (accuracy is good at W16A16 but drops at W8A16), AIMET's
post-training quantization (PTQ) techniques can improve the quantized weights using only unlabeled calibration
data, with no training.

Apply AdaRound
==============

The recommended technique is :ref:`Adaptive rounding (AdaRound) <ptq-adaround>`. Instead of rounding each weight to
the nearest quantization level, AdaRound learns, layer by layer, whether to round each weight up or down so that the
layer's output stays as close as possible to the floating-point output. The learned rounding is folded into the
weights.

.. literalinclude:: ../snippets/onnx/apply_adaround.py
    :language: python
    :start-after: # Step 1
    :end-before: # End of step 1

AdaRound sets and freezes the weight encodings. Compute the remaining activation encodings, then evaluate:

.. literalinclude:: ../snippets/onnx/apply_adaround.py
    :language: python
    :start-after: # Step 2
    :end-before: # End of step 2

After AdaRound, **repeat steps 3 to 5** on the AdaRounded model: re-check the baseline precision and apply mixed
precision if needed.

Other techniques
================

These techniques address more specific problems. See the :ref:`Techniques reference <techniques-index>` for when each
one applies.

- :ref:`Batch norm folding <ptq-bnf>` and :ref:`Cross-layer equalization <ptq-cle>`: models with depthwise-separable
  convolutions, whose per-channel weight ranges vary widely.
- :ref:`Sequential MSE <ptq-seq-mse>`: optimizes weight encodings layer by layer to minimize output error. Faster than
  AdaRound and often a good alternative to it.

Next
====

If the model meets your targets, :ref:`export and deploy it <opt-guide-on-target-inference>`. Otherwise, continue to
:ref:`Step 7: Quantization-aware training <guide-qat>`.
