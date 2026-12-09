.. include:: ../abbreviation.txt

.. _guide-amp:

#################################
Step 5: Automatic mixed precision
#################################

Lite-MP raises a fixed percentage of layers to one higher precision. :ref:`Automatic mixed precision (AMP)
<featureguide-amp>` searches more broadly: it considers several candidate precisions per layer group and finds a
profile that meets an accuracy target you set, while keeping as much of the model as possible at the lowest
precision. The search takes significantly longer than Lite-MP.

AMP is a good fit when:

- You want to mix more than two precisions. A candidate set that works for a wide range of models is
  ``(W8A8, W8A16, FP16)``.
- You have a concrete accuracy target. AMP uses it to decide how many layers to raise and to which precision.

For most models, AMP finds a profile that keeps accuracy close to floating point while running most of the model in
integer precision.

Apply AMP
=========

AMP needs two callbacks in addition to the calibration data: one that evaluates accuracy on a small subset (used
during the search), and one that evaluates on the full set. For the full procedure, see
:ref:`Automatic mixed precision <featureguide-amp>` and the :ref:`aimet_onnx.mixed_precision API <api-onnx-amp>`.

After AMP returns, recalibrate if needed, evaluate the model with your full evaluation pipeline, and export it.

Next
====

If the model now meets your accuracy and latency targets, :ref:`export and deploy it <opt-guide-on-target-inference>`.
If you need more performance and the model is sensitive to weight quantization, continue to
:ref:`Step 6: Advanced PTQ techniques <guide-advanced-ptq>`.
