.. include:: ../abbreviation.txt

.. _guide-qat:

###################################
Step 7: Quantization-aware training
###################################

Most models reach integer precision (W8A8 or W8A16) with the previous steps. Rarely, when you need most or all of
the model at W8A8 or W8A16 for latency and PTQ plus mixed precision isn't enough, quantization-aware training (QAT)
can close the gap.

Is QAT worth it?
================

QAT fine-tunes the model with quantizers in the loop, so the weights adapt to quantization noise. It costs about as
much as training:

- You need a training pipeline, labeled data, and a hyperparameter search.
- You must tune and monitor the training run to get good results.
- It takes much longer to converge than any PTQ technique.

QAT also works best from a good starting point. Apply PTQ first, so QAT starts from a reasonably accurate quantized
model.

The QAT workflow
================

QAT runs in ``aimet-torch``, since it needs PyTorch's training loop:

#. Create an ``aimet_torch`` :class:`QuantizationSimModel` from your PyTorch model and calibrate it.
#. Train the simulation model with your training pipeline, using a small learning rate.
#. Export the trained simulation model to ONNX together with its encodings.
#. Back in ``aimet-onnx``, **repeat steps 3 to 5**: re-check accuracy, apply mixed precision if needed, and deploy.

For the full procedure, including the variants with and without range learning and hyperparameter
recommendations, see :ref:`Quantization-aware training <techniques-qat>`.

Next
====

:ref:`Step 8: Export and deploy <opt-guide-on-target-inference>`
