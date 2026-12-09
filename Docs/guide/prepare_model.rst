.. include:: ../abbreviation.txt

.. _guide-prepare-model:

#########################
Step 1: Prepare the model
#########################

AIMET quantizes a model in its own framework's format. This guide uses ``aimet-onnx``, which has the fastest
turnaround for calibration, mixed precision, and PTQ techniques, and whose static graph matches what the target
runtime executes. If you need quantization-aware training, you will switch to ``aimet-torch`` in
:ref:`step 7 <guide-qat>` only.

Convert the model to ONNX
=========================

If you start from a PyTorch model, export it with ``torch.onnx.export``. Skip this step if you already have an ONNX
model.

.. literalinclude:: ../snippets/onnx/apply_quantsim.py
    :language: python
    :start-after: # Load the model
    :end-before: # End of loading the model

Export with the input shapes you plan to deploy with. A fixed batch size and input resolution give the target
runtime the most room to optimize.

Simplify the graph (optional)
=============================

Simplifying the ONNX graph folds constants and removes redundant operations before quantization. It's not required,
but it can improve both accuracy and on-target performance because fewer operations need quantizers.

.. literalinclude:: ../snippets/onnx/apply_quantsim.py
    :language: python
    :start-after: # Prepare model with onnx-simplifier
    :end-before: # End of prepare model

Prepare representative data
===========================

Every later step needs a small set of **representative, unlabeled** input samples for calibration: typically 500
to 1,000 samples drawn from your training or validation set. You also need your existing **evaluation pipeline**
so you can measure the accuracy of each quantized model.

.. literalinclude:: ../snippets/onnx/apply_quantsim.py
    :language: python
    :start-after: # Set up dataloader
    :end-before: # End of setting up dataloader

Staying in PyTorch
==================

To quantize with ``aimet-torch`` instead, your model must follow the
:ref:`PyTorch model guidelines <torch-model-guidelines>`. For example, operations written with
``torch.nn.functional`` in the forward pass must be ``torch.nn.Module`` objects so that AIMET can place quantizers
on them. The :ref:`model preparer <apiref-torch-model-preparer>` rewrites many models automatically, and the
:ref:`model validator <apiref-torch-model-validator>` reports what still needs to change.

Next
====

:ref:`Step 2: Calibrate and evaluate <techniques-ptq>`
