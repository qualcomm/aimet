:icon: route

.. include:: ../abbreviation.txt

.. _tutorials-quantization-workflow:

.. _guide-index:

#########################
Quantize non-GenAI models
#########################

This guide walks you through quantizing a vision, audio, or other non-generative model with AIMET, from a trained
floating-point model to a quantized model ready to deploy. Follow the steps in order. Each step tells you how to
decide whether you are done or should continue to the next one.

For large language models (LLMs) and vision-language models (VLMs), follow the
:ref:`GenAI guide <genai-guide-index>` instead. Their size and accuracy behavior call for a different set of
techniques.

Before you start, complete the :ref:`Quick start <install-quick-start>` and read
:ref:`Quantization essentials <get-started-essentials>`.

The accuracy and performance trade-off
======================================

.. raw:: html
   :file: ../images/guide/accuracy_performance_tradeoff.svg

Quantizing a model gives you faster inference, lower memory usage, and lower power consumption on device, at the
cost of some task accuracy (for example top-1 accuracy for classification, or mIoU for segmentation).

In general, the lower the precision, the larger the performance gain and the larger the accuracy loss. How large the
loss is depends on the model: some models quantize to INT8 with almost no loss, while others need higher precision
in some or all layers. The goal of this workflow is to find **the lowest precision that meets your accuracy
target**, with as little engineering effort as possible.

The workflow
============

.. raw:: html
   :file: ../images/guide/basic_workflow.svg

#. :ref:`Prepare the model <guide-prepare-model>`. Export a PyTorch model to ONNX and optionally simplify the graph.
#. :ref:`Calibrate and evaluate <techniques-ptq>`. Learn the core loop you'll repeat in every later step: create a
   ``QuantizationSimModel``, calibrate it, evaluate it, and export it.
#. :ref:`Find a baseline precision <guide-baseline>`. Evaluate W8A8, W8A16, W16A16, and FP16, and learn whether the
   model is sensitive to weight or activation quantization.
#. :ref:`Apply Lite mixed precision <guide-lite-mp>`. Keep a small percentage of the most sensitive layers at higher
   precision.
#. :ref:`Apply Automatic mixed precision <guide-amp>`. Search for a mixed-precision profile that meets an accuracy
   target.
#. :ref:`Apply advanced PTQ techniques <guide-advanced-ptq>`. Recover accuracy lost to weight quantization with
   AdaRound.
#. :ref:`Apply quantization-aware training <guide-qat>`. Fine-tune with quantization in the loop, only if the
   previous steps are not enough.
#. :ref:`Export and deploy <opt-guide-on-target-inference>`. Run the quantized model with Qualcomm\ |reg| AI Hub,
   the Qualcomm AI Runtime SDK, or ONNX Runtime.

If you get stuck, see :ref:`Troubleshooting <opt-guide-quantization-debugging-guidelines>`.

The following diagram shows the decisions between steps 3 and 7 in more detail.

.. raw:: html
   :file: ../images/guide/detailed_workflow.svg

.. tip::

   Most models reach their target with steps 1 to 5. Steps 6 and 7 take more time and effort, so try them only when
   mixed precision doesn't give you the latency you need.

.. toctree::
   :hidden:

   1. Prepare the model <prepare_model>
   2. Calibrate and evaluate <calibrate>
   3. Find a baseline precision <baseline>
   4. Lite mixed precision <lite_mp>
   5. Automatic mixed precision <amp>
   6. Advanced PTQ techniques <advanced_ptq>
   7. Quantization-aware training <qat>
   8. Export and deploy <deploy>
   Troubleshooting <troubleshooting>
