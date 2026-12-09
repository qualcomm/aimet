.. include:: ../abbreviation.txt

.. _get-started-essentials:

#######################
Quantization essentials
#######################

The guides assume the handful of concepts on this page. For the full detail on each one, follow the links to the
reference.

Precision notation
==================

AIMET docs describe a precision by the bit width of the weights (W) and the activations (A). For example:

- **W8A8**: INT8 weights, INT8 activations.
- **W8A16**: INT8 weights, INT16 activations.
- **W4A16**: INT4 weights, INT16 activations. This is common for LLMs.
- **FP16**: 16-bit floating point, no integer quantization.

Lower bit widths are faster and smaller on device, and lose more accuracy.

Quantizers and encodings
========================

Quantizing a tensor maps each floating-point value onto a grid of :math:`2^{bitwidth}` integer levels, then maps it
back. The grid is described by a **scale** (the distance between levels) and an **offset** (where zero falls). Together
these are the tensor's **encoding**.

.. math::
    x_{int} = clamp\left(\left\lceil\frac{x}{scale}\right\rfloor - offset, q_{min}, q_{max}\right)
    \qquad
    \hat{x} = (x_{int} + offset) * scale

The difference between :math:`x` and :math:`\hat{x}` is **quantization noise**. A larger scale covers a wider range
of values but rounds each one more coarsely. Choosing the encodings well is the core of quantization.

Quantization simulation and calibration
=======================================

AIMET's :class:`QuantizationSimModel` (*QuantSim*) inserts a quantizer on each weight and activation of your model.
The simulated model runs on your CPU or GPU and produces the same quantization noise the quantized model will have on
device, so you can measure its accuracy with your own evaluation pipeline before deploying.

**Calibration** computes the encodings: AIMET runs a few hundred representative samples through the model, observes
the range of each tensor, and sets each quantizer's scale and offset. Calibration needs unlabeled data only.

Most AIMET techniques then **improve** on the calibrated encodings or adjust the model so it is easier to quantize.
See :ref:`Quantization simulation <quantsim-index>` for how encodings are computed and the available quantization
schemes.

Granularity
===========

An encoding can be shared by a whole tensor or computed for smaller parts of it:

- **Per-tensor**: one encoding for the whole tensor. Cheapest, but one outlier affects every value.
- **Per-channel**: one encoding per output channel. The default for weights.
- **Per-block**: one encoding per block of values within a channel. Finer still, and used for INT4 LLM weights in the
  form of :ref:`Low-Power Blockwise Quantization (LPBQ) <techniques-lpbq>`.

The target runtime decides which granularities, symmetric or asymmetric encodings, and operator fusions it supports.
AIMET captures these rules in a :ref:`runtime configuration file <quantsim-runtime-config>`. The default matches
Qualcomm\ |reg| runtimes.

.. _supported_on_target_precisions:

Supported precisions
====================

Before you choose a precision, check what your target runtime supports. AIMET supports FP32, FP16, INT16, INT8, and
INT4 for weights and activations. Common precisions for |qnn|_ are:

.. list-table::
   :widths: 12 8 8
   :header-rows: 1

   * - Precision format
     - Weights
     - Activations
   * - Floating point (no quantization)
     - FP16
     - FP16
   * - Integer W8A16
     - INT8
     - INT16
   * - Integer W8A8
     - INT8
     - INT8
   * - Integer W4A8
     - INT4
     - INT8
   * - Integer W4A16 (LLMs)
     - INT4
     - INT16

Many runtimes also support *mixed precision*, which runs sensitive operations at a higher precision within one
model.

Next
====

Choose the guide that matches your model:

- :ref:`Guide: Non-GenAI models <tutorials-quantization-workflow>`: vision, audio, and other non-generative models.
- :ref:`Guide: GenAI models <genai-guide-index>`: LLMs and VLMs.
