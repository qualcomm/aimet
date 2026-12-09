:icon: sparkles

.. include:: ../abbreviation.txt

.. _genai-guide-index:

#####################
Quantize GenAI models
#####################

This guide walks you through quantizing a large language model (LLM) or vision-language model (VLM) to INT4 weights
and INT16 activations (W4A16) with the ``aimet-onnx`` APIs. Follow the steps in order. Each one tells you how to
judge whether you are done or should continue.

For vision, audio, and other non-generative models, follow the
:ref:`non-GenAI guide <tutorials-quantization-workflow>` instead.

Before you start, complete the :ref:`Quick start <install-quick-start>` and read
:ref:`Quantization essentials <get-started-essentials>`.

What's different about GenAI models
===================================

The non-GenAI workflow (calibrate, then raise sensitive layers to higher precision) doesn't carry over to LLMs as-is:

- **Weights dominate.** An LLM's memory footprint and token rate on device are bound by weight size, so weights are
  quantized to **INT4**. At 4 bits, plain calibration loses too much accuracy, and techniques that optimize the
  weight encodings become essential.
- **Activations have outliers.** A few channels in LLM activations are orders of magnitude larger than the rest.
  Activations are kept at **INT16**, and rotation techniques such as SpinQuant remove the outliers.
- **The KV cache is a separate precision decision.** The key and value caches are large on-device tensors. INT8
  halves their memory, but some models need INT16.
- **Everything is bigger.** Calibration and optimization run on a GPU, take tens of minutes to hours, and need tens of
  gigabytes of GPU memory. See the per-model time and memory in :ref:`Recipes and results <quantization-genai-recipe>`.

.. _genai-guide-why-onnx:

Why ``aimet-onnx``
==================

This guide uses ``aimet-onnx`` because:

- Its static graph gives full quantization coverage, including functional operations that ``aimet-torch`` cannot
  instrument easily, and an accurate mixed-precision simulation, for example an INT8 KV cache.
- The ONNX graph is the natural starting point for hardware adaptation with QAIRT and for other runtimes that consume
  ONNX.

You may prefer ``aimet-torch`` if you want to stay in the PyTorch ecosystem or calibrate with PyTorch datasets and
dataloaders. Most techniques in this guide have an ``aimet-torch`` equivalent; see the
:ref:`Techniques reference <techniques-index>`.

The workflow
============

The workflow follows the same idea as the :ref:`non-GenAI guide <tutorials-quantization-workflow>`: measure, find
what limits accuracy, apply the technique that targets it, and measure again. What differs are the techniques, and
that weights and activations are fixed separately.

.. raw:: html
   :file: ../images/genai_guide/genai_workflow.svg

#. :ref:`Prepare the model <genai-guide-prepare-model>`. Export the Hugging Face model to ONNX with a static KV cache,
   and analyze its decoder topology.
#. :ref:`Create the QuantizationSimModel and an FP16 reference <genai-guide-baseline>`. Set up the evaluation every
   later decision is based on: MMLU of each candidate, compared with the full model at FP16.
#. :ref:`Find what's sensitive <genai-guide-sensitivity>`. Quantize only the weights, then only the activations, to see
   which one loses the accuracy.
#. :ref:`Recover weight accuracy <genai-guide-weight-scheme>`. Choose INT4 blockwise, LPBQ, or per-channel weights,
   with SeqMSE or AdaScale where needed.
#. :ref:`Recover activation accuracy <genai-guide-spinquant>`. Apply SpinQuant rotations, then mixed precision if
   needed, and choose the KV cache precision.
#. :ref:`Combine and verify <genai-guide-combine>`. Put the weight and activation choices together and check the
   result against the FP16 reference.
#. :ref:`Export and deploy <genai-guide-deploy>`.

.. _genai-guide-stop:

.. tip::

   **When to stop.** Judge every choice by the MMLU drop from the full-model FP16 reference. As soon as a recipe is
   within about **5 points absolute** of FP16 MMLU, it is good enough: stop, and don't explore the remaining
   options.

:ref:`Recipes and results <quantization-genai-recipe>` lists the recipes we found for popular LLMs and VLMs. Start
from the recipe for the model closest to yours to skip most of the exploration.

.. note::

   **About GenAI Lab.** The AIMET repository includes `GenAI Lab
   <https://github.com/qualcomm/aimet/tree/develop/GenAILab>`_, a helper framework that wires these APIs together
   behind YAML configs for fast experimentation. We used it to produce the published recipe results. GenAI Lab is
   not shipped in the AIMET packages and is not the primary interface for AIMET users. This guide teaches the
   ``aimet-onnx`` APIs it is built on.

System requirements
===================

- Linux with a CUDA-enabled GPU.
- At least 40 GB of GPU memory for models up to about 4B parameters. Larger models and AdaScale need more.
- Enough disk space for several copies of the ONNX model. AIMET writes temporary model copies during
  optimization, so point ``TMPDIR`` at a large disk.

.. toctree::
   :hidden:

   1. Prepare the model <prepare_model>
   2. Create QuantSim and FP16 reference <baseline>
   3. Find what's sensitive <sensitivity>
   4. Recover weight accuracy <weights>
   5. Recover activation accuracy <activations>
   6. Combine and verify <combine>
   7. Export and deploy <deploy>
   Recipes and results <recipes>
   Quantized LoRA <lora>
