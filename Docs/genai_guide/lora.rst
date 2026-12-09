.. include:: ../abbreviation.txt

.. _genai-guide-lora:

########################
Advanced: Quantized LoRA
########################

Low-rank adaptation (LoRA) fine-tunes an LLM by training small adapter matrices next to the frozen base weights.
When the base model runs quantized on device, train the adapters against the *quantized* base model so they learn
to compensate for its quantization error.

AIMET supports two workflows:

- :ref:`QW-LoRA <featureguide-qw-lora>`: quantize the base model weights, then train the adapters in floating point
  on top of them.
- :ref:`QWA-LoRA <featureguide-qwa-lora>`: train the adapters with both weights and activations quantized.

Both run in ``aimet-torch``. For the ONNX side, see the :ref:`aimet_onnx.peft <apiref-onnx-peft>` and
:ref:`aimet_onnx.experimental.lora <apiref-onnx-lora>` APIs.
