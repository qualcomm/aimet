.. include:: ../abbreviation.txt

.. _genai-guide-deploy:

#########################
Step 7: Export and deploy
#########################

Export the simulation as an ONNX model and an encodings file:

.. code-block:: python

    sim.export("./export/backbone", "model_sl2048_cl4096")

For models larger than 2 GB, the weights are written as ONNX external data next to the ``.onnx`` file. For a VLM,
export the vision encoder's simulation separately.

The encodings file format is described in the :ref:`Encoding format specification <quantsim-encoding-spec>`. Use
the ``encoding_version`` argument of :func:`QuantizationSimModel.export` to choose a version that your toolchain
reads.

Deploy
======

The exported model is not directly deployable on target hardware. Running an LLM efficiently on device needs
non-trivial adaptation steps. See the `model adaptation guide
<https://github.com/qualcomm/ai-hub-models/blob/main/tutorials/llm/onboarding.md>`_ in Qualcomm\ |reg| AI Hub Models.

Next
====

- :ref:`Recipes and results <quantization-genai-recipe>`: the combinations of these steps that we use for popular
  models, with their accuracy.
- :ref:`Quantized LoRA <genai-guide-lora>`: train LoRA adapters on top of the quantized model.
