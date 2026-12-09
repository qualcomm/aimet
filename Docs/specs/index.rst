:icon: file-text

.. _specs-index:

################################
Specifications and configuration
################################

File formats, configuration, and conversion utilities.

- :ref:`Runtime configuration <quantsim-runtime-config>`: the JSON file that tells QuantSim which quantization rules
  the target runtime follows.
- :ref:`Encoding format specification <quantsim-encoding-spec>`: the format of the encodings file that
  :func:`QuantizationSimModel.export` writes.
- :ref:`Convert encodings to ONNX QDQ <techniques-onnx-qdq>`: turn an exported model and encodings file into an ONNX
  QDQ model.
- :ref:`PyTorch model guidelines <torch-model-guidelines>`: how to write a PyTorch model that ``aimet-torch`` can
  quantize.

.. toctree::
   :hidden:

   Runtime configuration <runtime_config>
   Encoding format specification <encoding_spec>
   Convert encodings to ONNX QDQ <onnx_qdq>
   PyTorch model guidelines <torch_model_guidelines>
