.. _apiref-onnx-llm-configurator:

############################
aimet_onnx.llm_configurator
############################

..
  # start-after

Sets the LLM-specific precisions of a :class:`QuantizationSimModel` (KV cache, backbone weights, LM head) from
the model's topology, and ties each KV cache input quantizer to its output.

.. autofunction:: aimet_onnx.llm_configurator.configure_llm

The ``topology`` argument comes from :func:`aimet_onnx.llm_topology.analyze_llm_topology`, documented on the
:ref:`aimet_onnx.spinquant <apiref-onnx-spinquant>` page.

..
  # end-before
