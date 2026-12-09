.. include:: ../abbreviation.txt

.. _genai-guide-prepare-model:

#########################
Step 1: Prepare the model
#########################

``aimet-onnx`` quantizes a static ONNX graph of the model's decoder (the *backbone*). This step exports that graph
from a Hugging Face model and analyzes its structure so that later steps know where the decoder blocks, KV cache, and
LM head are.

Export the backbone to ONNX
===========================

On device, an LLM runs with fixed shapes: it processes a fixed number of tokens per call (the *sequence length*,
for example 2048) against a KV cache of fixed size (the *context length*, for example 4096). Export the model with
those shapes so that the simulation matches what runs on target.

The exported graph must have:

- **Inputs** ``input_ids`` ``[1, SL]``, a 4D additive ``attention_mask`` ``[1, 1, SL, CL]``, ``position_ids``
  ``[1, SL]``, and one ``past_key_{i}_in`` and ``past_value_{i}_in`` ``[1, num_kv_heads, CL - SL, head_dim]`` per
  decoder layer.
- **Outputs** ``logits`` and one ``past_key_{i}_out`` and ``past_value_{i}_out`` per decoder layer.

AIMET identifies the KV cache tensors by these names, so keep them.

Load the model in FP32 with eager attention, wrap it so the KV cache is passed as flat tensors, and export it with
``torch.onnx.export``:

.. literalinclude:: ../snippets/onnx/apply_spinquant.py
    :language: python
    :start-after: # [model-setup]
    :end-before: # End of [model-setup]

.. literalinclude:: ../snippets/onnx/apply_spinquant.py
    :language: python
    :start-after: # [export-onnx]
    :end-before: topology = analyze_llm_topology

..
   TODO(docs-restructure): this example uses GenAI Lab helpers (ONNXExportableModuleWithCache,
   Generator.prepare_inputs, LLM.get_backbone_*_names) to build the static-shape wrapper. Decide whether AIMET
   should ship a public equivalent or the guide should show a self-contained wrapper.

.. note::

   This example uses helpers from GenAI Lab to build the static-shape wrapper, the sample inputs, and the I/O names.
   You can write your own wrapper; it must produce a graph with the inputs and outputs listed above.

A few model-specific details:

- **Tied embeddings.** If the embedding and LM head share one weight, untie them with
  ``aimet_onnx.utils.duplicate_shared_initializers(onnx_model.graph)`` before creating the simulation.
- **Large models.** Models over 2 GB must be saved with ONNX external data.
- **Dynamo exports.** If you export with ``dynamo=True``, run ``fix_node_names_pass`` from
  ``aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx`` on the graph before analyzing it.
- **VLMs.** Export the vision encoder as a separate graph from the language backbone, and feed the backbone
  ``inputs_embeds`` instead of ``input_ids``. Each graph gets its own simulation.

Analyze the topology
====================

:func:`~aimet_onnx.llm_topology.analyze_llm_topology` finds the decoder blocks, their projections, the KV cache
inputs and outputs, and the LM head, using the Hugging Face ``model_type`` to recognize the architecture. Run it once
on the float model. Every later step takes the result:

.. code-block:: python

    from aimet_onnx.llm_topology import analyze_llm_topology

    topology = analyze_llm_topology(onnx_model, hf_model.config.model_type)

Prepare calibration data
========================

Every later step needs inputs to the backbone graph. Build them from a text dataset, for example the WikiText-2
training split:

#. Tokenize the text and split it into samples of ``CL`` tokens.
#. Run each sample through the **float** model as consecutive ``SL``-token chunks, carrying the KV cache from one
   chunk to the next, exactly as the model runs on device. Each chunk gives one input dictionary
   ``{input name: numpy array}`` for the backbone graph.
#. Keep the dictionaries as CPU numpy arrays and reuse them across steps.

The published recipes use 20 samples for calibration, the first 20 input dictionaries for SeqMSE, and up to 128
samples for AdaScale.

Next
====

:ref:`Step 2: Create the QuantizationSimModel and a reference <genai-guide-baseline>`
