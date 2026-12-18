.. include:: ../abbreviation.txt

.. _quantization-genai-recipe:

.. _quantization-genai-recipe-torch:

###################
Recipes and results
###################

This page lists the end-to-end recipes we used to quantize popular LLMs and VLMs to INT4 weights and INT16
activations, with the accuracy each one reaches. Each recipe is a combination of the steps in this guide:

- **Recipe 1: PCQ + SpinQuant + AdaScale.** Per-channel INT4 weights (:ref:`weight scheme <genai-guide-weight-scheme>`),
  :ref:`SpinQuant <genai-guide-spinquant>` rotations, then :ref:`AdaScale <genai-guide-weight-optimization>`.
- **Recipe 2: LPBQ + SeqMSE.** Blockwise INT4 weights with ``block_size=64``
  (:ref:`weight scheme <genai-guide-weight-scheme>`), then :ref:`SeqMSE <genai-guide-weight-optimization>`.

Some models use a variant, for example SpinQuant R2 (and R3) instead of R1, or SpinQuant combined with LPBQ +
SeqMSE. The Recipe column and the linked config show the exact recipe for each row.

Use these results to pick a starting recipe for a model close to yours, then apply it with the ``aimet-onnx`` APIs
as described in the previous steps.

.. note::

    The results were produced with `GenAI Lab <https://github.com/qualcomm/aimet/tree/develop/GenAILab>`_, a helper
    framework in the AIMET repository that wires the AIMET APIs together for fast experimentation. GenAI Lab is not
    shipped in the ``aimet-onnx`` or ``aimet-torch`` packages and is not a supported end-user interface. See
    :ref:`Reproduce the results <quantization-genai-recipe-reproduce>`.

The quantized artifacts are not directly deployable on target hardware. See :ref:`Export and deploy
<genai-guide-deploy>`.

Accuracy results
================

We report:

- `Perplexity (PPL) <https://en.wikipedia.org/wiki/Perplexity>`_ on WikiText (English)
- `MMLU <https://huggingface.co/datasets/cais/mmlu>`_
- End-to-end runtime for each quantization recipe
- Peak CUDA memory usage during quantization

All models use a sequence length of ``2048`` tokens and a context length of ``4096`` tokens. The FP32 row for
each model is the unquantized baseline. The following settings are common across all models:

- Embedding: INT16
- LM Head weights: INT8
- Calibration: ``num_iterations=20``
- SeqMSE: ``num_iterations=20``

The KV cache precision varies per model and is shown on the second line of the Acts column. AdaScale
``num_batches`` and ``num_iterations`` vary per model and are noted in the Recipe column as
``AdaScale (b=<num_batches>, i=<num_iterations>)``. Each quantized row's Recipe cell links its GenAI Lab YAML
config.

.. tab-set::
    :sync-group: platform

    .. tab-item:: aimet-onnx
        :sync: onnx

        .. recipe-results:: data/llm_recipe_results.csv
           :page: onnx

    .. tab-item:: aimet-torch
        :sync: torch

        Models are quantized with ``aimet-torch`` and evaluated on ``aimet-onnx``. Due to PyTorch limitations, some
        functional operations (``torch.nn.functional``) cannot have quantizers inserted, which makes a
        mixed-precision profile such as an INT8 KV cache hard to apply directly. Evaluating on ``aimet-onnx`` gives a
        static graph with quantizers on all activations and a more accurate simulation.

        .. recipe-results:: data/llm_recipe_results.csv
           :page: torch

System requirements
===================

- Operating system: Linux
- Hardware: CUDA-enabled GPU with at least 40 GB of memory. The CUDA (GB) column shows the peak for each recipe.

.. _quantization-genai-recipe-reproduce:

Reproduce the results
=====================

Clone the AIMET repository and set up GenAI Lab by following its
`README <https://github.com/qualcomm/aimet/tree/develop/GenAILab>`_, then run the config linked from the Recipe column of the
results table from the repository root. To reproduce an FP32 baseline, take any config for that model and remove its
``precision`` and ``recipe`` sections.

.. tab-set::
    :sync-group: platform

    .. tab-item:: aimet-onnx
        :sync: onnx

        .. code-block:: bash

            python -m GenAILab --framework onnx \
                --config GenAILab/configs/recipes/llama-3.2-1b-instruct/pcq_spinquant_r1_adascale.yaml

    .. tab-item:: aimet-torch
        :sync: torch

        Install both ``aimet-torch`` and ``aimet-onnx``. Add a top-level ``eval_in_onnx: true`` line to the
        config, then run it with ``aimet-torch``:

        .. code-block:: bash

            echo "eval_in_onnx: true" >> GenAILab/configs/recipes/llama-3.2-1b-instruct/lpbq_seqmse.yaml
            python -m GenAILab --framework torch \
                --config GenAILab/configs/recipes/llama-3.2-1b-instruct/lpbq_seqmse.yaml

        This exports the quantized model and an ``onnx_eval_config.yaml`` to
        ``GenAILab/artifacts/exports/<model>_<timestamp>/``. The metrics this run prints are evaluated in
        ``aimet-torch`` and are not the reported numbers. Evaluate the export on ``aimet-onnx`` to get the reported
        numbers:

        .. code-block:: bash

            python -m GenAILab --framework onnx \
                --config GenAILab/artifacts/exports/<model>_<timestamp>/onnx_eval_config.yaml

FAQs
====

#. Why does computing MMLU take a long time?
    - MMLU has thousands of questions across 57 subjects, so it is slow even on high-end GPUs. To trade accuracy
      for speed, replace ``MMLU`` in the config with ``MMLU1000``, which evaluates a fixed subset of 1000
      questions.

#. Why are the results reported with ``aimet-onnx``?
    - See :ref:`Why aimet-onnx for GenAI <genai-guide-why-onnx>`.

#. When should I choose Recipe 1 vs Recipe 2?
    - See :ref:`Step 4: Recover weight accuracy <genai-guide-weight-scheme>`.

#. Why does Qwen 2.5 need an INT16 KV cache?
    - See :ref:`KV cache precision <genai-guide-kv-cache>`.

Contact us
==========

Reach out if you have trouble with these recipes or applying them to similar models:
`Slack community <https://qualcomm-ai-hub.slack.com/archives/C08JKBE0UHY>`_.
