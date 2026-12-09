:icon: layers

.. include:: ../abbreviation.txt

.. _techniques-index:

.. _featureguide-index:

##########
Techniques
##########

This reference describes each AIMET technique in detail: how it works, when to use it, and how to configure it. To
learn which techniques to apply and in what order, follow the :ref:`non-GenAI guide <tutorials-quantization-workflow>`
or the :ref:`GenAI guide <genai-guide-index>` first; they link here where needed.

.. list-table::
   :header-rows: 1
   :widths: 26 44 15 15

   * - Technique
     - Use it to
     - ``aimet-onnx``
     - ``aimet-torch``
   * - **Quantization simulation and formats**
     -
     -
     -
   * - :ref:`Quantization simulation <quantsim-index>`
     - Simulate quantized accuracy and compute encodings
     - Yes
     - Yes
   * - :ref:`Low-Power Blockwise Quantization <techniques-lpbq>`
     - Quantize weights to INT4 with per-block scales that run on per-channel kernels
     - Yes
     - Yes
   * - :ref:`Blockwise quantization <techniques-blockwise>`
     - Quantize weights with per-block scales (not supported on Qualcomm hardware)
     - No
     - Yes
   * - **Graph and weight transforms**
     -
     -
     -
   * - :ref:`Batch norm folding <ptq-bnf>`
     - Fold batch norm layers into adjacent convolution or linear layers
     - Yes
     - Yes
   * - :ref:`Cross-layer equalization <ptq-cle>`
     - Equalize per-channel weight ranges, for depthwise-separable CNNs
     - Yes
     - Yes
   * - :ref:`Batch norm re-estimation <ptq-bn-estimate>`
     - Re-estimate batch norm statistics after QAT
     - No
     - Yes
   * - :ref:`SpinQuant <ptq-spinquant>`
     - Rotate LLM activations and weights to remove outliers
     - Yes
     - Yes
   * - **Weight optimization**
     -
     -
     -
   * - :ref:`AdaRound <ptq-adaround>`
     - Learn how to round each weight, layer by layer
     - Yes
     - Yes
   * - :ref:`Sequential MSE <ptq-seq-mse>`
     - Search weight encodings that minimize each layer's output error
     - Yes
     - Yes
   * - :ref:`AdaScale <ptq-adascale>`
     - Learn weight quantizer scales with blockwise knowledge distillation (LLMs)
     - Yes
     - Yes
   * - :ref:`OmniQuant <ptq-omniquant>`
     - Learn weight quantizer parameters with blockwise knowledge distillation (LLMs)
     - No
     - Yes
   * - **Mixed precision**
     -
     -
     -
   * - :ref:`Lite mixed precision <featureguide-litemp>`
     - Raise a percentage of the most sensitive layers to higher precision
     - Yes
     - No
   * - :ref:`Automatic mixed precision <featureguide-amp>`
     - Search a mixed-precision profile that meets an accuracy target
     - Yes
     - Yes
   * - :ref:`Manual mixed precision <featureguide-mmp>`
     - Set the precision of individual layers yourself
     - No
     - Yes
   * - **Training-based**
     -
     -
     -
   * - :ref:`Quantization-aware training <techniques-qat>`
     - Fine-tune with quantization in the loop
     - No
     - Yes
   * - :ref:`Quantized LoRA <ptq-lora>`
     - Train LoRA adapters on a quantized base model
     - No
     - Yes
   * - **Analysis tools**
     -
     -
     -
   * - :ref:`QuantAnalyzer <featureguide-quant-analyzer>`
     - Report per-layer sensitivity, ranges, and histograms
     - Yes
     - Yes
   * - :ref:`Layer output generation <featureguide-layer-output-generation>`
     - Dump per-layer outputs to compare with on-target results
     - Yes
     - Yes
   * - :ref:`Interactive visualization <featureguide-interactive-visualization>`
     - Plot weight and activation ranges interactively
     - Yes
     - Yes

.. toctree::
   :hidden:

   Quantization simulation and formats <quantization/index>
   Graph and weight transforms <transforms/index>
   Weight optimization <weight_optimization/index>
   Mixed precision <mixed_precision/index>
   Training-based <training/index>
   Analysis tools <analysis_tools/index>
