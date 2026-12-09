.. _techniques-weight-optimization-index:

###################
Weight optimization
###################

Weight optimization techniques use unlabeled calibration data to find better quantized weights or weight encodings
than plain calibration does. None of them needs a training pipeline.

- :ref:`AdaRound <ptq-adaround>`: learns whether to round each weight up or down.
- :ref:`Sequential MSE <ptq-seq-mse>`: searches weight encodings that minimize each layer's output error.
- :ref:`AdaScale <ptq-adascale>`: learns weight quantizer scales with blockwise knowledge distillation. Used for LLMs.
- :ref:`OmniQuant <ptq-omniquant>`: learns weight quantizer parameters with blockwise knowledge distillation. Used for
  LLMs.

.. toctree::
   :hidden:

   AdaRound <adaround>
   Sequential MSE <seq_mse>
   AdaScale <adascale>
   OmniQuant <omniquant>
