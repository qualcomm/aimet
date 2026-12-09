.. _techniques-transforms-index:

###########################
Graph and weight transforms
###########################

Transforms change the model, without changing what it computes in floating point, so that it is easier to quantize.

- :ref:`Batch norm folding <ptq-bnf>`: folds batch norm layers into adjacent convolution or linear layers.
- :ref:`Cross-layer equalization <ptq-cle>`: rescales consecutive layers so per-channel weight ranges are similar.
- :ref:`Batch norm re-estimation <ptq-bn-estimate>`: re-estimates batch norm statistics after QAT.
- :ref:`SpinQuant <ptq-spinquant>`: inserts rotations in LLMs to remove activation outliers.

.. toctree::
   :hidden:

   Batch norm folding <bnf>
   Cross-layer equalization <cle>
   Batch norm re-estimation <bn>
   SpinQuant <spinquant>
