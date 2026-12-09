.. include:: ../abbreviation.txt

.. _guide-lite-mp:

############################
Step 4: Lite mixed precision
############################

Across a broad range of models, only a small subset of layers is sensitive to quantization. Keeping just those
layers at higher precision often gives you most of the speed of the lower precision with most of the accuracy of the
higher one.

.. raw:: html
   :file: ../images/guide/lite_mp_workflow.svg

Lite mixed precision (Lite-MP) works in two parts:

#. A **per-layer sensitivity analysis** measures how much quantizing each layer alone hurts the model output.
#. :func:`~aimet_onnx.lite_mp.flip_layers_to_higher_precision` raises a configurable percentage of the most
   sensitive layers to a higher precision, such as INT16 or FP16.

For example, if step 3 showed poor accuracy at W8A8 but good accuracy at W8A16, keep most layers at W8A8 and raise
only the most sensitive ones. Similarly, you can start from a W8A16 base and raise a few layers to FP16.

Apply Lite-MP
=============

Start from a calibrated W8A8 ``sim``, as in :ref:`step 2 <techniques-ptq>`. Then analyze sensitivity:

.. literalinclude:: ../snippets/onnx/apply_litemp.py
    :language: python
    :start-after: # Perform sensitivity analysis
    :end-before: # End of sensitivity analysis

Raise the most sensitive layers to a higher precision:

.. literalinclude:: ../snippets/onnx/apply_litemp.py
    :language: python
    :start-after: # Apply precision adjustment
    :end-before: # End of precision adjustment

Changing precision invalidates the existing encodings, so recalibrate and evaluate again:

.. literalinclude:: ../snippets/onnx/apply_litemp.py
    :language: python
    :start-after: # Recompute quantization encodings
    :end-before: # End of recompute quantization encodings

Tune the percentage
===================

Increase ``percentage`` and re-evaluate until the model meets your accuracy target. A lower percentage gives better
latency, so stop at the smallest percentage that works. Then export the model and measure latency on target. If the
latency meets your requirements, you are done.

To understand *why* layers are sensitive, :ref:`QuantAnalyzer <featureguide-quant-analyzer>` produces a
more detailed per-layer report: sensitivity to weight vs activation quantization, encoding ranges, and histograms.

For the full procedure and options, see :ref:`Lite mixed precision <featureguide-litemp>` in the Techniques
reference.

Next
====

To search for a better profile, continue to :ref:`Step 5: Automatic mixed precision <guide-amp>`.
