.. include:: ../abbreviation.txt

.. _guide-baseline:

#################################
Step 3: Find a baseline precision
#################################

Start by finding the lowest *uniform* precision, the same precision for every layer, that keeps acceptable
accuracy. Run the :ref:`calibrate and evaluate loop <techniques-ptq>` once for each of these precisions:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Precision
     - Weights
     - Activations
   * - W8A8
     - INT8
     - INT8
   * - W8A16
     - INT8
     - INT16
   * - W16A16
     - INT16
     - INT16
   * - FP16
     - FP16
     - FP16

Only the ``param_type`` and ``activation_type`` arguments change between runs:

.. code-block:: python

    import aimet_onnx
    from aimet_onnx import QuantizationSimModel

    precisions = {
        "w8a8": (aimet_onnx.int8, aimet_onnx.int8),
        "w8a16": (aimet_onnx.int8, aimet_onnx.int16),
        "w16a16": (aimet_onnx.int16, aimet_onnx.int16),
        "fp16": (aimet_onnx.float16, aimet_onnx.float16),
    }

    for name, (param_type, activation_type) in precisions.items():
        sim = QuantizationSimModel(model, param_type=param_type, activation_type=activation_type,
                                   providers=providers)
        sim.compute_encodings(calibration_data)
        print(name, evaluate(sim.session, eval_data_loader))

Read the results
================

- **Pick the lowest precision with acceptable accuracy.** If its latency on target is also acceptable, you are done:
  :ref:`export and deploy <opt-guide-on-target-inference>` the model.
- **W8A8 is poor but W8A16 is good:** the model is sensitive to **activation** quantization at INT8.
- **W8A16 is poor but W16A16 is good:** the model is sensitive to **weight** quantization at INT8.
  :ref:`Step 6 <guide-advanced-ptq>` targets this case.
- **Only FP16 is good:** some layers are highly sensitive to quantization, in their weights, their activations, or
  both. Mixed precision, in the next step, is the most direct fix.

If you found an acceptable precision but want a faster model, or none of the integer precisions is good enough,
continue to the next step.

.. note::

   Check the hardware and runtime you're targeting for the precisions it supports. See
   :ref:`Supported precisions <supported_on_target_precisions>`.

Next
====

:ref:`Step 4: Lite mixed precision <guide-lite-mp>`
