.. include:: ../abbreviation.txt

.. _techniques-ptq:

.. _guide-calibrate:

##############################
Step 2: Calibrate and evaluate
##############################

Every step in this guide uses the same core loop:

#. Create a :class:`QuantizationSimModel` at the precision you want to try. AIMET inserts quantizers on the weights
   and activations of the model.
#. **Calibrate** it: pass a few hundred representative samples through the model so that AIMET can compute the
   scale and offset (the *encodings*) of each quantizer.
#. **Evaluate** it with your existing evaluation pipeline. The simulated model behaves like the quantized model
   will on device.
#. **Export** it as an ONNX model plus an encodings file, once the accuracy is acceptable.

This page walks through the loop once on MobileNetV2 at W8A16. The later steps change the precision or apply a
technique between steps 1 and 3; the rest of the loop stays the same.

.. raw:: html
   :file: ../images/guide/calibrate_workflow.svg

Prerequisites
-------------

1. Download ImageNet dataset

.. code-block:: bash

    wget -P ./imagenet_dataset https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz
    wget -P ./imagenet_dataset https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar

If you already have imagenet dataset locally that you would like to use, simply replace dataset path from `imagenet_dataset` later.

2. Load PyTorch model and dataset

.. note::

    The examples below use a pre-trained MobileNetV2 model. You can also load your model instead.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # PyTorch imports
           :end-before: # End of PyTorch imports

        To perform quantization simulation with :mod:`aimet_torch`, your model definition must conform to
        the guidelines at :ref:`PyTorch model guidelines <torch-model-guidelines>`.
        For example, :func:`torch.nn.functional` defined in the forward pass should be changed to the equivalent
        :class:`torch.nn.Module`.

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Load the model
           :end-before:  # End of load the model

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Dataloaders
           :end-before:  # End of dataloaders

    .. tab-item:: ONNX
        :sync: onnx

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # imports start
            :end-before: # imports end

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Load the model
            :end-before:  # End of loading the model

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Set up dataloader
            :end-before:  # End of setting up dataloader

        Optionally simplify the exported onnx graph before quantization. This is not strictly required but
        may improve accuracy and runtime performance.

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Prepare model with onnx-simplifier
            :end-before:  # End of prepare model


Step 1: Creating a QuantSim model
---------------------------------

Use AIMET to create a :class:`QuantizationSimModel`. AIMET inserts
fake quantization operations in the model graph and configures them.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Create Quantization Simulation Model
           :end-before:  # End of QuantizationSimModel

    .. tab-item:: ONNX
        :sync: onnx

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Create QuantSim object
            :end-before:  # End of creating QuantSim object


Step 2: Creating a calibration callback
---------------------------------------

Before you can use the :class:`QuantizationSimModel` for inference or training, you must compute
scale and offset quantization parameters for each 'quantizer' node.

Create a routine to pass small, representative data samples through the model. A quick way to do this
is to use the existing train or validation data loader to extract samples and pass them
to the model.

500 to 1000 representative data samples are sufficient to compute the quantization parameters.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Calibration callback
           :end-before:  # End of calibration callback

    .. tab-item:: ONNX
        :sync: onnx

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Calibration callback
            :end-before:  # End of calibration callback

Step 3: Computing encodings
---------------------------

Next, call :func:`QuantizationSimModel.compute_encodings` to use the callback to pass representative
data through the quantized model. The quantizers in the quantized model use the observed inputs
to initialize their quantization encodings. "Encodings" refers to the scale and offset quantization parameters.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Compute the Quantization Encodings
           :end-before:  # End of compute_encodings

    .. tab-item:: ONNX
        :sync: onnx

        In onnx, calibration can be done through a callback function or by passing calibration
        data directly as an iterable of model inputs (:class:`Iterable[Dict[str, np.ndarray]]`)

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Compute quantization encodings
            :end-before:  # End of computing quantization encodings

Step 4: Evaluation
------------------

Next, evaluate the :class:`QuantizationSimModel` to measure the model’s accuracy after quantization.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
           :language: python
           :start-after: # Evaluation
           :end-before:  # End of evaluation

    .. tab-item:: ONNX
        :sync: onnx

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Evaluate quantized accuracy
            :end-before:  # End of quantized accuracy

        .. rst-class:: script-output

            .. code-block:: none

                Quantized accuracy (W8A16): 0.7173

Step 5: Exporting the model
---------------------------

If the off-target accuracy of the quantized model is within acceptable limits (Step 4), we can proceed with deployment and export the model to ONNX format.
During export, all intermediate quantization operations are removed, and the quantization parameters—scale and offset—are serialized into a JSON file.

.. tab-set::
    :sync-group: platform

    .. tab-item:: PyTorch
        :sync: torch

        .. literalinclude:: ../snippets/torch/apply_quantsim.py
            :language: python
            :start-after: # Export
            :end-before: # End of export

    .. tab-item:: ONNX
        :sync: onnx

        .. literalinclude:: ../snippets/onnx/apply_quantsim.py
            :language: python
            :start-after: # Export the model
            :end-before: # End of exporting the model

For every argument of the calls on this page, see the API reference for
:ref:`aimet_onnx.QuantizationSimModel <apiref-onnx-quantsim>` or
:ref:`aimet_torch.QuantizationSimModel <apiref-torch-quantsim>`. For how quantization simulation works, the
available quantization schemes, and granularity options, see :ref:`Quantization simulation <quantsim-index>`.

Next
====

:ref:`Step 3: Find a baseline precision <guide-baseline>`
