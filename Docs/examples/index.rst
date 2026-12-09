:icon: notebook

.. _examples-notebooks-index:

#################
Example Notebooks
#################

AIMET’s end-to-end examples are provided as **Jupyter Notebooks** designed to help you:

- Get familiar with the AIMET APIs
- Learn how to apply AIMET to pre-trained models from PyTorch and ONNX frameworks
- Understand and implement AIMET’s quantization techniques

Each notebook goes deeper on one technique. For the order in which to apply them, follow the
:ref:`non-GenAI guide <tutorials-quantization-workflow>`. For the details of each technique and API, see the
:ref:`Techniques <techniques-index>` and :ref:`API <apiref-index>` references.

Browse the notebooks
====================

The tables below provide links to viewable HTML versions of Jupyter Notebooks that showcase AIMET’s quantization features.

Following the tables, you’ll find step-by-step instructions on how to run these notebooks locally or in your preferred environment.

**Model quantization examples**

.. list-table::
   :widths: 50 20 20
   :header-rows: 1

   * - Features
     - ONNX
     - PyTorch
   * - Quantization simulation (QuantSim)
     - `Link <notebooks/onnx/quantization/quantsim.ipynb>`_
     - `Link <notebooks/torch/quantization/qat.ipynb>`_
   * - Quantization-aware training (QAT)
     - Not supported.
     - `Link <notebooks/torch/v2/qat.ipynb>`_
   * - Cross-layer equalization (CLE)
     - `Link <notebooks/onnx/quantization/cle.ipynb>`_
     - `Link <notebooks/torch/quantization/cle.ipynb>`_
   * - Adaptive rounding (AdaRound)
     - `Link <notebooks/onnx/quantization/adaround.ipynb>`_
     - `Link <notebooks/torch/quantization/adaround.ipynb>`_
   * - Automatic mixed precision (AMP)
     - `Link <notebooks/onnx/quantization/AMP.ipynb>`_
     - `Link <notebooks/torch/quantization/AMP.ipynb>`_
   * - BatchNorm re-estimation
     - Not implemented.
     - `Link <notebooks/torch/quantization/bn_reestimation.ipynb>`_
   * - Quant analyzer
     - `Link <notebooks/onnx/quantization/quant_analyzer.ipynb>`_
     - `Link <notebooks/torch/quantization/quant_analyzer.ipynb>`_

Running the notebooks
=====================

To run the notebooks, follow the instructions below.

1. Run the notebook server
--------------------------

1. Install the Jupyter metapackage using the following command.
   (Prepend the command with ``sudo -H`` if necessary to grant admin privilege.)

   .. code-block:: bash

      python3 -m pip install jupyter

2. Start the notebook server as follows:

   .. code-block:: bash

      jupyter notebook --ip=* --no-browser &

   The command generates and displays a URL in the terminal.

3. Copy and paste the URL into your browser.

4. Install AIMET and its dependencies using the instructions in :ref:`AIMET installation <install-index>`.


2. Download the example notebooks and related code
--------------------------------------------------

Set up your workspace using the following steps:

1. Set a workspace path:

   .. code-block:: bash

      WORKSPACE="<absolute_path_to_workspace>"

2. Create and move to the workspace:

   .. code-block:: bash

      mkdir $WORKSPACE && cd $WORKSPACE

3. Identify the release tag (``<release_tag>``) of the AIMET package that you're working with at: https://github.com/qualcomm/aimet/releases.

4. Clone the repository:

   .. code-block:: bash

      git clone https://github.com/qualcomm/aimet.git --branch <release_tag>

5. Update the path environment variable:

   .. code-block:: bash

      export PYTHONPATH=$PYTHONPATH:${WORKSPACE}/aimet

6. The dataloader, evaluator, and trainer used in the examples are for the ImageNet dataset.
   Download the ImageNet dataset from:
   https://www.image-net.org/download.php

3. Run the notebooks
--------------------

1. Navigate to one of the following paths in your local repository directory and launch your
   chosen jupyter notebook (`.ipynb` extension):

**Model quantization notebooks**

- Examples/onnx/quantization/
- Examples/torch/quantization/

2. Follow the instructions in the notebook to execute the code.

.. toctree::
  :hidden:

  notebooks/onnx/quantization/quantsim
  notebooks/onnx/quantization/cle
  notebooks/onnx/quantization/adaround
  notebooks/onnx/quantization/AMP
  notebooks/onnx/quantization/quant_analyzer
  notebooks/torch/quantization/qat
  notebooks/torch/v2/qat
  notebooks/torch/quantization/qat_range_learning
  notebooks/torch/quantization/cle
  notebooks/torch/quantization/adaround
  notebooks/torch/quantization/AMP
  notebooks/torch/quantization/bn_reestimation
  notebooks/torch/quantization/quant_analyzer
