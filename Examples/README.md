![Qualcomm Innovation Center, Inc.](../Docs/images/logo-quic-on@h68.png)

# AIMET Examples
AIMET Examples provide reference code (in the form of *scripts* and *Jupyter Notebooks*) to learn how to load models, apply AIMET quantization features, fine tune and save your models. It is also a quick way to become familiar with AIMET usage and APIs. For more details on each of the features and APIs please reference the _[AIMET documentation](https://qualcomm.github.io/aimet-pages/releases/latest/index.html)_.

## Table of Contents
- [Installation](#installation-instructions)
- [Code Layout](#code-layout)
- [Overview](#overview)
- [Running Examples via Jupyter Notebook](#running-examples-via-jupyter-notebook)
- [Running Examples via Command Line](#running-examples-via-command-line)

## Installation Instructions
- The dataloader, evaluator, and trainer utilized in the examples is for the ImageNet dataset. To run the examples end-to-end, please download it from here: https://www.image-net.org/download.php
- Install AIMET and its dependencies using the instructions in [this section](../README.md#installation-instructions).
- Go to https://github.com/qualcomm/aimet/releases and identify the release tag (`<release_tag>`) of the AIMET package that you're working with.
- Clone the AIMET repo as follows to any location:
```bash
WORKSPACE="<absolute_path_to_workspace>"
mkdir $WORKSPACE && cd $WORKSPACE
git clone https://github.com/qualcomm/aimet.git --branch <release_tag>
```
- Update the environment variable as follows:
`export PYTHONPATH=$PYTHONPATH:${WORKSPACE}/aimet`

## Code Layout:
The code for AIMET Examples shares a common structure:
```
Examples/
  common/
  torch/
    utils/
    quantization/
  onnx/
    utils/
    quantization/
```

## Overview
This section describes how to apply the various quantization techniques.

### Post Training Quantization Examples
- _Cross Layer Equalization- [Torch](torch/quantization/cle.ipynb), [ONNX](../Docs/snippets/onnx/apply_cle.py)_:
  - Cross Layer Equalization performs BatchNorm Folding, Cross Layer Scaling, and High Bias Fold
  - Bias Correction corrects shift in layer outputs introduced due to quantization
- _Adaround (Adaptive Rounding) - [Torch](torch/quantization/adaround.py)_:
  - AdaRound is a weight-rounding mechanism for post-training quantization (PTQ) that adapts to the data and the task loss. AdaRound is computationally fast, needs only a small number of unlabeled examples (which may even be for a different dataset in the same domain), optimizes a local loss, does not require end-to-end finetuning, requires very little or no hyperparameter tuning for different networks and tasks, and can be applied to convolutional or fully connected layers without any modification. It complementary to most other post-training quantization techniques such as CLE, batch-normalization folding and high bias absorption.

### Quantization Examples
- _Quantization-aware Training - [Torch](torch/quantization/quantization_aware_training.py)_:
  -  Simulate on-target quantized inference. Use quantization simulation to train the model further to improve accuracy.

## Running Examples via Jupyter Notebook
- Install the Jupyter metapackage as follows (pre-pend with "sudo -H" if appropriate):
`python3 -m pip install jupyter`
- Start the notebook server as follows (please customize the command line options if appropriate):
`jupyter notebook --ip=* --no-browser &`
- The above command will generate and display a URL in the terminal. Copy and paste it into your browser.
- Navigate to one of the following paths under the Examples directory and launch your chosen Jupyter Notebook (`.ipynb` extension):
  - `Examples/torch/quantization/`
  - `Examples/onnx/quantization/`
- Follow the instructions therein to execute the code.

## Running Examples via Command Line
Here is how you would run an AIMET example:
```
python example_name.py --dataset_dir path/to/dataset/ --use_cuda
```
For example, to run the quantization-aware training example run the following:
```
python quantization_aware_training.py --dataset_dir path/to/dataset/ --use_cuda --epochs 15 --learning_rate 1e-2 --learning_rate_schedule [5, 10]
```
Setting the hyperparameters epochs, learning rate, and learning rate scheduler is optional. If the values are not given, the default values will be used.
