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
``AdaScale (b=<num_batches>, i=<num_iterations>)``. The Config column links the GenAI Lab YAML config for each
quantized row.

.. tab-set::
    :sync-group: platform

    .. tab-item:: aimet-onnx
        :sync: onnx

        .. raw:: html

            <table class="perf-table">
              <colgroup>
                <col style="width:18%"><col style="width:8%"><col style="width:10%"><col style="width:36%">
                <col style="width:5%"><col style="width:5%"><col style="width:7%"><col style="width:5%"><col style="width:6%">
              </colgroup>
              <thead>
                <tr>
                  <th>Model</th><th>Weights</th><th>Acts</th><th>Recipe</th>
                  <th>PPL</th><th>MMLU</th><th>Time (min)</th><th>CUDA (GB)</th><th>Config</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct">LLaMA 3.2 1B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.14</td><td>46.06</td><td>—</td><td>7</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r1)<br>AdaScale (b=128, i=2048)</td>
                  <td>13.68</td><td>41.82</td><td>113</td><td>22</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-1b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>13.84</td><td>43.53</td><td>21</td><td>29</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-1b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct">LLaMA 3.2 3B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>10.13</td><td>60.74</td><td>—</td><td>14</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r1)<br>AdaScale (b=128, i=1024)</td>
                  <td>11.14</td><td>57.28</td><td>290</td><td>40</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-3b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>10.55</td><td>59.29</td><td>73</td><td>47</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-3b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct">Qwen 2.5 0.5B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>13.14</td><td>46.30</td><td>—</td><td>4</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT16</td><td>SpinQuant (r1)<br>AdaScale (b=128, i=2048)</td>
                  <td>13.82</td><td>42.65</td><td>77</td><td>15</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-0.5b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT16</td><td>SeqMSE</td>
                  <td>15.30</td><td>43.26</td><td>12</td><td>18</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-0.5b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct">Qwen 2.5 1.5B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.41</td><td>54.65</td><td>—</td><td>8</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT16</td><td>SpinQuant (r1)<br>AdaScale (b=128, i=1024)</td>
                  <td>13.35</td><td>50.27</td><td>134</td><td>23</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-1.5b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT16</td><td>SeqMSE</td>
                  <td>14.33</td><td>49.97</td><td>38</td><td>30</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-1.5b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-0.6B">Qwen 3 0.6B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>19.15</td><td>47.11</td><td>—</td><td>8</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r2 + r3)<br>AdaScale (b=128, i=2048)</td>
                  <td>20.67</td><td>43.41</td><td>65</td><td>18</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-0.6b/pcq_spinquant_r2_r3_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-1.7B">Qwen 3 1.7B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>15.63</td><td>59.96</td><td>—</td><td>18</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>AdaScale (b=128, i=2048)</td>
                  <td>16.59</td><td>56.65</td><td>105</td><td>25</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-1.7b/pcq_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-4B">Qwen 3 4B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.41</td><td>70.06</td><td>—</td><td>17</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r1)<br>AdaScale (b=128, i=512)</td>
                  <td>13.79</td><td>65.07</td><td>274</td><td>48</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-4b/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>12.77</td><td>65.36</td><td>95</td><td>54</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-4b/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-8B">Qwen 3 8B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>8.99</td><td>74.96</td><td>—</td><td>34</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>AdaScale (b=128, i=2048)</td>
                  <td>9.49</td><td>69.89</td><td>403</td><td>74</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-8b/pcq_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct">Qwen 3 VL 8B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>7.78</td><td>76.3</td><td>—</td><td>37</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>AdaScale (b=128, i=2048)</td>
                  <td>8.37</td><td>72.63</td><td>366</td><td>75</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-vl-8b-instruct/pcq_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen 3.5 4B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>8.88</td><td>72.03</td><td>—</td><td>22</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>AdaScale (b=128, i=2048)</td>
                  <td>10.09</td><td>72.67</td><td>221</td><td>52</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3.5-4b/pcq_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/microsoft/Phi-3.5-mini-instruct">Phi 3.5 mini Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>5.77</td><td>68.89</td><td>—</td><td>17</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r1)<br>AdaScale (b=32, i=256)</td>
                  <td>6.50</td><td>62.51</td><td>112</td><td>49</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/phi-3.5-mini-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>6.41</td><td>63.90</td><td>93</td><td>64</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/phi-3.5-mini-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/google/gemma-3-4b-it">Gemma 3 4B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>13.41</td><td>58.41</td><td>—</td><td>20</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r2)<br>SeqMSE</td>
                  <td>19.61</td><td>52.79</td><td>105</td><td>68</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/gemma-3-4b-it/lpbq_spinquant_r2_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/google/gemma-3-1b-it">Gemma 3 1B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>23.11</td><td>39.92</td><td>—</td><td>8</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r2)<br>SeqMSE</td>
                  <td>26.70</td><td>37.28</td><td>29</td><td>27</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/gemma-3-1b-it/lpbq_spinquant_r2_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/google/gemma-3-270m-it">Gemma 3 270M Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>54.88</td><td>26.31</td><td>—</td><td>4</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant (r2)<br>AdaScale (b=128, i=2048)</td>
                  <td>64.79</td><td>26.83</td><td>26</td><td>81</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/gemma-3-270m-it/pcq_spinquant_r2_adascale.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="2"><a href="https://huggingface.co/google/gemma-4-E4B-it">Gemma 4 E4B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>—</td><td>58.93</td><td>—</td><td>34</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>—</td><td>53.53</td><td>23</td><td>64</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/gemma-4-e4b-it/pcq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
            </table>

    .. tab-item:: aimet-torch
        :sync: torch

        Models are quantized with ``aimet-torch`` and evaluated on ``aimet-onnx``. Due to PyTorch limitations, some
        functional operations (``torch.nn.functional``) cannot have quantizers inserted, which makes a
        mixed-precision profile such as an INT8 KV cache hard to apply directly. Evaluating on ``aimet-onnx`` gives a
        static graph with quantizers on all activations and a more accurate simulation.

        .. raw:: html

            <table class="perf-table">
              <colgroup>
                <col style="width:18%"><col style="width:8%"><col style="width:10%"><col style="width:36%">
                <col style="width:5%"><col style="width:5%"><col style="width:7%"><col style="width:5%"><col style="width:6%">
              </colgroup>
              <thead>
                <tr>
                  <th>Model</th><th>Weights</th><th>Acts</th><th>Recipe</th>
                  <th>PPL</th><th>MMLU</th><th>Time (min)</th><th>CUDA (GB)</th><th>Config</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct">LLaMA 3.2 1B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.14</td><td>46.06</td><td>&lt;1</td><td>6</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant<br>AdaScale (b=128, i=2048)</td>
                  <td>13.67</td><td>42.25</td><td>151</td><td>21</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-1b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>14.07</td><td>43.09</td><td>45</td><td>29</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-1b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct">LLaMA 3.2 3B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>10.13</td><td>60.74</td><td>&lt;1</td><td>14</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant<br>AdaScale (b=128, i=1024)</td>
                  <td>11.01</td><td>58.09</td><td>395</td><td>41</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-3b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>10.69</td><td>59.08</td><td>162</td><td>51</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/llama-3.2-3b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct">Qwen 2.5 0.5B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>13.14</td><td>46.30</td><td>&lt;1</td><td>4</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT16</td><td>SpinQuant<br>AdaScale (b=128, i=2048)</td>
                  <td>13.89</td><td>44.19</td><td>200</td><td>13</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-0.5b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT16</td><td>SeqMSE</td>
                  <td>15.32</td><td>42.33</td><td>23</td><td>14</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-0.5b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct">Qwen 2.5 1.5B Instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.41</td><td>54.65</td><td>&lt;1</td><td>8</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT16</td><td>SpinQuant<br>AdaScale (b=128, i=1024)</td>
                  <td>13.57</td><td>49.81</td><td>183</td><td>23</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-1.5b-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT16</td><td>SeqMSE</td>
                  <td>14.86</td><td>49.25</td><td>68</td><td>26</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen2.5-1.5b-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/Qwen/Qwen3-4B">Qwen 3 4B</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>12.41</td><td>70.06</td><td>&lt;1</td><td>17</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant<br>AdaScale (b=128, i=512)</td>
                  <td>13.85</td><td>65.07</td><td>402</td><td>48</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-4b/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>13.10</td><td>65.66</td><td>162</td><td>39</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/qwen3-4b/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
              <tbody>
                <tr>
                  <td rowspan="3"><a href="https://huggingface.co/microsoft/Phi-3.5-mini-instruct">Phi 3.5 mini instruct</a></td>
                  <td>FP32</td><td>FP32</td><td>—</td><td>5.77</td><td>68.89</td><td>&lt;1</td><td>16</td><td>—</td>
                </tr>
                <tr>
                  <td>INT4 PCQ</td><td>INT16<br>KV=INT8</td><td>SpinQuant<br>AdaScale (b=32, i=256)</td>
                  <td>6.58</td><td>62.62</td><td>257</td><td>48</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/phi-3.5-mini-instruct/pcq_spinquant_r1_adascale.yaml">YAML</a></td>
                </tr>
                <tr>
                  <td>INT4 LPBQ</td><td>INT16<br>KV=INT8</td><td>SeqMSE</td>
                  <td>6.45</td><td>64.63</td><td>124</td><td>38</td><td><a href="https://github.com/qualcomm/aimet/blob/develop/GenAILab/configs/recipes/phi-3.5-mini-instruct/lpbq_seqmse.yaml">YAML</a></td>
                </tr>
              </tbody>
            </table>

System requirements
===================

- Operating system: Linux
- Hardware: CUDA-enabled GPU with at least 40 GB of memory. The CUDA (GB) column shows the peak for each recipe.

.. _quantization-genai-recipe-reproduce:

Reproduce the results
=====================

Clone the AIMET repository and set up GenAI Lab by following its
`README <https://github.com/qualcomm/aimet/tree/develop/GenAILab>`_, then run the config linked in the results
table from the repository root. To reproduce an FP32 baseline, take any config for that model and remove its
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
