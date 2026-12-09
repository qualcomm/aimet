:template: landing.html
:description: AIMET quantizes trained ONNX and PyTorch models to reduce compute load and memory footprint on edge devices, with minimal accuracy loss.

.. include:: abbreviation.txt

.. title:: AIMET Documentation

.. role:: aimet-accent

.. _top-index:

###########################################################
Quantize trained models. :aimet-accent:`Keep the accuracy.`
###########################################################

.. toctree::
   :hidden:
   :includehidden:
   :maxdepth: 2
   :caption: Learn

   Get started <get_started/index>
   Guide: Non-GenAI models <guide/index>
   Guide: GenAI models <genai_guide/index>
   Examples <examples/index>

.. toctree::
   :hidden:
   :includehidden:
   :maxdepth: 2
   :caption: Reference

   Techniques <techniques/index>
   API reference <apiref/index>
   Specifications <specs/index>
   Release notes <release_notes>
   Glossary <glossary>
   External resources <external/index>

.. The landing page layout (two-column hero, card grid) is styled in
   _static/aimet-lumina.css under "Landing page"; the hero animation is
   _static/aimet-landing.js.

.. container:: aimet-hero

   .. container:: aimet-hero-text

      .. rst-class:: aimet-eyebrow

      AI Model Efficiency Toolkit · v\ |version|

      .. rst-class:: aimet-lead

      AIMET reduces compute load and memory footprint so deep learning models run faster on
      edge devices like phones and laptops. Post-training and fine-tuning techniques keep
      accuracy loss to a minimum.

      .. container:: aimet-ctas

         :doc:`Quick start <get_started/quick_start>`
         :doc:`What is AIMET? <get_started/index>`

      .. container:: aimet-frameworks

         Works with ``ONNX`` ``PyTorch``

   .. raw:: html

      <figure class="aimet-quant-viz" aria-label="Animation: 160 MobileNetV2 weights snapping from floating point onto a 16-level int4 quantization grid">
        <div class="aimet-viz-top">
          <span>layer <b>features.15.conv.0.0</b> · ch 301</span>
          <span class="aimet-viz-state" data-aimet-viz="state">fp32</span>
        </div>
        <canvas></canvas>
        <div class="aimet-viz-bottom">
          <span>bitwidth <b data-aimet-viz="bw">32</b></span>
          <span>levels <b data-aimet-viz="levels">&mdash;</b></span>
          <span>scale <b data-aimet-viz="scale">&mdash;</b></span>
          <span>offset <b data-aimet-viz="offset">&mdash;</b></span>
        </div>
      </figure>

.. container:: aimet-docs-head

   .. rubric:: Documentation

   Supports models from the ONNX and PyTorch frameworks.

.. grid:: 1 2 3 3
   :class-container: aimet-cards

   .. grid-item-card:: What is AIMET?
      :link: get_started/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Start

      What AIMET does, how it works, and which package to use.

   .. grid-item-card:: Quick start
      :link: get_started/quick_start
      :link-type: doc

      .. rst-class:: aimet-tag

      Start

      Install AIMET and simulate your first quantized model.

   .. grid-item-card:: Quantization essentials
      :link: get_started/essentials
      :link-type: doc

      .. rst-class:: aimet-tag

      Start

      The handful of concepts every guide assumes.

   .. grid-item-card:: Guide: Non-GenAI models
      :link: guide/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Learn

      Step-by-step: quantize vision, audio, and other non-generative models.

   .. grid-item-card:: Guide: GenAI models
      :link: genai_guide/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Learn

      Step-by-step: quantize LLMs and VLMs to INT4 weights with ``aimet-onnx``.

   .. grid-item-card:: Example notebooks
      :link: examples/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Learn

      End-to-end examples, downloadable as Jupyter notebooks.

   .. grid-item-card:: Techniques
      :link: techniques/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Reference

      How each quantization technique works, when to use it, and how to configure it.

   .. grid-item-card:: API reference
      :link: apiref/index
      :link-type: doc

      .. rst-class:: aimet-tag

      Reference

      Every public ``aimet_onnx`` and ``aimet_torch`` API.

   .. grid-item-card:: Release notes
      :link: release_notes
      :link-type: doc

      .. rst-class:: aimet-tag

      Reference

      New features and fixes in this release.
