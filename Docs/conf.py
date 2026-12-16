# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# -*- coding: utf-8 -*-
# pylint: skip-file
""" Configuration file for the Sphinx documentation builder """

# This file does only contain a selection of the most common options. For a
# full list see the documentation:
# http://www.sphinx-doc.org/en/master/config

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.append(os.path.abspath('../../TrainingExtensions/torch/src/python'))
sys.path.append(os.path.abspath('../../TrainingExtensions/onnx/src/python'))
# Local helpers (Pygments styles). conf.py runs with the docs source dir as cwd.
sys.path.insert(0, os.path.abspath('_ext'))

# -- Project information -----------------------------------------------------

project = 'AI Model Efficiency Toolkit'
copyright = 'Qualcomm Technologies, Inc. and/or its subsidiaries'
author = 'Qualcomm Technologies, Inc. and/or its subsidiaries'

# The short X.Y version
version = ''
# The full version, including alpha/beta/rc tags
release = ''
if "SW_VERSION" in os.environ:
    version = os.environ['SW_VERSION']
else:    
    sys.exit("Unable to set version. SW_VERSION is NOT defined.")

included_features = []

def _expand_api_disclosures(app, pagename, templatename, context, doctree):
    # API reference pages are consulted for exact call signatures, so default
    # their autodoc entries to expanded; everywhere else (tutorials,
    # techniques) stays collapsed per the theme's global default.
    if pagename == 'apiref/index' or pagename.startswith('apiref/'):
        context['theme_api_expanded'] = 'true'


def _add_landing_script(app, pagename, templatename, context, doctree):
    # Hero animation for the landing page (index.rst) only; other pages
    # shouldn't pay for loading it.
    if pagename == app.config.root_doc:
        app.add_js_file('aimet-landing.js', loading_method='defer')


# Top-level doc sections, keyed by docname prefix. Each page gets
# <body data-aimet-section="..."> so _static/aimet-lumina.css can color its eyebrow
# label and title rule by section. Pages outside these prefixes get no section color.
_AIMET_SECTIONS = {
    'get_started': 'overview',
    'guide': 'guide',
    'genai_guide': 'genai',
    'examples': 'examples',
    'techniques': 'techniques',
    'apiref': 'api',
    'specs': 'specs',
    'release_notes': 'release',
    'glossary': 'glossary',
    'external': 'external',
}


def _add_section_context(app, pagename, templatename, context, doctree):
    context['aimet_section'] = _AIMET_SECTIONS.get(pagename.split('/', 1)[0], '')


# Every build is published to aimet-pages as releases/<version>/, which search engines
# should not index. make_publish_layout.py copies it to releases/latest/ and strips exactly
# this tag there, so only latest gets indexed. Keep the two in sync.
_NOINDEX_META = '<meta name="robots" content="noindex,follow" />'


def _add_noindex_meta(app, pagename, templatename, context, doctree):
    # basic/layout.html renders `metatags` inside <head>; Lumina keeps that block.
    context['metatags'] = context.get('metatags', '') + '\n    ' + _NOINDEX_META


def _use_aimet_pygments(app):
    # Swap in the palette-matched code styles. Must run on builder-inited: the
    # builder creates its highlighters from the theme's pygments_style before that.
    from sphinx.highlighting import PygmentsBridge
    app.builder.highlighter = PygmentsBridge('html', 'aimet_pygments.AimetLightStyle')
    app.builder.dark_highlighter = PygmentsBridge('html', 'aimet_pygments.AimetDarkStyle')


def setup(app):
    app.add_config_value('included_features', included_features, 'env')
    app.connect('html-page-context', _expand_api_disclosures)
    app.connect('html-page-context', _add_landing_script)
    app.connect('html-page-context', _add_section_context)
    app.connect('html-page-context', _add_noindex_meta)
    app.connect('builder-inited', _use_aimet_pygments)


# -- General configuration ---------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
#
# needs_sphinx = '5.3.0'
needs_sphinx = '7.3.7'

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx_autodoc_typehints',
    'sphinx.ext.autosectionlabel',
    'sphinx.ext.ifconfig',
    'nbsphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.intersphinx',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'sphinx_design',
    'sphinx_copybutton',
    'sphinx_substitution_extensions',
    'recipe_results',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
# source_suffix = ['.rst', '.md']
source_suffix = '.rst'

# The master toctree document.
root_doc = 'index'

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
#
# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = 'en'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path .
exclude_patterns = ['legacy']

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'sphinx'

# prefix each section label with the name of the document it is in, followed by a colon
autosectionlabel_prefix_document = True

# autosummary generates pages for both the ``affine.quantize`` function and the
# ``affine.Quantize`` class; autosectionlabel lowercases labels, so their
# auto-generated section labels collide. Nothing references them.
suppress_warnings = [
    "autosectionlabel.apiref/torch/generated/aimet_torch.quantization.affine.quantize",
]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'lumina'
html_title = 'AI Model Efficiency Toolkit'
# Lumina's header shows shorttitle only when it differs from docstitle
# (html_title); otherwise it falls back to the full `project` name, which is
# long enough to collide with the header's search box.
html_short_title = 'AIMET'
html_favicon = '_static/ai-hub-workbench-icon.png'
# Each release is published to aimet-pages under releases/<version>/ and also served as
# releases/latest/. This base URL gives releases/latest/ self-referential canonical links
# and Lumina's auto-generated sitemap.xml; make_publish_layout.py removes both (and
# Lumina's robots.txt) from releases/<version>/, which stays noindex only.
html_baseurl = 'https://qualcomm.github.io/aimet-pages/releases/latest/'
# search.html is noindex (Sphinx), so listing it in the sitemap would only draw a
# "Submitted URL marked noindex" warning in Search Console.
sitemap_excludes = ['search.html']

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
#
html_theme_options = {
    "light_logo": "ai-hub-workbench-icon.png",
    "dark_logo": "ai-hub-workbench-icon.png",
    "accent_color": "#2A2AEA",  # Qualcomm AI Hub's primary brand color
    # Must be a list of dicts, not a colon-delimited string -- the latter
    # gets iterated character-by-character, generating one bogus icon link
    # per character and breaking the header layout.
    "social_links": [
        {"icon": "github", "url": "https://github.com/qualcomm/aimet"},
        {"icon": "slack", "url": "https://qualcomm-ai-hub.slack.com/archives/C08JKBE0UHY"},
        {"icon": "workbench", "url": "https://workbench.aihub.qualcomm.com/docs/hub/quantize_examples.html"},
    ],
}


# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ['aimet-lumina.css']

# NOTE: html_sidebars/_templates/sidebar/* (brand.html, doc_versions.html,
# navigation.html, etc.) were Furo-specific overrides (relying on Furo's
# furo_navigation_tree context variable and sidebar-tree/doc-versions
# markup) and have been removed as part of the theme switch -- Lumina
# supplies its own sidebar/version-switcher via the version_switcher_json/
# version_switcher_match theme options, which is a separate follow-up since
# it needs a JSON manifest of releases this build doesn't currently have.

# Parameters for use in templates

html_context = {
  'current_version' : version,
  'versions_page' : '<a href="https://qualcomm.github.io/aimet-pages/releases/latest/versions.html">Other versions</a>'
}

# -- Options for HTMLHelp output ---------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = 'AIMETdoc'

# Use this section to define substitution patterns that get exported to each rst page.
# This must be rst_prolog (not rst_epilog): sphinx_substitution_extensions resolves
# |version|-style substitutions inside code-block directives at directive-run time,
# which happens before an rst_epilog appended at the end of the document is parsed.
rst_prolog = """
.. |author| replace:: {author}
.. |project| replace:: {project}
.. |default-quantsim-config-file| replace:: aimet_common/quantsim_config/default_config.json
.. |version| replace:: {version}
""".format(project=project, author=author, version=version)

# Apply substitutions to every code-block by default, so pages don't need to opt
# in with :substitutions: on each block. Use :nosubstitutions: to opt a block out.
substitutions_default_enabled = True

# -- Options for LaTeX output ------------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #
    'papersize': 'letterpaper',

    # The font size ('10pt', '11pt' or '12pt').
    #
    'pointsize': '10pt',

    # Additional stuff for the LaTeX preamble.
    #
    # 'preamble': '',

    # Latex figure (float) alignment
    #
    # 'figure_align': 'htbp',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (root_doc, 'AIMET.tex', 'AI Model Efficiency Toolkit Documentation',
     author, 'manual')
]


# -- Options for manual page output ------------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [
    (root_doc, 'aimet', 'AI Model Efficiency Toolkit Documentation',
     author, 1)
]


# -- Options for Texinfo output ----------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (root_doc, 'AIMET', 'AI Model Efficiency Toolkit  Documentation',
     author, 'AIMET', 'One line description of project.',
     'Miscellaneous'),
]


# -- Extension configuration -------------------------------------------------
autoclass_content = 'both'

nbsphinx_allow_errors = True
nbsphinx_execute = 'never'

autosummary_generate = True

# contains a list of modules to be mocked up which are not available during docs build time
autodoc_mock_imports = []

# aimet_onnx
autodoc_mock_imports.extend(
    [
        "_aimet_common.libpymo",
        "_aimet_common.libquant_info",
        "aimet_onnx.common.libpymo",
        "aimet_onnx.common.libquant_info",
    ]
)

from pygments.lexers.diff import DiffLexer
from sphinx.highlighting import lexers
lexers['diff'] = DiffLexer()
