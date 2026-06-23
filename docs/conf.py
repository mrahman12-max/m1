"""Sphinx configuration for the Gabriel documentation site.

Build with:  pip install -e ".[docs]" && sphinx-build -b html docs docs/_build/html
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "Gabriel"
author = "Gabriel contributors"
release = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

myst_enable_extensions = ["dollarmath", "amsmath"]
autodoc_typehints = "description"
autodoc_mock_imports = ["torch", "gtsam", "pypose", "theseus", "kornia", "airsim"]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
master_doc = "index"

html_theme = "furo"
html_title = "Gabriel"
