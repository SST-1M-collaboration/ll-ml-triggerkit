"""Sphinx configuration of the ll-ml-triggerkit documentation.

Build:  pip install -r docs/requirements.txt numpy h5py scipy matplotlib astropy hdf5plugin && PYTHONPATH=src sphinx-build -b html docs docs/_build/html
(the API pages import triggerkit: without PYTHONPATH=src or the package installed, "No module named 'triggerkit'")
"""
project = "ll-ml-triggerkit"
author = "Tanguy Dietrich"
copyright = "2026, Tanguy Dietrich"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",                  # the formulas of real_noise.rst
    "numpydoc",
    "sphinx_togglebutton",
]

html_theme = "sphinx_rtd_theme"
templates_path = ["_templates"]         # autosummary/module.rst: a module page shows the full docstring of its classes and functions, not only their first line
exclude_patterns = ["_build", "refonte_82_bins.md"]    # the French working plan is not part of the site

# The API pages must build without a GPU stack: the heavy packages are replaced by mocks.
autodoc_mock_imports = ["tensorflow", "keras", "keras_hexagdly", "hgq", "hls4ml", "ctapipe", "dl1_data_handler",
                        "PyQt5", "pyqtgraph", "eventio", "protozfits", "sst1mpipe", "setproctitle", "sklearn", "numba"]
autodoc_member_order = "bysource"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {"python": ("https://docs.python.org/3", None), "numpy": ("https://numpy.org/doc/stable/", None)}
