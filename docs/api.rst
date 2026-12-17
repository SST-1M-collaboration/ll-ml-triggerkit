API reference
=============

The pages below are made from the docstrings of the code. The heavy packages (TensorFlow, Keras, ctapipe, ...) are not imported to build them, so a class that
derives from a Keras layer shows its own text only. :class:`~triggerkit.TriggerChain.TriggerChain` and
:class:`~triggerkit.Statistics.StatPlotter.StatPlotter` are the two large classes: the chain itself, and the numbers and the report of its statistics files.

The chain
---------

.. autosummary::
   :toctree: generated
   :recursive:

   triggerkit.TriggerChain

Data and training
-----------------

.. autosummary::
   :toctree: generated
   :recursive:

   triggerkit.data
   triggerkit.alignment
   triggerkit.cascade
   triggerkit.augment
   triggerkit.models
   triggerkit.training

Statistics
----------

.. autosummary::
   :toctree: generated
   :recursive:

   triggerkit.Statistics.stats_file
   triggerkit.Statistics.H5StatsWriter
   triggerkit.Statistics.metrics
   triggerkit.Statistics.folds
   triggerkit.Statistics.StatPlotter
   triggerkit.Statistics.chains
   triggerkit.Statistics.report
   triggerkit.Statistics.figures
   triggerkit.Statistics.html_report

Camera, files and real data
---------------------------

.. autosummary::
   :toctree: generated
   :recursive:

   triggerkit.camera
   triggerkit.synthetic
   triggerkit.tools
   triggerkit.realdata
   triggerkit.viewer.core
