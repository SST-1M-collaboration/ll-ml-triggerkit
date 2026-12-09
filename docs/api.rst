API reference
=============

The pages below are made from the docstrings of the code. The heavy packages (TensorFlow, Keras, ctapipe, ...) are not imported to build them, so a class that
derives from a Keras layer shows its own text only. :class:`~triggerkit.TriggerChain.TriggerChain` and
:class:`~triggerkit.Statistics.StatPlotter.StatPlotter` are the two large classes: the chain itself, and the plots and reports.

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
