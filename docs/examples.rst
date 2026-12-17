Example scripts
===============

The folder ``examples/`` holds one script per use. Each one starts with a docstring that says what it does, what it needs and how to run it; the settings are constants
at the top of the file, to be edited there. File arguments are glob patterns: **quote them** (``"gammas/*.hdf5"``), the script expands them itself.

The scripts read HDF5 files made by ``triggerkit-convert`` (:doc:`conversion`). They are examples to copy and edit, not commands of the package: they are not installed with it.

Building and showing a chain
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Script
     - What it shows
   * - ``tdscan_chain.py``
     - The deployed TDSCAN chain defined once: ``build_chain(gamma_files, nsb_files=None, *, num_samples=None, datacube_samples=None, ...)`` returns
       ``(chain, tdscan_layer, threshold_layer)``; every keyword defaults to the deployed value (edges 16 ... 128, power-of-2 ring weights, ``tau=1037/128``)
       and can be changed for an experiment. ``show_tdscan_chain.py`` and ``stats_tdscan.py`` use the same values (copied, not imported).
       Run alone, it builds the chain and prints it: ``python examples/tdscan_chain.py GAMMA_GLOB [NSB_GLOB]``.
   * - ``show_tdscan_chain.py``
     - The figure of that chain stage by stage on one gamma event (``TriggerChain.show_trigger_chain``). It opens a window: it needs a display.
   * - ``cascade_patch7_patch7.py``
     - A cascade of two identical patch7 triggers, the second one on 32 of the samples of the files: with a window at a fixed place it drops events, aligned on the trigger time of the
       first it keeps them all. The smallest example of the windows of :mod:`triggerkit.cascade` and of the alignment (:doc:`dataset`).

Training
--------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Script
     - What it shows
   * - ``train_tdscan.py``
     - The TDSCAN (6 to 15 weights) trained with the pairwise AUC loss: several filters in parallel as random restarts, the best one kept, the threshold calibrated again.
       ``python examples/train_tdscan.py GAMMA_GLOB NSB_GLOB [SELECT_GAMMA_GLOB]``.
   * - ``train_cascade_tdscan.py``
     - A second TDSCAN behind the deployed one, trained only on the events the first fires on (``TriggerDataset(gated_by=...)``), then the cascade calibrated and compared
       with the first stage alone.
   * - ``train_hexcnn.py``
     - A hexagonal CNN declared as a list of layers (:class:`~triggerkit.models.sequential.SequentialBody`), same recipe as the TDSCAN. Needs the ``hexcnn`` extra.
   * - ``train_hexcnn_boards.py``
     - The same CNN run board by board (B1X, B2X, B3X) with shared weights: ``ScatterToBoards``, ``UnfoldBoards``, ``BoardMax`` and ``TriggerDataset(split="board")``.
       Without the n_pe weighting nor the particles (see ``train_hexcnn_boards_npe.py``). Needs the ``hexcnn`` extra.
   * - ``train_hexcnn_mask.py``
     - A per-board hexagonal CNN with two heads, the trigger and a mask of the pixels that carry signal, trained with two binary cross-entropies. It has command-line
       options (``--help``). Needs the ``hexcnn`` extra. For files of 50 samples (the earlier production): it stops with an error on the 82-sample files.
   * - ``train_hexcnn_boards_npe.py``
     - **Uses** ``RealNoise`` **(not validated yet, do not use for now).** The per-board CNN with everything of ``train_realnoise.py``: the n_pe window counted per board on the patches it owns, protons negative, muons positive, real noise, ``ExactMetrics``
       and ``ParticleRates``. The split of the camera is explained, with figures, in :doc:`boards`; it has a few command-line options (``--help``) and saves ``best.keras``, ``last.keras`` and ``history.csv``. The same network quantized with HGQ2, to put on the FPGA, is written step by step in :doc:`boards` (quantizers, layers, size in the loss). Needs the ``hexcnn`` extra (``qat`` for the quantized one).
   * - ``train_boards_triggerless.py``
     - The shortest one (about 120 lines, no command-line option: the settings are constants at the top): the quantized (HGQ2) per-board CNN, 3 boards, ring-shared weights, a target of 3 M EBOPs, trained on the simulated showers and the triggerless NSB of ``dataset_hdf5_v1`` with the window 12..27, the protons negative, the muons and the gammas positive, the gammas of more than 60 p.e. weighing the most. About 20 minutes on a GPU. Needs the ``qat`` extra.
   * - ``export_hls_boards.py``
     - From the quantized model to hls4ml / Vitis HLS: the core of one board, rewritten bit for bit, checked at every step, and the resource estimate
       (:doc:`boards` explains each step with the code). The functions of the script are those steps. Needs the ``qat`` extra.
   * - ``train_realnoise.py``
     - **Uses** ``RealNoise`` **(not validated yet, do not use for now).** Showers merged on the fly with real noise (:doc:`real_noise`), the protons as negatives, the muons as positives, a range of n_pe, the noise files split between
       training and validation, ``ExactMetrics`` and ``ParticleRates``. The recipe is explained in :doc:`training`. Its model is deliberately small and needs no extra.
   * - ``train_timecoinc.py``, ``timecoinc_layers.py``, ``load_and_use_timecoinc.py``
     - An experimental architecture written OUTSIDE the package, as a user would: its own Keras layers in ``timecoinc_layers.py``, the training, and how to load the saved
       model again (import the module that registers the layers, then ``triggerkit.models.register_custom_objects()``). Needs the ``hexcnn`` extra.

Statistics and reports
----------------------

The statistics are explained in :doc:`statistics` and, step by step, in :doc:`statistics_examples`; the reports in :doc:`report`.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Script
     - What it shows
   * - ``stats_patch7.py``
     - The statistics of patch7 over several folds and NSB conditions, in one file. No argument: edit the blocks at the top (the files of each condition, the folds, the
       settings) and run it.
   * - ``stats_tdscan.py``
     - The same for the deployed TDSCAN; one more block for the chain. No argument either.
   * - ``stats_hexcnn.py``
     - The statistics of a model saved by ``train_hexcnn.py``:
       ``python examples/stats_hexcnn.py MODEL.keras --condition medium "GAMMA_GLOB" "NSB_GLOB" [--output FOLDER] [--quick]``. Its command line is in ``stats_common.py``.
   * - ``stats_hexcnn_mask.py``
     - The statistics of a model saved by ``train_hexcnn_mask.py``: the event score is the max of the three board logits.
   * - ``stats_report.py``
     - The report (``report.html``, interactive, and the figures) from the statistics files of several chains: ``python examples/stats_report.py STAT_FOLDER [STAT_FOLDER ...]``.
       It reads the statistics files only, no simulation and no TensorFlow model.
   * - ``stats_cv_report.py``
     - How the AUC and the NSB rate move from fold to fold in the statistics files (a model that learned an orientation, pixels or a pulse time shows there).

``--quick``, where a script has it, reads a few events per fold: it only checks that the script runs.
