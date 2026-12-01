Training board by board
=======================

The trigger of the SST-1M does not decide on the whole camera at once: it runs on **three FPGA boards**, B1X, B2X and B3X, and the event fires when ANY board fires. A model that is
to be put on the boards has to learn the same way: one decision per board, on what that board sees. This page explains how the camera is split, how the three boards are given to one
network, how a shower is counted on each board (the n_pe weighting, protons and muons included), and which script does what.

The figures are made by ``docs/make_board_figures.py`` from the camera tables and one converted gamma file. Every hexagon is one patch, or one cell of a grid, filled with its own value.

The split of the camera
-----------------------

.. figure:: img/boards_camera.png
   :width: 100%

   Left: the 432 patches of the camera, coloured by the board that OWNS them (144 each). Right: what each board receives: its 144 own patches (full colour) and 48 patches of
   the neighbouring boards (hatched), the "overlap" it needs to compute the neighbourhoods of its own patches at the border.

* A board decides on its **own** patches. The overlap patches are inputs only: they are never the centre of a neighbourhood and never counted as the board's light.
* The membership comes from ``CTA_SST1M_board_pixels_<board>.csv`` (:func:`triggerkit.camera.sst1m.board_patches`, :func:`triggerkit.camera.sst1m.board_own_mask`).

One grid for the three boards
-----------------------------

.. figure:: img/boards_grid.png
   :width: 100%

   The three boards on the same 19 x 14 hexagonal grid. The cells they occupy are the same, so ONE network with shared weights can read all three.

The three boards are congruent (the camera has a 120 degree symmetry) but a rotation by 120 degrees is not a move along the rows and columns of a grid, so a plain crop would give each
board another shape. :class:`~triggerkit.models.boards.CameraBoardSplitter` places each board on the grid through a symmetry of the hexagonal lattice, chosen so that the three occupy the
same cells and that the neighbours the hexagonal convolutions (``keras_hexagdly``) find on the grid are the true neighbours of the camera. A reflection is needed, not only a rotation:
the convolution keys off the parity of the column (a 2-fold rule), the camera is 3-fold symmetric.

In a model, :class:`~triggerkit.models.layers.ScatterToBoards` puts the waveform ``(B, 432, T)`` on these grids. The boards are folded into the batch axis, ``(3B, T, 19, 14, 1)``
(row ``3b + k`` is board ``k`` of event ``b``), so the same weights are applied to the three of them. :class:`~triggerkit.models.layers.UnfoldBoards` undoes the folding, ``(B, 3, ...)``, and
:class:`~triggerkit.models.layers.BoardMax` takes the best board: the event fires if any board does.

What a board has to say: the labels
-----------------------------------

``TriggerDataset(split="board")`` gives one label per board, ``(B, 3)``, instead of one per event.

* The NSB, and any type that is not a positive, is negative on **every** board.
* A gamma (or a ``positive_types`` event, a muon) is positive on a board when the true photoelectrons summed over the patches that board **owns** reach ``board_n_pe_min`` (10 by default).
  The overlap is not counted: a patch is counted once, by its owner. The sum comes from ``true_image`` (the dataset adds it to the targets); :meth:`~triggerkit.data.dataset.TriggerDataset.board_n_pe`
  computes it.

So a shower that sits across the border of two boards is split between them: one board may hold most of the light and the other too little to count.

The n_pe window, board by board
-------------------------------

With ``npe_weighting=NpeWeighting(...)`` the dataset adds ``features["npe_channels"]``, ``(B, 3, 4)``: for every board ``[label, positive weight, negative weight, in zone]``
(:doc:`training`). The n_pe given to the weighting is the one of the board, as defined above, so the window is a window **per board**.

.. figure:: img/boards_npe_window.png
   :width: 100%

   Three gamma showers of a simulation file, counted per board with the window 50-200 p.e. Top: the p.e. of every patch; the outline of a patch is the colour of its board. Bottom: the p.e. each
   board owns, and what the board is asked: inside the window it is a target (weight 1); outside it, whether below or above, its weight is 0 and the model is free.

With the window ``NpeWeighting(50, 200, shape=in_window, below="ignore", n_cut=50, n_max=200)`` of ``examples/train_hexcnn_boards_npe.py``, what a board weighs in the loss:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Board of
     - Target
     - Weight
     - In the zone of the metrics
   * - gamma or muon, 50 to 200 p.e. on its own patches
     - 1
     - 1
     - yes
   * - gamma or muon, fewer or more
     - 0
     - 0
     - no
   * - NSB event (every board)
     - 0
     - 1
     - no
   * - proton (every board)
     - 0
     - ``negative_weights["proton"]``
     - no

The event-level numbers follow the same rule: for the metrics an event is in the zone when **at least one** of its boards is (``ExactMetrics`` reads the best board). A weight of 0 does not mean
the board is "wrong" when it fires: it is not counted at all. A proton is read with the weight you give it: ``1`` as much as a NSB event, ``0`` read but not learned from.

The rotations of ``gamma_rotations`` turn the true image together with the waveform, so a rotated shower is counted on the boards it falls on after the turn.

Three scripts, three levels
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Script
     - What it shows
   * - ``examples/train_hexcnn_boards.py``
     - The layout only: boards on a shared grid, one score per board, ``BoardMax``, a pairwise AUC loss, the best of several filters kept, the threshold calibrated. Simulated NSB,
       a fixed cut of ``board_n_pe_min`` p.e. per board, no weighting, no protons.
   * - ``examples/train_hexcnn_mask.py``
     - The same layout with a second head, a mask of the pixels that carry signal, and binary cross-entropies.
   * - ``examples/train_hexcnn_boards_npe.py``
     - Everything on this page: ``split="board"``, the n_pe window per board, protons as negatives, muons as positives, real noise merged on the fly, ``ExactMetrics`` and
       ``ParticleRates``. Needs the ``hexcnn`` extra. Its model is small and meant to be replaced.

The last one is the recipe; read :doc:`real_noise` for the data (``RealNoise``, ``split_nsb``) and :doc:`training` for the weighting and the two callbacks.

Run it::

    python examples/train_hexcnn_boards_npe.py "gammas/*.hdf5" "protons/*.hdf5" "muons/*.hdf5" "noise/*.hdf5" --output my_run

The four arguments are file patterns (quote them) of files converted with ``triggerkit-convert`` (the commands are in the docstring of the script and in :doc:`real_noise`). The options are
``--output`` (the folder of the results), ``--epochs`` (30), ``--max-samples`` (the events read per type to train on, 50000) and ``--proton-weight`` (what a proton weighs as a negative, 1).
The folder gets ``best.keras`` (the epoch with the best AUC in the n_pe window, saved as soon as it is reached, so a stopped run keeps it), ``last.keras`` and ``history.csv``. Every epoch the log
has an ``EXACT`` line (exact AUC and efficiency at 1 % of the NSB, for all the showers and for the n_pe window) and a ``PARTICLES`` line (the fraction of gammas, protons and muons above that cut).

The same model on the FPGA: HGQ2 and hls4ml
-------------------------------------------

``--model hgq2`` trains the same network fully quantized (HGQ2): the width of every weight and every activation is learned, and the size of the network is a target (``TARGET_EBOPS``, the
bit operations) that a controller on the weight of the size term in the loss reaches. The recipe, layer by layer, is in the docstrings of ``make_model`` and ``make_hgq2_model`` and
in the docstring of the script. Needs the ``qat`` extra.

``examples/export_hls_boards.py`` then takes the saved model to the FPGA::

    python examples/export_hls_boards.py my_run/best.keras SAMPLE.npz --output build_board --synth

* It extracts the core of ONE board (the three boards run the same core), rewrites the per-cell time convolution, which hls4ml has no layer for, as 1x1 convolutions that keep the quantizers
  of the trained model, and checks after every step that the logit is the trained model's logit (four lines, all 0 when it is right).
* It generates the hls4ml project, and with ``--synth`` runs the Vitis HLS synthesis, which reports the latency and an estimate of the LUT, FF, DSP and BRAM.
* That estimate is made before placement. On the model studied for the boards it was about three times above the figure found after routing with Vivado (about 104 k LUT estimated, about
  34 k routed): use it to compare variants, and route the core, which needs a Vivado licence, to quote a figure.

The script
----------

The code of ``examples/train_hexcnn_boards_npe.py``, without its docstring (which says how to read the log, how to load ``best.keras`` and how to adapt the script):

.. literalinclude:: ../examples/train_hexcnn_boards_npe.py
   :language: python
   :start-at: import argparse
   :linenos:

Things to keep in mind
----------------------

* Only the files converted with ``--true-signal`` can be merged on real noise, and ``true_image`` must be in them: both come from ``triggerkit-convert`` on the simulation (:doc:`conversion`).
* The ``trigger`` output of the example (the best board) has no loss of its own: the loss is on the three board logits, as the FPGA decides per board. A loss on the best board only, or an
  extra head such as the mask of ``train_hexcnn_mask.py``, are choices of the model, not of the dataset.
* Counting p.e. per board is a choice about the **training**. The statistics of a trained model (:doc:`statistics`) are measured on the events, with the event firing when any board does;
  to give such a model to ``compute_statistics`` it must be made an event model first (a ``BoardMax`` then a threshold, see :doc:`statistics_examples`).
* A window such as 50-200 p.e. on a board does not select the events of 50-200 p.e. in all: a shower of 300 p.e. spread over three boards can have boards in the window.
