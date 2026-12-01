Training board by board
=======================

The trigger of the SST-1M does not decide on the whole camera at once: it runs on **three FPGA boards**, B1X, B2X and B3X, and the event fires when ANY board fires. A model that is
to be put on the boards learns the same way: one decision per board, on what that board sees.

This page is a guide to the **settings**: for each one, where it is set, what it does, what it is by default, and a small example with the numbers it gives. The questions it answers:

* From how many photoelectrons is a board noise? (:ref:`boards-noise`)
* What does each parameter of ``TriggerDataset`` and ``NpeWeighting`` do, and where does it end up? (:ref:`boards-where`, :ref:`boards-params`)
* What does a batch look like, and what does the loss read? (:ref:`boards-batch`)
* How is a model built so that the three boards share it? (:ref:`boards-model`)

The numbers of the tables were computed with the code of the package (``NpeWeighting.channels``, ``bce_target_and_weight``, ``TriggerDataset.board_n_pe``), not written by hand. The figures
are made by ``docs/make_board_figures.py``.

The split of the camera
-----------------------

.. figure:: img/boards_camera.png
   :width: 100%

   Left: the 432 patches of the camera, coloured by the board that OWNS them (144 each). Right: what each board receives: its 144 own patches (full colour) and 48 patches of
   the neighbouring boards (hatched), the "overlap" it needs to compute the neighbourhoods of its own patches at the border.

* A board decides on its **own** patches. The overlap patches are inputs only: they are never the centre of a neighbourhood and never counted as the board's light.
* The membership comes from ``CTA_SST1M_board_pixels_<board>.csv`` (:func:`triggerkit.camera.sst1m.board_patches`, :func:`triggerkit.camera.sst1m.board_own_mask`).

The "light of a board" is the sum of the true photoelectrons of the patches it owns. :meth:`~triggerkit.data.dataset.TriggerDataset.board_n_pe` computes it from a true image ``(B, 432)``::

    own = board_own_mask()                       # (3, 432) True where the board owns the patch
    img = np.zeros((1, 432), np.float32)
    img[0, 0]   = 5                              # a patch owned by B1X
    img[0, 2]   = 3                              # a second patch of B1X
    img[0, 228] = 30                             # a patch owned by B2X
    dataset.board_n_pe(img)                      # -> [[ 8., 30., 0.]]   B1X = 5 + 3, B2X = 30, B3X = 0

A patch is counted ONCE, by its owner. Patch 180 is in the overlap of B2X but belongs to B1X: 50 p.e. there give ``[[50., 0., 0.]]``, and B2X sees the light as an input but does not count it.

One grid for the three boards
-----------------------------

.. figure:: img/boards_grid.png
   :width: 100%

   The three boards on the same 19 x 14 hexagonal grid. The cells they occupy are the same, so ONE network with shared weights can read all three.

The three boards are congruent (the camera has a 120 degree symmetry) but a rotation by 120 degrees is not a move along the rows and columns of a grid, so a plain crop would give each
board another shape. :class:`~triggerkit.models.boards.CameraBoardSplitter` places each board on the grid through a symmetry of the hexagonal lattice, chosen so that the three occupy the
same cells and that the neighbours the hexagonal convolutions (``keras_hexagdly``) find on the grid are the true neighbours of the camera. A reflection is needed, not only a rotation:
the convolution keys off the parity of the column (a 2-fold rule), the camera is 3-fold symmetric.

.. _boards-noise:

From how many p.e. is a board noise?
------------------------------------

This is decided in ONE of two places, and the choice changes what the loss does. A "gamma" board below the limit is either **labelled noise** (the model is taught to say no) or **left free**
(the loss does not look at it). The examples below give, for a gamma whose board holds the n_pe of the first row:

.. csv-table::
   :header: "board p.e. (own patches)", 3, 8, 10, 12, 30, 50, 120, 200, 250, 400
   :widths: 30, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7

   "``board_n_pe_min=10``: label", 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
   "``board_n_pe_min=20``: label", 0, 0, 0, 0, 1, 1, 1, 1, 1, 1

**1. A cut on the label (no weighting).** ``TriggerDataset(split="board", board_n_pe_min=10)``: the label of a board is 1 if the event is a gamma (or a ``positive_types`` event)
AND the board holds at least ``board_n_pe_min`` p.e.; otherwise 0, like the noise. The labels come ``(B, 3)``, the loss is an ordinary binary cross-entropy on them
(``examples/train_hexcnn_boards.py``). A board of a gamma with 8 p.e. IS a negative here::

    dataset = TriggerDataset(sim, split="board", board_n_pe_min=20)      # a board with fewer than 20 p.e. is noise: label 0
    # a gamma with 30 / 12 / 3 p.e. on its three boards: labels [1, 0, 0]

The comparison is ``>=``: a board with exactly ``board_n_pe_min`` is a positive. Default 10.

**2. A weighting (n_pe window).** ``npe_weighting=NpeWeighting(...)`` does not cut a label: it gives every board a weight and says what a board outside the range is. In the batch,
``features["npe_channels"]`` is ``(B, 3, 4)``, per board ``[label, positive weight, negative weight, in zone]``, and the label there is the one of the EVENT (1 for every board of a gamma). With a
weighting, the loss reads these channels and **does not read** ``board_n_pe_min`` any more: the labels ``(B, 3)`` are still produced, but no weighted loss looks at them.

The four ways to say "below the limit" with ``NpeWeighting``, for the same gamma boards (``label`` is always 1; the lines are what the loss reads):

.. csv-table::
   :header: "board p.e. (own patches)", 3, 8, 10, 12, 30, 50, 120, 200, 250, 400
   :widths: 34, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6

   "**A** window 50-200, ``below=""ignore""``: positive weight", 0, 0, 0, 0, 0, 1, 1, 1, 0, 0
   "A: negative weight", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
   "**B** window 50-200, ``below=""negative""``: positive weight", 0, 0, 0, 0, 0, 1, 1, 1, 0, 0
   "B: negative weight", 1, 1, 1, 1, 1, 0, 0, 0, 1, 1
   "**C** step at 50, ``below=""ignore""``: positive weight", 0, 0, 0, 0, 0, 1, 1, 1, 1, 1
   "C: negative weight", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
   "**D** step at 50, ``below=""negative""``: positive weight", 0, 0, 0, 0, 0, 1, 1, 1, 1, 1
   "D: negative weight", 1, 1, 1, 1, 1, 0, 0, 0, 0, 0

A board with a positive weight 0 and a negative weight 0 is **free**: the model may do what it wants, it counts for nothing. The code for each line::

    def in_window(n_pe):                                     # a callable "shape": any function n_pe -> weight in [0, 1]
        return tf.cast((n_pe >= 50) & (n_pe <= 200), tf.float32)

    # A: what examples/train_hexcnn_boards_npe.py does. 8 p.e. is neither signal nor noise: free.
    NpeWeighting(50, 200, shape=in_window, below="ignore", n_cut=50, n_max=200)
    # B: the same window, and everything outside it is noise. 8 p.e. is noise; so is 250 p.e.!
    NpeWeighting(50, 200, shape=in_window, below="negative", n_cut=50, n_max=200)
    # C: a step at 50 p.e.: from 50 up a positive, below: free.
    NpeWeighting(shape="hard", n_high=50)
    # D: a step at 50 p.e.: from 50 up a positive, below it noise. This is "a board under 50 p.e. is noise".
    NpeWeighting(shape="hard", n_high=50, below="negative")

Two points that are easy to get wrong:

* In **B** a board ABOVE 200 p.e. is a negative too: for ``below="negative"`` the negative weight is ``1 - w`` and w is 0 outside the window. To say "noise below 50, positive above"
  use the step **D**. "Noise below 50, positive in 50-200, free above 200" cannot be written with ``NpeWeighting`` alone: with ``below="negative"`` the weights are w and ``1 - w``, so no board is free;
  with ``below="ignore"`` the negative weight is 0 everywhere, so no gamma board is ever noise. A mixed rule is written in the ``pack`` step of your script, from ``features["true_image"]``.
* With a **ramp** (``shape="ramp"``, the default) the weight grows linearly between ``n_low`` and ``n_high``. For ``NpeWeighting(30, 50)`` (the BCE target and weight are what ``bce_target_and_weight``
  gives to the loss):

.. csv-table::
   :header: "board p.e. (own patches)", 10, 30, 40, 45, 50, 120
   :widths: 40, 10, 10, 10, 10, 10, 10

   "positive weight", 0, 0, 0.5, 0.75, 1, 1
   "negative weight, ``below=""negative""``", 1, 1, 0.5, 0.25, 0, 0
   "BCE target / weight, ``below=""negative""``", "0 / 1", "0 / 1", "0.5 / 1", "0.75 / 1", "1 / 1", "1 / 1"
   "BCE target / weight, ``below=""ignore""``", "0 / 0", "0 / 0", "1 / 0.5", "1 / 0.75", "1 / 1", "1 / 1"

The NSB, whatever the weighting, is label 0, positive weight 0, negative weight **1** on every board: ``[0, 0, 1, 0]``. The weighting never touches the noise, so the noise rate stays under control.

The **zone** (the fourth channel) is a different thing: it is what the METRICS count (the efficiency of "the gammas in 50-200 p.e."). It is a hard bound, ``n_cut <= n_pe <= n_max``, and does not
change the loss. ``n_cut`` defaults to the middle of the ramp (to ``n_high`` for ``"hard"``), ``n_max`` to no upper bound. In the example above the loss window and the zone are both 50-200 on
purpose; without ``n_max=200`` a gamma of 250 p.e. would have weight 0 in the loss and still be counted by the metrics.

.. figure:: img/boards_npe_window.png
   :width: 100%

   Three gamma showers of a simulation file, counted per board with the window 50-200 p.e. (setting A). Top: the p.e. of every patch; the outline of a patch is the colour of its board. Bottom:
   the p.e. each board owns, and what the board is asked: inside the window it is a target (weight 1); outside it, whether below or above, its weight is 0 and the model is free.

.. _boards-where:

Where each setting goes
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Setting
     - Set in
     - What it is for
   * - ``split="board"``
     - ``TriggerDataset``
     - one label per board ``(B, 3)`` instead of one per event; ``features["true_image"]`` added
   * - ``board_n_pe_min`` (10)
     - ``TriggerDataset``
     - the label cut of a board, without weighting (:ref:`boards-noise`, case 1)
   * - ``npe_weighting``
     - ``TriggerDataset``
     - adds ``features["npe_channels"]``, ``(B, 3, 4)``
   * - ``n_low``, ``n_high``, ``shape``, ``below``
     - ``NpeWeighting``
     - the weight of a board as a function of its p.e.; what a board outside the range is
   * - ``n_cut``, ``n_max``
     - ``NpeWeighting``
     - the zone the metrics count
   * - ``train_on``, ``positive_types``, ``negative_weights``
     - ``TriggerDataset``
     - which particles are read, which ones are positives, how much a negative weighs
   * - ``split_nsb``, ``percent_validation``, ``seed``
     - ``TriggerDataset``
     - how the files are shared between training and validation
   * - ``gamma_rotations``, ``nsb_roll``
     - ``TriggerDataset``
     - the augmentations
   * - ``window``, ``target_sample``
     - ``TriggerDataset``, ``RealNoise``
     - which samples the model reads, and where the shower peak lands in them
   * - ``max_*_samples_*``
     - ``TriggerDataset``
     - caps on the events read per source and per split
   * - ``N_LOW``, ``N_HIGH``, ``T``, ``BATCH_SIZE``, ...
     - constants of the script
     - the values the example feeds to the above; edit them at the top of the script

.. _boards-params:

The settings one by one
-----------------------

``split="board"``
~~~~~~~~~~~~~~~~~

The label is no longer ``(B,)`` but ``(B, 3)``: one per board. The noise is 0 on every board. ``features["true_image"]`` is added to the batch (the dataset needs the true p.e. of each patch;
the files must have been converted with ``--true-signal``, see :doc:`conversion`). Without ``split`` the label is one number per event and a weighting reads the event's ``n_pe``::

    TriggerDataset(sim)                              # label (B,),    weighting on features["n_pe"]
    TriggerDataset(sim, split="board")               # label (B, 3),  weighting on the p.e. of each board

``npe_weighting=NpeWeighting(...)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adds ``features["npe_channels"]``. Its four channels, for a board: ``[label, positive weight, negative weight, in zone]``. You read them yourself, in the step that packs the batch
for ``fit`` (``pack`` in the script)::

    target, weight = bce_target_and_weight(features["npe_channels"])     # (B, 3) each
    # target * log(p) + (1 - target) * log(1 - p), times weight
    # gamma, below="ignore"  : target 1, weight w          (a weight 0: the board is not counted)
    # gamma, below="negative": target w, weight 1
    # NSB                    : target 0, weight 1

``n_low``, ``n_high``: the weight is 0 below ``n_low`` and 1 above ``n_high`` (a ramp in between); with ``shape="hard"`` it is a step at ``n_high`` and ``n_low`` is not used.
``shape``: ``"ramp"``, ``"hard"``, or a function ``n_pe -> weight in [0, 1]`` (as ``in_window`` above); a NaN weight counts as 0.

``train_on``, ``positive_types``, ``negative_weights``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``train_on`` is the list of the sources the training reads: ``"gamma"`` and ``"nsb"`` always, plus ``"proton"`` and / or ``"muon"``. Protons and muons are **negatives** unless named in
``positive_types``. ``negative_weights`` is what a negative of an extra type weighs::

    TriggerDataset(sim, train_on=("gamma", "nsb", "proton", "muon"),
                   positive_types=("muon",),                         # the muons are positives: the trigger must fire on them
                   negative_weights={"proton": 1.0})                  # a proton counts as much as a NSB event
    TriggerDataset(sim, train_on=("gamma", "nsb", "proton"),
                   negative_weights={"proton": 0.0})                  # read, but not learned from: weight 0 (the batch still says it is a proton)

A positive type has no negative weight (``negative_weights={"muon": ...}`` with ``positive_types=("muon",)`` is refused). A muon is counted like a gamma by the weighting: the same window,
per board. Every batch carries ``features["particle"]``, the code of the type, whatever the label says.

``split_nsb``
~~~~~~~~~~~~~

``False`` (default): the validation noise events are the training ones. ``True``: the noise FILES are split between training and validation like the gamma files, and, with a
:class:`~triggerkit.data.real_noise.RealNoise`, the showers of the validation only meet the noise of the validation files. It needs several noise files (with one the split is empty and a
warning says so).

``gamma_rotations``, ``nsb_roll``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gamma_rotations=(0, 120, 240)``: each TRAINING gamma gets one of these camera rotations at random (multiples of 120, the symmetry of the camera); ``(0,)``: none. The true image is turned
with the waveform, so a rotated shower is counted on the boards it falls on after the turn. ``nsb_roll=False`` for a noise that a trigger has already looked at (a circular roll of the pixels would
move its fluctuations away from where that trigger saw them); ``True`` (default) for a triggerless noise. With a ``RealNoise`` the example uses ``nsb_roll=False``.

``window`` and ``target_sample``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The real noise has 50 samples, the model reads ``T = 16``. ``RealNoise(..., target_sample=25)`` puts the peak of every shower at sample 25; ``window=Fixed(25 - 8, 16)`` gives the model the samples 17
to 32, the peak in the middle. Changing ``T`` changes the shape of the input, so the model must be built with the same ``T``.

``max_gamma_samples_train`` and the other caps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``max_{gamma,nsb,extra}_samples_{train,val}``: the number of events READ per source and per split. The script has one option, ``--max-samples`` (50000), and gives a quarter of it to the validation::

    caps = {f"max_{kind}_samples_{split}": max_samples if split == "train" else max_samples // 4
            for kind in ("gamma", "nsb", "extra") for split in ("train", "val")}
    TriggerDataset(sim, **caps)

``n_pe_{min,max}_{train,val}`` is another thing: a STRICT window on the n_pe of the whole shower, applied when the events are read (an event at exactly ``min`` or ``max`` is dropped), not a weighting.

.. _boards-batch:

What a batch looks like
-----------------------

For ``split="board"`` with a weighting, ``train_val_datasets()`` gives ``tf.data`` of ``(features, label)``::

    features["waveform"]       (B, ...)        the FADC counts of the window; the script reshapes it to (B, 432, T)
    features["npe_channels"]   (B, 3, 4)       [label, positive weight, negative weight, in zone] per board
    features["true_image"]     (B, 432)        the true p.e. per patch
    features["particle"]       (B,)            the type code (PARTICLES): gamma, nsb, proton, muon
    features["particle_weight"] (B,)           1 for gammas, NSB and positive types; negative_weights[type] for the others
    label                      (B, 3)          the label of case 1 (gamma and >= board_n_pe_min p.e.); a weighted loss does not read it

What the script gives to Keras (``pack``): the input ``(B, 432, T)`` and, as the target of the loss ``board_logits``, ``[target, weight]`` per board, ``(B, 3, 2)``. The loss is a binary cross-entropy
in which a board of weight 0 does not count::

    def weighted_bce(y_true, y_pred):
        target, weight = y_true[..., 0], y_true[..., 1]
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=y_pred)
        return tf.math.divide_no_nan(tf.reduce_sum(weight * bce), tf.reduce_sum(weight))

What the metrics read (``pack_eval``) is per EVENT: the hard label (``max`` of the boards) and "at least one board is in the zone" (``max`` of the fourth channel). The protons are left out of the
metrics because the cut is set on the noise alone. A weight of 0 does not mean the board is "wrong" when it fires: it is not counted at all.

.. _boards-model:

How the boards share a model
----------------------------

.. code-block:: python

    waveform = keras.Input((432, T), name="waveform")
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)   # (3B, T, 19, 14, 1): the boards are in the batch axis
    ...                                                                             # layers of ONE board: the same weights read the three
    x = GlobalHexMean()(x)                                                          # (3B, 32)
    x = UnfoldBoards(3)(x)                                                          # (B, 3, 32): the boards come back as an axis
    logit = keras.layers.Dense(1)(x)                                                # (B, 3, 1)
    board_logits = keras.layers.Reshape((3,), name="board_logits")(logit)           # trained: one logit per board
    trigger = BoardMax(name="trigger")(logit)                                       # (B, 1): the event fires if ANY board does

:class:`~triggerkit.models.layers.ScatterToBoards` puts the waveform ``(B, 432, T)`` on the three grids and folds them into the batch axis (row ``3b + k`` is board ``k`` of event ``b``), which is
what makes the weights shared. :class:`~triggerkit.models.layers.UnfoldBoards` undoes the folding and :class:`~triggerkit.models.layers.BoardMax` takes the best board. The ``trigger``
output has no loss of its own: the loss is on the three board logits, as the FPGA decides per board.

The scripts
-----------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Script
     - What it shows
   * - ``examples/train_hexcnn_boards.py``
     - The layout only: boards on a shared grid, one score per board, ``BoardMax``, a pairwise AUC loss, the best of several filters kept, the threshold calibrated. Simulated NSB,
       a fixed cut of ``board_n_pe_min`` p.e. per board (case 1 above), no weighting, no protons.
   * - ``examples/train_hexcnn_mask.py``
     - The same layout with a second head, a mask of the pixels that carry signal, and binary cross-entropies.
   * - ``examples/train_hexcnn_boards_npe.py``
     - Everything on this page: ``split="board"``, the n_pe window per board (setting A), protons as negatives, muons as positives, real noise merged on the fly, ``ExactMetrics`` and
       ``ParticleRates``. Needs the ``hexcnn`` extra. Its model is small and meant to be replaced.

The last one is the recipe; read :doc:`real_noise` for the data (``RealNoise``, ``split_nsb``) and :doc:`training` for the weighting and the two callbacks.

Run it::

    python examples/train_hexcnn_boards_npe.py "gammas/*.hdf5" "protons/*.hdf5" "muons/*.hdf5" "noise/*.hdf5" --output my_run

The four arguments are file patterns (quote them) of files converted with ``triggerkit-convert`` (the commands are in the docstring of the script and in :doc:`real_noise`). The options are
``--output`` (the folder of the results), ``--epochs`` (30), ``--max-samples`` (the events read per type to train on, 50000), ``--proton-weight`` (what a proton weighs as a negative, 1) and
``--model`` (``float`` or ``hgq2``, the quantized network of the section below). The folder gets ``best.keras`` (the epoch with the best AUC in the n_pe window, saved as soon as it is reached, so a stopped run keeps it), ``last.keras``
and ``history.csv``. Every epoch the log has an ``EXACT`` line (exact AUC and efficiency at 1 % of the NSB, for all the showers and for the n_pe window) and a ``PARTICLES`` line (the fraction of
gammas, protons and muons above that cut).

To change the n_pe limit, edit ``N_LOW, N_HIGH`` at the top of the script (and ``in_window``, if the window is not a plain interval). To make the boards under the limit noise instead of free,
change ``below="ignore"`` to ``below="negative"`` in ``make_dataset`` (read the first point under "Two points that are easy to get wrong": with a window, the boards above ``N_HIGH`` become noise too).

Quantizing the network with HGQ2
--------------------------------

The network that goes on a board is the float one with every number a fixed-point value, and the **width of each of those numbers is learned**: the training takes bits away where the loss does not
need them. HGQ2 does this with layers that replace the Keras ones (``QConv1D``, ``QDense``, ... in ``hgq.layers``, ``hgly.QConv2d`` for the hexagonal convolution) and with **quantizers**, objects that
say how a tensor is rounded and how many bits it has. This section writes the quantized model step by step; it needs the ``qat`` extra. The complete function is ``make_hgq2_model`` of
``examples/train_hexcnn_boards_npe.py``.

Step 1: the quantizers
~~~~~~~~~~~~~~~~~~~~~~

Three descriptions are enough for the whole network::

    from hgq.constraints import MinMax
    from hgq.quantizer import Quantizer, QuantizerConfig

    # an ACTIVATION: sign k, integer bits i, fractional bits f. One learned width per tensor.
    def act(ints, fracs, signed=0, axes=(0, 1, 2, 3)):
        return QuantizerConfig("kif", "datalane", k0=signed, i0=max(ints, 5), f0=max(fracs, 3),
                               overflow_mode="SAT", round_mode="RND",
                               ic=MinMax(max(ints, 5), 12),        # the integer bits are kept between ints and 12
                               fc=MinMax(3, 10),                   # the fractional bits between 3 and 10
                               homogeneous_axis=axes)              # the axes over which ONE width is shared

    # the INPUT of the network: the 8-bit FADC counts, as they are. Not trainable: this is the hardware.
    input_8bit = QuantizerConfig("kif", "datalane", k0=0, i0=8, f0=0, overflow_mode="SAT", round_mode="RND",
                                 homogeneous_axis=(0, 1, 2), trainable=False)

    # a WEIGHT or a bias: signed, 8 bits to start with, 2 of them integer. The width is learned PER weight.
    weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2)

What each argument does:

* ``"kif"`` / ``"kbi"``: how the format is written, sign + integer + fractional bits (``k0``, ``i0``, ``f0``), or sign + total + integer bits (``k0``, ``b0``, ``i0``). The values with a ``0`` are where the learning starts.
* ``"datalane"`` / ``"weight"``: what is quantized, an activation (a tensor that flows) or a weight (a constant of the layer).
* ``overflow_mode="SAT"``: a value beyond the range is clipped, not wrapped around. ``round_mode="RND"``: rounded to the nearest.
* ``ic`` / ``fc`` (``MinMax(low, high)``): bounds on the integer / fractional bits, so that the learning does not take them outside what the FPGA types can hold.
* ``homogeneous_axis``: the axes over which the width is the SAME. ``(0, 1, 2, 3)`` is one width for the whole tensor. A width per channel is possible (leave the channel axis out) but
  the streaming mode of hls4ml (``io_stream``) cannot build it on the input of every layer (met on an earlier model); one width per tensor never meets that.
* ``trainable=False``: this quantizer is a constant of the hardware (the FADC is 8 bit, unsigned).

Step 2: replace the layers
~~~~~~~~~~~~~~~~~~~~~~~~~~

Each layer takes two more arguments, the quantizer of its **input** (``iq_conf``) and those of its weights and biases (``kq_conf``, ``bq_conf``). The activation is given to the layer
(``activation="relu"``), no longer as a separate ``ReLU``. A float layer and its quantized form, side by side:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Float (``make_model``)
     - HGQ2 (``make_hgq2_model``)
   * - ``Rescaling(1/32)``
     - nothing: the input is the raw 8-bit output and ``input_8bit`` says so
   * - ``Conv3D(8, (5,1,1), strides=(2,1,1))`` + ``ReLU``
     - ``QConv1D(8, 5, strides=2, activation="relu", name="temporal_0", iq_conf=input_8bit, **w)``
   * - ``Conv3D(8, (3,1,1))`` + ``ReLU``
     - ``QConv1D(8, 3, name="temporal_1", iq_conf=act(8, 4, axes=(0,1,2)), **w)``
   * - ``TimeMean()``
     - ``QAveragePooling1D(T // 2, name="time_mean", iq_conf=act(9, 4, signed=1, axes=(0,1,2)))``
   * - ``hgly.Conv2d(16, kernel_size=1, share_neighbors=False)`` + ``ReLU``
     - ``hgly.QConv2d(16, kernel_size=1, share_neighbors="ring", activation="relu", name="spatial_shared", iq_conf=act(6, 4, signed=1), **w)``
   * - ``hgly.Conv2d(32, kernel_size=1, strides=2)`` + ``ReLU``
     - ``hgly.QConv2d(32, kernel_size=1, strides=2, share_neighbors="ring", activation="relu", name="spatial_trigger", iq_conf=act(7, 4), **w)``
   * - ``GlobalHexMean()``
     - ``QGlobalAveragePooling2D(name="global_mean", iq_conf=act(10, 4))``
   * - ``Dense(1)``
     - ``QDense(1, name="dense_out", iq_conf=act(9, 4, axes=(0,1,2)), **w)``

with ``w = dict(kq_conf=weights, bq_conf=weights)``. Four things to know when you write one of these:

* **Names.** Name every layer you will look for afterwards (the export finds ``temporal_0``, ..., ``dense_out`` with ``model.get_layer(name)``).
* **The time convolution is 1D.** ``QConv1D`` reads one time series: ``(batch, T, channels)``. The grids are ``(3B, T, 19, 14, 1)``, so a layer puts each cell in the batch axis
  (``FoldCells``: ``(B, T, P, C)`` to ``(B*P, T, C)``) and brings the cells back after the mean over time (``UnfoldCells``: ``(B*P, C)`` to ``(B, P, C)``). They are layers without weights in
  ``triggerkit.models.hgq2``::

      x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)   # (3B, T, 19, 14, 1)
      x = FoldCells()(keras.layers.Reshape((T, 19 * 14, 1))(x))                       # (3B * 266, T, 1): one time series per cell
      x = QConv1D(8, 5, strides=2, padding="same", activation="relu", name="temporal_0", iq_conf=input_8bit, **w)(x)
      ...
      x = keras.layers.Reshape((19, 14, 8))(UnfoldCells(19 * 14)(keras.layers.Reshape((8,))(x)))   # (3B, 19, 14, 8)

* **Sharing the neighbours.** ``hgly.QConv2d(..., share_neighbors=...)`` ties the weights of the neighbours of a cell, which is fewer products on the FPGA. ``kernel_size=1`` is one ring (the cell and its 6
  neighbours, 7 taps). ``"ring"``: one weight for the centre and one for the whole ring (2 per pair of channels); ``"sym"`` and ``"diag"``: the cells tied in pairs (4); ``False``: 7.
* **The output.** A last ``Quantizer`` on the board logit makes the output what the FPGA gives, and the ``BoardMax`` for ``trigger`` comes after it::

      board = Quantizer(act(8, 4, signed=1, axes=(0,)), name="board_logits")(keras.layers.Reshape((3,))(x))
      trigger = keras.layers.Reshape((1,), name="trigger")(BoardMax()(board))     # not on the FPGA: the decision card takes the maximum
      model = keras.Model(waveform, {"board_logits": board, "trigger": trigger})

The model has the same inputs, outputs and output names as the float one, so the dataset, the packers, the loss and the callbacks of the previous sections do not change.

Step 3: put the size in the loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HGQ2 counts the **EBOPs** of the network, the bit operations of its products (a product of an 8 bit by a 4 bit value is more expensive than of 3 by 3). The training adds ``beta * EBOPs`` to the loss, and
the widths shrink where the loss does not pay for them. A callback moves ``beta`` until the network has the size you ask for::

    from hgq.utils.sugar import BetaPID, FreeEBOPs

    callbacks = [FreeEBOPs(),                                   # puts "ebops" in the logs (and history.csv)
                 BetaPID(target_ebops=2.5e6,                    # the size the network is driven to
                         init_beta=3e-9,                        # beta at the start
                         p=1.0, i=0.1,                          # gains of the PID (proportional, integral)
                         warmup=4,                              # epochs with beta fixed, to learn before squeezing
                         log=True,                              # the error in EBOPs is read in log scale
                         min_beta=1e-11, max_beta=1e-7)]        # beta is clamped to this range
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"board_logits": weighted_bce})
    model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=callbacks + [ExactMetrics(...), ...])

``target_ebops`` is the setting that decides the size of the network; ``beta`` is what the controller moves, so you do not set it. The integral gain ``i`` is what makes ``beta`` follow the error: with
a small ``i`` ``beta`` rises slowly and the network stays big.

Step 4: what to read while it trains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The log and ``history.csv`` have two more columns, ``ebops`` and ``beta``. At the start the widths are large (29 M EBOPs at epoch 1) and the network behaves almost like the float one. ``BetaPID`` waits
``warmup`` epochs, then raises ``beta`` and the EBOPs fall, and the AUC drops as bits are taken away. In the run of 2026-11-30 (30 epochs, ``target_ebops=2.5e6``):

.. csv-table::
   :header: "epoch", "EBOPs", "validation zone AUC", "zone efficiency at 1 % of the NSB"
   :widths: 10, 15, 25, 35

   1, "29.1 M", 0.942, 0.715
   5, "14.3 M", 0.985, 0.914
   13, "7.19 M", 0.990, 0.941
   30, "3.27 M", 0.985, 0.927

Three things follow:

* **The target is not guaranteed.** After 30 epochs the network was at 3.27 M, above the 2.5 M asked for, and still falling. If ``ebops`` stops above the target, give it more epochs, or a larger ``i`` or
  ``init_beta`` so that ``beta`` rises faster, and check that ``beta`` is not stuck at ``min_beta`` or ``max_beta``.
* **``best.keras`` is not the small model.** It is the epoch with the best AUC, which here was epoch 13, still at 7.19 M EBOPs. Read the ``ebops`` of the epoch you keep in ``history.csv``. ``last.keras`` is
  the model after the controller has had its epochs: for the export, use it.
* **The old reference.** The earlier quantized model (qat7) had a zone AUC of 0.965 and an efficiency of 0.85 to 0.87 on the same task.

Step 5: save and load
~~~~~~~~~~~~~~~~~~~~~

The loss of the training is a function of the script that Keras cannot find again, so load without it, and with the custom layers registered::

    from triggerkit.models import load_model        # registers the hexagonal layers and FoldCells / UnfoldCells
    model = load_model("my_run/last.keras", compile=False)
    outputs = model.predict(waveforms)               # {"board_logits": (B, 3), "trigger": (B, 1)}

From the trained model to hls4ml
--------------------------------

What goes on a board is the core of ONE board, from the temporal convolution to the logit: the three boards run the same core, the scatter of the patches onto the grid is wiring, and "any board fires"
is decided by another card. hls4ml converts a Keras model; the steps below make one out of the trained model **without changing a single number**, and check it at every step. The functions are in
``examples/export_hls_boards.py``; this is what they do.

Step 1: the core of one board
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rebuild the core on an input of ONE board's grid, ``(19, 14, 16)`` (16 samples per cell), by calling the **same layer objects** of the trained model: the weights and the quantizers are the trained ones, not
copies::

    trained = load_model("my_run/last.keras", compile=False)
    temporal_0, temporal_1, time_mean = (trained.get_layer(n) for n in ("temporal_0", "temporal_1", "time_mean"))
    grid = keras.Input((19, 14, 16), name="board_grid")
    ...                                                   # the time block, rewritten: step 2
    x = trained.get_layer("spatial_shared")(x)            # the layer objects of the trained model, not copies
    x = trained.get_layer("spatial_trigger")(x)
    x = trained.get_layer("global_mean")(x)
    x = keras.layers.Reshape((1, 32))(x)                  # dense_out was built on (boards, 32)
    x = trained.get_layer("dense_out")(x)
    core = keras.Model(grid, keras.layers.Reshape((1,))(x))

Step 2: rewrite what hls4ml has no layer for, and nothing else
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

hls4ml has no convolution along the time of every cell (``QConv1D``). But each of the three layers of the time block is **linear** once its quantizer is set aside (the two convolutions, the mean over the
steps; the ``ReLU`` between them is not linear and stays a layer). A linear layer is a matrix and a bias: feed it the unit vectors and read them::

    def linear_map(function, n_in, in_shape):
        bias = function(np.zeros((1, *in_shape)))                   # the answer to zero
        basis = np.eye(n_in).reshape(n_in, *in_shape)               # the unit vectors
        return function(basis).reshape(n_in, -1) - bias, bias       # the matrix, the bias

Each matrix becomes a 1x1 convolution over a grid whose channels are the time samples. **Keep the quantizers of the trained model** at the same places (``temporal_0.iq`` on the input, ``temporal_1.iq``
before the second convolution, ``time_mean.iq`` before the mean)::

    x = temporal_0.iq(grid)                           # the input quantizer: unsigned 8 bit
    x = Conv2D(first.shape[1], 1, name="temporal_0")(x);  x = Activation("relu")(x)
    x = temporal_1.iq(x)
    x = Conv2D(second.shape[1], 1, name="temporal_1")(x)
    x = time_mean.iq(x)
    x = Conv2D(8, 1, use_bias=False, name="time_mean")(x)

Folding the whole block into one matrix would be smaller and would remove the quantizers in between, so it would no longer be the model that was trained. The rule: **change the form of a layer, never the numbers.**

Step 3: freeze and patch
~~~~~~~~~~~~~~~~~~~~~~~~

::

    frozen, _ = hgly.freeze(model)                    # the weights are replaced by their quantized values; the activation quantizers stay as layers
    register_hex_gather_layers("Vitis")
    patched = patch_model_for_hls(frozen)             # the hexagonal layers become gathers + plain convolutions that hls4ml knows

Step 4: the hls4ml configuration, which decides the size
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    import hls4ml
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")   # one entry per layer
    hex_reuse_config(config, patched)                     # the ReuseFactor of the hexagonal layers
    config["Model"]["Strategy"] = "Resource"              # or "Latency"
    config["LayerName"]["temporal_1"]["ReuseFactor"] = 2
    check_hls_config(config, patched, io_type="io_stream")
    hls_model = hls4ml.converters.convert_from_keras_model(
        patched, hls_config=config, io_type="io_stream", backend="Vitis", output_dir="build_board",
        part="xc7vx485tffg1927-2", clock_period=4.0, project_name="hexcnn_hgq2_board")           # 4 ns = 250 MHz, the VC707 part
    hls_model.compile()                                   # the C simulation

* ``Strategy``: ``"Resource"`` shares multipliers between outputs (smaller, slower), ``"Latency"`` unrolls (larger, faster).
* ``ReuseFactor``: how many times a multiplier is reused for one layer; a larger factor means fewer multipliers and more cycles.
* ``clock_period``: the target clock in ns.
* The **types** (inputs, weights, accumulators, outputs) are derived by hls4ml from the quantizers of the model, which is why they are kept. The **widths** were learned in the training: they are the
  strongest lever on the size, and they are not changed here.

Step 5: check, then synthesize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After every step compare the logit with the trained model's (``dense_out``) on events of the data, over ``(N, 432, 16)`` waveforms with a pedestal and showers, not an easy class: with values that never come near
the range of a quantizer, a type that is too narrow would not show. The four comparisons, in the run of 2026-11-30 (64 real events, 192 board logits from -40.3 to 8.4):

.. csv-table::
   :header: "step", "max difference with the trained logit"
   :widths: 50, 50

   "[1] the 1x1 form", 0
   "[2] after ``hgly.freeze``", 0
   "[3] after ``patch_model_for_hls``", 0
   "[4] C simulation of the HLS code", 0

All four must be 0: the network is quantized so that the firmware and the Python model are the same function. A difference at [1] is the rewrite, at [2] the freeze, at [3] the patch, at [4] a type that
hls4ml chose too narrow (an accumulator that wraps). Then you know where to look. Then the Vitis HLS synthesis::

    hls_model.build(csim=False, synth=True, cosim=False, validation=False, export=False)
    hls4ml.report.read_vivado_report("build_board")        # latency, LUT, FF, DSP, BRAM_18K

For that model (``last.keras``, 3.27 M EBOPs, ``Resource``, 4 ns, VC707 part), the estimate was **88 225 LUT** (29 %), 78 567 FF, 475 DSP, 225 BRAM_18K, a latency of 1620 to 4320 cycles (6.6 to 17.5 us)
and an estimated Fmax of 247 MHz (4.048 ns for 4.00 asked): the margin is small. It took 54 seconds.

That is an ESTIMATE of the HLS tool, made before placement. On the model studied before (qat7) it came out about three times above what Vivado found after routing (about 104 k LUT estimated against about
34 k routed). Use it to compare variants with each other; for a figure to put in front of a budget, export the core (``hls_model.build(export=True)``), implement it in Vivado out of context and read the
utilisation report, which needs a Vivado licence. The latency in cycles comes from the HLS schedule and is not changed by the placement; the clock that is reached is (read the timing of the implementation).

What this does not cover: the numbers of the architecture (8 filters, kernels 5 and 3, 16 and 32 channels, 16 samples) are constants of ``board_model``, so another architecture needs both the model and that
function edited; the C simulation is checked, the co-simulation of the RTL (``cosim``) is not; and the maximum over the boards is not in the core.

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
* A loss on the best board only, or an extra head such as the mask of ``train_hexcnn_mask.py``, are choices of the model, not of the dataset.
* Counting p.e. per board is a choice about the **training**. The statistics of a trained model (:doc:`statistics`) are measured on the events, with the event firing when any board does;
  to give such a model to ``compute_statistics`` it must be made an event model first (a ``BoardMax`` then a threshold, see :doc:`statistics_examples`).
* A window such as 50-200 p.e. on a board does not select the events of 50-200 p.e. in all: a shower of 300 p.e. spread over three boards can have boards in the window.
