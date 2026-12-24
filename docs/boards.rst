Training board by board
=======================

The trigger of the SST-1M runs on **three FPGA boards**, B1X, B2X and B3X, and the event fires when ANY board fires. A model for the boards learns the same way: one decision per board, on what
that board sees. This page goes through the settings: where each one is set, what it does, and the numbers it gives. The numbers of the tables were computed with the package
(``NpeWeighting.channels``, ``bce_target_and_weight``, ``TriggerDataset.board_n_pe``); the figures come from ``docs/make_board_figures.py``.

The split of the camera
-----------------------

.. figure:: img/boards_camera.png
   :width: 100%

   Left: the 432 patches, coloured by the board that OWNS them (144 each). Right: what each board receives: its 144 own patches (full colour) and 48 of the neighbouring boards (hatched), the
   "overlap" it needs at the border.

A board decides on its **own** patches; the overlap patches are inputs only, never counted as its light (``board_patches``, ``board_own_mask`` in :mod:`triggerkit.camera.sst1m`).
The light of a board is the sum of the true p.e. of the patches it owns (:meth:`~triggerkit.data.dataset.TriggerDataset.board_n_pe`, from a true image ``(B, 432)``)::

    img = np.zeros((1, 432), np.float32)
    img[0, 0], img[0, 2] = 5, 3                  # two patches owned by B1X
    img[0, 228] = 30                             # a patch owned by B2X
    dataset.board_n_pe(img)                      # [[ 8., 30., 0.]]

A patch is counted once, by its owner: patch 180 is in the overlap of B2X but belongs to B1X, so 50 p.e. there give ``[[50., 0., 0.]]``.

.. figure:: img/boards_grid.png
   :width: 100%

   The three boards on the same 19 x 14 hexagonal grid: ONE network with shared weights reads all three.

A rotation by 120 degrees is not a move along the rows and columns of a grid, so :class:`~triggerkit.models.boards.CameraBoardSplitter` places each board through a symmetry of the hexagonal
lattice (a reflection is needed too: the hexagonal convolution keys off the parity of the column) so that the three occupy the same cells and the neighbours on the grid are the true ones.

.. _boards-noise:

From how many p.e. is a board noise?
------------------------------------

Two places decide it, and the loss does not do the same in both. A gamma board below the limit is either **labelled noise** (the model learns to say no) or **left free** (not counted).

**1. A cut on the label, without weighting.** The label of a board is 1 if the event is a gamma (or a ``positive_types`` event) AND the board holds at least ``board_n_pe_min`` p.e. (``>=``, default 10);
otherwise 0, like the noise. The loss is an ordinary cross-entropy on the labels ``(B, 3)`` (``examples/train_hexcnn_boards.py``)::

    TriggerDataset(sim, split="board", board_n_pe_min=20)       # a gamma with 30 / 12 / 3 p.e. on its three boards: labels [1, 0, 0]

.. csv-table::
   :header: "board p.e. (own patches)", 3, 8, 10, 12, 30, 50, 120, 200, 250, 400
   :widths: 30, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7

   "``board_n_pe_min=10``: label", 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
   "``board_n_pe_min=20``: label", 0, 0, 0, 0, 1, 1, 1, 1, 1, 1

**2. A weighting.** ``npe_weighting=NpeWeighting(...)`` gives every board a weight instead of cutting a label. ``features["npe_channels"]`` is ``(B, 3, 4)``, per board
``[label, positive weight, negative weight, in zone]``, and the label is the EVENT's (1 on every board of a gamma). The weighted loss reads these channels and **no longer reads**
``board_n_pe_min``. Four ways to say "below the limit", for a gamma board with the n_pe of the first row:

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

Positive and negative weight both 0: the board is **free**. ::

    def in_window(n_pe):                                     # a "shape": any function n_pe -> weight in [0, 1]
        return ops.cast(ops.logical_and(n_pe >= 50, n_pe <= 200), "float32")   # from keras import ops

    NpeWeighting(50, 200, shape=in_window, below="ignore",   n_cut=50, n_max=200)   # A: what the example script does
    NpeWeighting(50, 200, shape=in_window, below="negative", n_cut=50, n_max=200)   # B: outside the window is noise, above 200 too
    NpeWeighting(shape="hard", n_high=50)                                           # C
    NpeWeighting(shape="hard", n_high=50, below="negative")                         # D: "a board under 50 p.e. is noise"

* In **B** a board ABOVE 200 p.e. is noise too: the negative weight is ``1 - w`` and w is 0 outside the window. "Noise below 50, positive in 50-200, free above 200" cannot be written with
  ``NpeWeighting`` alone (with ``"negative"`` no board is free, with ``"ignore"`` no gamma board is noise): write it in the ``pack`` step, from ``features["true_image"]``.
* The default shape is a **ramp** between ``n_low`` and ``n_high``. ``NpeWeighting(30, 50)``, with what ``bce_target_and_weight`` gives the loss:

.. csv-table::
   :header: "board p.e. (own patches)", 10, 30, 40, 45, 50, 120
   :widths: 40, 10, 10, 10, 10, 10, 10

   "positive weight", 0, 0, 0.5, 0.75, 1, 1
   "negative weight, ``below=""negative""``", 1, 1, 0.5, 0.25, 0, 0
   "BCE target / weight, ``below=""negative""``", "0 / 1", "0 / 1", "0.5 / 1", "0.75 / 1", "1 / 1", "1 / 1"
   "BCE target / weight, ``below=""ignore""``", "0 / 0", "0 / 0", "1 / 0.5", "1 / 0.75", "1 / 1", "1 / 1"

The NSB is always ``[0, 0, 1, 0]`` on every board: the weighting never touches the noise. The **zone** (fourth channel) is what the METRICS count, ``n_cut <= n_pe <= n_max``; it does not change the
loss. ``n_cut`` defaults to the middle of the ramp (``n_high`` for ``"hard"``), ``n_max`` to no bound: without ``n_max=200`` a gamma of 250 p.e. has weight 0 in the loss and is still counted by the metrics.

.. figure:: img/boards_npe_window.png
   :width: 100%

   Three gamma showers counted per board with the window 50-200 (setting A). Top: the p.e. of every patch, outlined in the colour of its board. Bottom: the p.e. each board owns; inside the window
   it is a target (weight 1), outside it the weight is 0.

.. _boards-params:

The other settings
------------------

All are arguments of ``TriggerDataset`` unless said otherwise.

.. warning::

   The parts of this page on real noise (``RealNoise``, ``examples/train_hexcnn_boards_npe.py``) describe code that is **not validated yet: do not use it
   for now**. Train on the simulated NSB, as ``examples/train_boards_triggerless.py`` does.

``split="board"``: the label is ``(B, 3)`` instead of ``(B,)`` and ``features["true_image"]`` is added (written by the conversion of any simulation, with or without ``--true-signal``: :doc:`conversion`). A weighting then reads the p.e. of each
board instead of the event's ``n_pe``::

    TriggerDataset(sim)                      # label (B,),   weighting on features["n_pe"]
    TriggerDataset(sim, split="board")       # label (B, 3), weighting on the p.e. of each board

``train_on``, ``positive_types``, ``negative_weights``: the sources read (``"gamma"`` and ``"nsb"`` always, plus ``"proton"`` and / or ``"muon"``); the extra types are negatives unless in
``positive_types``; ``negative_weights`` is what an extra negative weighs. A muon is counted like a gamma by the weighting. ``features["particle"]`` always gives the type::

    TriggerDataset(sim, train_on=("gamma", "nsb", "proton", "muon"),
                   positive_types=("muon",),             # the trigger must fire on the muons
                   negative_weights={"proton": 1.0})     # a proton counts as much as a NSB event; 0.0: read, not learned from

``split_nsb=True``: the noise FILES are split between training and validation like the gamma files, and with a :class:`~triggerkit.data.real_noise.RealNoise` a validation shower only meets
the noise of the validation files. It needs several noise files (default ``False``: the validation noise is the training one).

``gamma_rotations=(0, 120, 240)``: each training gamma gets one of these camera rotations at random, and its true image is turned with it (``(0,)``: none). ``nsb_roll=False`` for a noise a trigger
has already looked at (a roll of the pixels would move its fluctuations); ``True`` (default) for a triggerless one.

``window``: which samples of the datacube the model reads. The model must be built with the same length ``T``. The choices:

.. code-block:: python

   from triggerkit.cascade import Full, Fixed
   from triggerkit.alignment import Window

   window=Full()                          # all the samples of the files (50 real, 82 simulated); T = that number
   window=Fixed(17, 16)                   # samples 17..32, the same for every event, nothing aligned
   window=Window(16, 6)                   # 16 samples starting 6 BEFORE the trigger time: needs a trigger (below)

``RealNoise(..., target_sample=25, max_shift=0)``: the real noise has 50 samples; the peak of every shower is put at ``target_sample`` (``max_shift=N`` adds a random shift of up to N samples, so
that the pulse is not always at the same place). With ``Fixed(17, 16)`` and ``target_sample=25`` the model gets samples 17 to 32, the peak in the middle (what the example script does).
Keep ``target_sample`` inside the window, or the pulse is cut.

What to choose depends on the noise you have:

.. csv-table::
   :header: "Your noise", "Noise source", "Window", "Gammas"
   :widths: 24, 30, 18, 28

   "Real night data (pedestal events), no trigger", "``RealNoise(files, signal=...)``", "``Fixed`` or ``Full``", "merged on the noise, peak at ``target_sample``"
   "Simulated NSB, triggerless", "``nsb=""nsb/*.hdf5""``", "``Fixed`` or ``Full``", "simulated with their own noise, same window"
   "Simulated NSB already triggered by the TDSCAN (aligned at sample 22)", "``NsbSet(files, align=""given"", at=22, n_simulated=N)``", "``Window(length, offset)``", "aligned on the fly: ``align_with=<the TDSCAN chain>``, ``observe=Fixed(16, 50)``"

* **Real or triggerless noise**: the model sees every event, nothing is aligned. It is a model that runs ALONE, and its false-trigger rate is relative to the raw night sky. A ``Window`` is
  refused here: it is relative to a trigger time and these events have none. ``nsb_roll=True`` (default) is for the simulated triggerless noise; ``False`` for the real one (the example script).
* **Real noise with gammas simulated WITHOUT noise**: ``RealNoise(files, simulated_charge_drop=0.970, signal="r0")`` with the gammas converted by ``triggerkit-convert --waveform r0``. The merge is the sum of the
  gamma's raw pixels (minus the pedestal stored with them) and a pedestal event of the real files, then the FADC of that event. The alignment is the one of ``RealNoise``: the peak of the
  gamma ALONE goes to ``target_sample``, whatever the noise. It is an alignment on the signal, NOT on a trigger time. In the deployed trigger the model sits after the TDSCAN and its window is
  placed on the TDSCAN trigger time, which is not at a fixed distance from the peak: a model trained this way has not seen that distribution (``max_shift`` only spreads the peak at random).
  It is right for a model that runs alone. For a cascade, align the merged events on the TDSCAN trigger: ``align_with=<chain>``, ``window=Window(T, OFFSET)``,
  ``observe=Fixed(OFFSET, 50 - T)``, ``nsb_roll=False``. The merge comes first, the TDSCAN then runs on the merged event, and the window is cut around its trigger time. The chain must be built for the
  ``50 - T`` samples it observes and the 50 real ones: ``TriggerChain(..., num_samples=50 - T, datacube_samples=50)`` (``build_chain(..., num_samples=50 - T, datacube_samples=50)`` of ``examples/tdscan_chain.py`` passes them on).

  **The edges of the 50 samples.** The window starts ``OFFSET`` samples before the trigger and has ``T`` samples, so it must stay inside the 50. The TDSCAN may only fire on the samples where that is true: this is
  what ``observe`` is for. With ``T = 16`` and ``OFFSET = 8``, ``observe=Fixed(8, 34)`` lets it fire on samples 8 to 41, and the window then starts at 0 to 33: the trigger is ALWAYS at position 8 of the
  window. A shower whose trigger would fall in the first 8 or the last 8 samples is lost (not fired on), as in the first samples of any readout. With ``observe=Full()`` the TDSCAN can fire anywhere and a
  ``Window`` is refused at construction (``needs samples -8..56``): the window could leave the data.

  .. warning::
     **``Window(..., clamp=True)`` does not get round that refusal: the aligner refuses it too.** ``clamp=True`` would move a window that leaves the data back inside it: a trigger at sample 3 would get
     the window [0, 16) with the trigger at position 3, a trigger at sample 48 the window [34, 50) with the trigger at position 14. The trigger would then be at a DIFFERENT place in the window for the
     events at the edges, the model would see a time structure that the real trigger never gives it, and nothing would tell you which events were moved. Restrict ``observe`` instead (the error says
     how): the trigger is then always at the same place, and the events that cannot have a full window are not fired on. ``clamp=True`` is kept for a source that is already aligned (``align="given"``,
     one fixed trigger sample), where every window is moved by the same amount.

  Checked on 6 observation files of 2026-11-14 (3977 pedestal events read) and 1143 gammas of 50-200 p.e. of ``dataset_hdf5_v1`` merged on them, with the TDSCAN of the statistics files
  (``score_quantizer`` 16..128 step 8, power-of-2 ring weights, threshold at register 1037, tau 8.1016: 50 kHz on the simulated NSB) and ``observe=Fixed(8, 34)``, ``Window(16, 8)``: the trigger
  is at position 8 for all 830 gammas that come out; the gamma peak sits at position 11 or 12 of the window for most of them (8 to 15), the dispersion between the trigger and the peak, which
  ``target_sample`` alone does not give. On the 50 samples (``observe=Full()``, no window) 861 of the 1143 gammas pass (75 %): the 31 others fire in the 8 first or 8 last samples, which
  ``observe=Fixed(8, 34)`` gives up. Only 2 noise events of 3977 (0.05 %) pass, against 1 % for the simulated NSB at this threshold: the noise of that night is quieter than the simulation for
  this trigger, and the cascade would have almost no noise to learn from unless the TDSCAN threshold is lowered (register 887, tau 6.94, lets 1 % of this noise and 81 % of the gammas through;
  2 events are little statistics). No training was run that way.
* **TDSCAN-triggered noise**: the model runs AFTER the TDSCAN (a cascade) and only sees what it fired on. This is an alignment (``align_with``), not
  ``gated_by``: ``gated_by`` only keeps the events a chain fires on, with the whole datacube and no window.

  - The noise files already hold triggered events only, with the crossing at sample 22 (the TDSCAN inside sim_telarray puts it there): declare them
    ``NsbSet(files, align="given", at=22)``. Nothing is computed for them, the window is cut around sample 22.
  - The gammas (and protons, muons) have no such file: the TDSCAN runs on them when they are read, the ones it does not fire on are dropped, and the window
    is cut around its trigger time (``trig_time="rising"``: the first sample above the threshold). The TDSCAN looks at the samples ``observe=Fixed(16, 50)``,
    the 50 samples the simulated trigger looked at, so it is built for 50 samples (``num_samples=50``).
  - ``made_by`` says how the noise files were made; the chain compares it with its own definition and refuses a mismatch. Write the threshold of the chain
    (``1037 / 128`` for ``build_chain``; 8.109374 fires the same events, but the comparison is on the number).
  - ``n_simulated``: the events simulated, which cannot be read from files that hold the triggered ones only: 100 000 windows per file (one seed), so
    11 800 000 for the 118 files of ``set1`` and 12 500 000 for the 125 of ``set2``. It is used by the statistics (the NSB rate), not by the training.
  - ``nsb_roll=False``: a trigger has already looked at this noise.

  Each batch then has ``features["t_trig"]`` and ``features["window_start"]``. With ``dataset_hdf5_v1``, ``set1`` to train and ``set2`` to validate:

.. code-block:: python

   import glob
   import sys

   from triggerkit.alignment import Window
   from triggerkit.cascade import Fixed
   from triggerkit.data import NsbSet, Simulation, TriggerDataset

   sys.path.insert(0, "ll-ml-triggerkit/examples")     # tdscan_chain.py is an example script, not part of the package
   import tdscan_chain

   DATASET = "/media/ssd/DATASET_SST1M/dataset_hdf5_v1"
   gammas = sorted(glob.glob(f"{DATASET}/gammas/*.hdf5"))[120:]                       # the first 120 files stay for the statistics
   tdscan = sorted(glob.glob(f"{DATASET}/nsb_tdscan_50khz/set1/*.hdf5"))              # 118 files, 95 294 windows the TDSCAN fired on
   tdscan_val = sorted(glob.glob(f"{DATASET}/nsb_tdscan_50khz/set2/*.hdf5"))          # 125 files, 100 917 windows

   chain, _, _ = tdscan_chain.build_chain(gammas[:1], tdscan, num_samples=50)         # the deployed TDSCAN, threshold 1037 / 128, on 50 samples
   noise = NsbSet(tdscan, val=tdscan_val, align="given", at=22, n_simulated=11_800_000,
                  made_by=dict(trigger="tdscan", threshold=1037 / 128, trig_time="rising", observe=(16, 50)))

   dataset = TriggerDataset(
       Simulation(gamma=gammas, nsb=noise),
       window=Window(16, 6),          # 16 samples starting 6 before the trigger: the trigger is always at position 6
       align_with=chain,              # the gammas are aligned on the fly by the TDSCAN
       observe=Fixed(16, 50),         # the samples the TDSCAN looks at
       nsb_roll=False,
       split="board", load_ram=True, batch_size=64, tel_id_only=1,
   )

**Where the pulse lands** (measured on 16 gamma files and 6 files of ``set1``, 879 gammas and 1 489 noise windows, 2026-12-03): with ``Window(16, 6)``
the trigger is at position 6 for every event; the peak of the gamma signal (``true_signal`` summed over the patches) is at position 9 (median; 8 to 11
for 92 % of them), so about 3 samples after the rising crossing; the noise window starts at sample 16 (22 - 6) and its largest TDSCAN score sits at
position 6 for 96 % of the windows (7 for the others): the fluctuation that fired peaks at the crossing. With ``Window(16, 8)`` everything is 2
samples later: the peak median is at 11 and 28 gammas have their peak on the last sample (10 with offset 6), their pulse is cut. ``Window(16, 6)``
centres the pulse; it is also the window of the cascade statistics (:doc:`statistics`). The window must stay inside the 82 samples: with
``observe=Fixed(16, 50)`` the trigger is at 16 to 65 and the window starts at 10 to 59.

**What it costs**: the TDSCAN and the alignment run again on every gamma READ, at every epoch, including those it drops (about 0.28 ms per event
on the GPU box, 2026-12-03; with ``load_ram=True`` the events are in memory, the TDSCAN is not). On the triggerless NSB, where it keeps 1.7 % of the
windows, an epoch took 3 to 6 times longer than the same training without it; with this triggered noise only the gammas go through it.

The example script does the first row only (real noise, ``Fixed``); ``examples/train_boards_triggerless.py`` does the second (triggerless NSB, ``Fixed``).
The recipe above builds its dataset and reads its batches (the positions above come from it); no per-board model was trained with it yet.

``max_{gamma,nsb,extra}_samples_{train,val}``: events READ per source and split. The script gives ``--max-samples`` (50000) to training and a quarter to validation. ``n_pe_{min,max}_{train,val}`` is
another thing: a strict window on the n_pe of the whole shower, applied when the events are read.

.. _boards-batch:

What a batch looks like
-----------------------

::

    features["waveform"]        (B, ...)   the FADC counts of the window (the script reshapes to (B, 432, T))
    features["npe_channels"]    (B, 3, 4)  [label, positive weight, negative weight, in zone] per board
    features["true_image"]      (B, 432)   the true p.e. per patch
    features["particle"]        (B,)       the type code (PARTICLES)
    features["particle_weight"] (B,)       1 for gammas, NSB and positive types; negative_weights[type] for the others
    label                       (B, 3)     the label of case 1 above; a weighted loss does not read it

``pack`` gives Keras the input ``(B, 432, T)`` and, as the target of ``board_logits``, ``[target, weight]`` per board (``bce_target_and_weight``), ``(B, 3, 2)``. A board of weight 0 counts for nothing::

    def weighted_bce(y_true, y_pred):
        target, weight = y_true[..., 0], y_true[..., 1]
        bce = ops.binary_crossentropy(target, y_pred, from_logits=True)
        return ops.divide_no_nan(ops.sum(weight * bce), ops.sum(weight))

The metrics (``pack_eval``) are per EVENT: the hard label and "at least one board in the zone" (``max`` over the boards). The protons are left out, because the cut is set on the noise alone.

.. _boards-model:

How the boards share a model
----------------------------

.. figure:: img/boards_network.png
   :width: 70%

   The network of ``examples/train_hexcnn_boards_npe.py`` (float version; the quantized one has the same layers, :ref:`below <boards-hgq2>`). The three boards go through the same layers, and the loss is on
   the three board logits.

.. code-block:: python

    waveform = keras.Input((432, T), name="waveform")
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)   # (3B, T, 19, 14, 1): the boards are in the batch axis
    ...                                                                             # layers of ONE board: the same weights read the three
    x = GlobalHexMean()(x)                                                          # (3B, 32)
    x = UnfoldBoards(3)(x)                                                          # (B, 3, 32)
    logit = keras.layers.Dense(1)(x)                                                # (B, 3, 1)
    board_logits = keras.layers.Reshape((3,), name="board_logits")(logit)           # trained: one logit per board
    trigger = BoardMax(name="trigger")(logit)                                       # (B, 1): fires if ANY board does

The boards are folded into the batch axis (row ``3b + k`` is board ``k`` of event ``b``), which is what shares the weights. ``trigger`` has no loss: the loss is on the three board logits, as the
FPGA decides per board.

The scripts
-----------

* ``examples/train_hexcnn_boards.py``: the layout only: shared grid, a score per board, ``BoardMax``, a pairwise AUC loss, a fixed ``board_n_pe_min`` cut (case 1), no weighting, no protons.
* ``examples/train_hexcnn_mask.py``: the same with a second head, a mask of the pixels that carry signal.
* ``examples/train_hexcnn_boards_npe.py``: everything on this page (window A, protons negative, muons positive, real noise, ``ExactMetrics``, ``ParticleRates``). Needs the ``hexcnn`` extra.

::

    python examples/train_hexcnn_boards_npe.py "gammas/*.hdf5" "protons/*.hdf5" "muons/*.hdf5" "noise/*.hdf5" --output my_run

The arguments are quoted file patterns of files made with ``triggerkit-convert`` (:doc:`real_noise`). It writes ``best.keras`` (best AUC in the n_pe window), ``last.keras`` and ``history.csv``, and
logs an ``EXACT`` line (exact AUC and efficiency at 1 % of the NSB) and a ``PARTICLES`` line (fraction of gammas, protons and muons above that cut) every epoch. The n_pe limit is ``N_LOW, N_HIGH`` at the top
of the script; for noise instead of free below it, ``below="negative"`` in ``make_dataset`` (with the window, the boards above ``N_HIGH`` become noise too).

.. _boards-hgq2:

Quantizing the network with HGQ2
--------------------------------

On the FPGA every number is fixed-point, and with HGQ2 the **width of each number is learned**: the training takes bits away where the loss does not need them. HGQ2 replaces the Keras layers
(``hgq.layers.QConv1D``, ``QDense``, ..., ``hgly.QConv2d`` for the hexagonal convolution) and adds **quantizers**. Needs the ``qat`` extra; the whole function is ``make_hgq2_model`` of the script.

Step 1: the quantizers
~~~~~~~~~~~~~~~~~~~~~~

::

    from hgq.constraints import MinMax
    from hgq.quantizer import Quantizer, QuantizerConfig

    def act(ints, fracs, signed=0, axes=(0, 1, 2, 3)):       # an ACTIVATION: sign k, integer bits i, fractional bits f
        return QuantizerConfig("kif", "datalane", k0=signed, i0=max(ints, 5), f0=max(fracs, 3),
                               overflow_mode="SAT", round_mode="RND",
                               ic=MinMax(max(ints, 5), 12), fc=MinMax(3, 10),     # bounds on the integer / fractional bits
                               homogeneous_axis=axes)                             # axes over which ONE width is shared

    input_8bit = QuantizerConfig("kif", "datalane", k0=0, i0=8, f0=0, overflow_mode="SAT", round_mode="RND",
                                 homogeneous_axis=(0, 1, 2), trainable=False)     # the FADC: 8 bit unsigned, fixed by the hardware
    weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2)                  # a WEIGHT: sign, 8 bits total, 2 integer; width learned per weight

* ``"kif"`` / ``"kbi"``: the format as sign + integer + fractional bits, or sign + total + integer bits. The ``0`` values (``i0``, ``f0``, ``b0``) are where the learning starts.
* ``"datalane"`` / ``"weight"``: what is quantized, a tensor that flows or a constant of the layer. ``"SAT"``: clip, not wrap. ``"RND"``: round to the nearest.
* ``homogeneous_axis``: the axes sharing ONE width. ``(0, 1, 2, 3)`` is one width per tensor; a width per channel is possible but the streaming mode of hls4ml could not build it on the input of every
  layer (met on an earlier model).

Step 2: replace the layers
~~~~~~~~~~~~~~~~~~~~~~~~~~

Every layer takes the quantizer of its **input** (``iq_conf``) and of its weights and biases (``kq_conf``, ``bq_conf``), and the ReLU becomes ``activation="relu"``. With
``w = dict(kq_conf=weights, bq_conf=weights)``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Float (``make_model``)
     - HGQ2 (``make_hgq2_model``)
   * - ``Rescaling(1/32)``
     - nothing: the input is the raw 8-bit output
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

* **Name the layers** you will look up later: the export uses ``model.get_layer("temporal_0")`` and so on.
* **The time convolution is 1D**: ``QConv1D`` reads ``(batch, T, channels)``, so ``FoldCells`` puts every cell in the batch axis and ``UnfoldCells`` brings the cells back after the mean over time
  (weightless layers of ``triggerkit.models.hgq2``)::

      x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)   # (3B, T, 19, 14, 1)
      x = FoldCells()(keras.layers.Reshape((T, 19 * 14, 1))(x))                       # (3B * 266, T, 1): one series per cell
      x = QConv1D(8, 5, strides=2, padding="same", activation="relu", name="temporal_0", iq_conf=input_8bit, **w)(x)
      ...
      x = keras.layers.Reshape((19, 14, 8))(UnfoldCells(19 * 14)(keras.layers.Reshape((8,))(x)))   # (3B, 19, 14, 8)

* **``share_neighbors``** ties the weights of a cell's neighbours: fewer products on the FPGA. With ``kernel_size=1`` (the cell and its 6 neighbours, 7 taps): ``"ring"`` 2 weights per pair of channels
  (centre, ring), ``"sym"`` and ``"diag"`` 4, ``False`` 7.
* **The output** goes through a last ``Quantizer``, then ``BoardMax`` for ``trigger``::

      board = Quantizer(act(8, 4, signed=1, axes=(0,)), name="board_logits")(keras.layers.Reshape((3,))(x))
      trigger = keras.layers.Reshape((1,), name="trigger")(BoardMax()(board))     # not on the FPGA
      model = keras.Model(waveform, {"board_logits": board, "trigger": trigger})

Same inputs and output names as the float model: the dataset, the packers, the loss and the callbacks do not change.

Step 3: put the size in the loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HGQ2 counts the **EBOPs** (bit operations) of the network and adds ``beta * EBOPs`` to the loss; the widths shrink where the loss does not pay for them. ``BetaPID`` moves ``beta`` until the
network has the size you ask for::

    from hgq.utils.sugar import BetaPID, FreeEBOPs

    callbacks = [FreeEBOPs(),                              # puts "ebops" in the logs and history.csv
                 BetaPID(target_ebops=1.1e6,               # the size the network is driven to
                         init_beta=7e-9,                   # beta at the start
                         p=1.0, i=0.1,                     # PID gains: a small i makes beta rise slowly
                         warmup=4,                         # epochs with beta fixed, before squeezing
                         log=True,                         # the error in EBOPs is read in log scale
                         min_beta=1e-11, max_beta=1e-7)]   # beta is clamped to this range
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"board_logits": weighted_bce})
    model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=callbacks + [ExactMetrics(...), ...])

``target_ebops`` is the setting; ``beta`` is moved by the controller.

.. important::

   **keras-hexagdly 0.7.3 counts the EBOPs of the layers with** ``share_neighbors`` **lower**: one product per shared weight, as the exported kernel does, instead of one per neighbour. The network is the same, the number is not:
   a saved ``"ring"`` model is counted 2.2 to 2.5 times lower (3.27 M then, 1.31 M now), a ``"sym"`` or ``"diag"`` one 1.4 times lower, an unshared one the same. A target chosen before has to be converted, or the training stops at a network
   about twice as large: 2.5 M then is about 1.1 M now for ``"ring"``. ``beta`` multiplies a smaller number, so ``init_beta`` was raised by the same factor (3e-9 then, 7e-9 now). These two values are converted from the run below; no training was made with them yet.

Step 4: what to read while it trains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ebops`` and ``beta`` are two more columns of the log and of ``history.csv``. The run of 2026-11-30 (30 epochs, ``target_ebops=2.5e6`` and ``init_beta=3e-9`` in the
count before keras-hexagdly 0.7.3; the present count is known for the two epochs whose model was kept):

.. csv-table::
   :header: "epoch", "EBOPs, count of the run", "EBOPs, present count", "validation zone AUC", "zone efficiency at 1 % of the NSB"
   :widths: 10, 20, 20, 25, 35

   1, "29.1 M", "", 0.942, 0.715
   5, "14.3 M", "", 0.985, 0.914
   13, "7.19 M", "2.66 M", 0.990, 0.941
   30, "3.27 M", "1.31 M", 0.985, 0.927

* **The target is not guaranteed.** After 30 epochs of that run: 3.27 M, above its target of 2.5 M and still falling. If ``ebops`` stops above the target, give more epochs, or a larger ``i`` or ``init_beta``, and check that
  ``beta`` is not at ``min_beta`` or ``max_beta``.
* **``best.keras`` is not the small model**: it is the epoch with the best AUC, here epoch 13, more than twice the EBOPs of epoch 30. Read the ``ebops`` of the epoch you keep. For the export use ``last.keras``.
* The earlier quantized model (qat7) had a zone AUC of 0.965 and an efficiency of 0.85 to 0.87 on the same task.

Step 5: save and load
~~~~~~~~~~~~~~~~~~~~~

::

    from triggerkit.models import load_model        # registers the hexagonal layers and FoldCells / UnfoldCells
    model = load_model("my_run/last.keras", compile=False)    # compile=False: the loss is a function of the script

From the trained model to hls4ml
--------------------------------

What goes on a board is the core of ONE board, from the temporal convolution to the logit (the three boards run the same core; the scatter is wiring; "any board fires" is another card). hls4ml
converts a Keras model, so the steps below make one from the trained model **without changing a number**, and check it at every step. The code is in ``examples/export_hls_boards.py``.

Step 1: the core of one board
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rebuild it on the grid of one board, ``(19, 14, 16)``, calling the **same layer objects** as the trained model (its weights and quantizers, not copies)::

    trained = load_model("my_run/last.keras", compile=False)
    temporal_0, temporal_1, time_mean = (trained.get_layer(n) for n in ("temporal_0", "temporal_1", "time_mean"))
    grid = keras.Input((19, 14, 16), name="board_grid")
    ...                                                   # the time block, rewritten: step 2
    x = trained.get_layer("spatial_shared")(x)
    x = trained.get_layer("spatial_trigger")(x)
    x = trained.get_layer("global_mean")(x)
    x = keras.layers.Reshape((1, 32))(x)                  # dense_out was built on (boards, 32)
    x = trained.get_layer("dense_out")(x)
    core = keras.Model(grid, keras.layers.Reshape((1,))(x))

Step 2: rewrite what hls4ml has no layer for
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

hls4ml has no convolution along the time of every cell. But each layer of the time block is **linear** (the two convolutions, the mean; the ReLU between them stays a layer), so it is a matrix and a bias:
feed it the unit vectors and read them::

    def linear_map(function, n_in, in_shape):
        bias = function(np.zeros((1, *in_shape)))                   # the answer to zero
        basis = np.eye(n_in).reshape(n_in, *in_shape)               # the unit vectors
        return function(basis).reshape(n_in, -1) - bias, bias       # the matrix, the bias

Each matrix is a 1x1 convolution over a grid whose channels are the time samples. **Keep the quantizers of the trained model** where they were::

    x = temporal_0.iq(grid)                           # unsigned 8 bit
    x = Conv2D(first.shape[1], 1, name="temporal_0")(x);  x = Activation("relu")(x)
    x = temporal_1.iq(x)
    x = Conv2D(second.shape[1], 1, name="temporal_1")(x)
    x = time_mean.iq(x)
    x = Conv2D(8, 1, use_bias=False, name="time_mean")(x)

One matrix for the whole block would be smaller but would drop the quantizers in between: it would not be the trained model. **Change the form of a layer, never the numbers.**

Step 3: freeze and patch
~~~~~~~~~~~~~~~~~~~~~~~~

::

    frozen, _ = hgly.freeze(core)                     # the weights become their quantized values; the activation quantizers stay as layers
    register_hex_gather_layers("Vitis")
    patched = patch_model_for_hls(frozen)             # the hexagonal layers become gathers + plain convolutions

Step 4: the hls4ml configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    import hls4ml
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")   # one entry per layer
    hex_reuse_config(config, patched)                     # the ReuseFactor of the hexagonal layers
    config["Model"]["Strategy"] = "Resource"              # or "Latency"
    config["LayerName"]["temporal_1"]["ReuseFactor"] = 2
    check_hls_config(config, patched, io_type="io_stream")
    hls_model = hls4ml.converters.convert_from_keras_model(
        patched, hls_config=config, io_type="io_stream", backend="Vitis", output_dir="build_board",
        part="xc7vx485tffg1927-2", clock_period=4.0, project_name="hexcnn_hgq2_board")           # 4 ns = 250 MHz, the VC707
    hls_model.compile()                                   # the C simulation

``Strategy``: ``"Resource"`` shares multipliers (smaller, slower), ``"Latency"`` unrolls (larger, faster). ``ReuseFactor``: how many times a multiplier is reused in a layer (more reuse: fewer
multipliers, more cycles). The **types** are derived by hls4ml from the quantizers, which is why they are kept; the **widths** were learned in the training and are the strongest lever on the size.

Step 5: check, then synthesize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After each step, compare the logit of ``dense_out`` with the trained model's, on ``(N, 432, 16)`` waveforms of real events (pedestal and showers: values that never near the range of a quantizer
would hide a type that is too narrow). In the run of 2026-11-30 (64 real events, 192 logits from -40.3 to 8.4):

.. csv-table::
   :header: "step", "max difference with the trained logit"
   :widths: 50, 50

   "[1] the 1x1 form", 0
   "[2] after ``hgly.freeze``", 0
   "[3] after ``patch_model_for_hls``", 0
   "[4] C simulation of the HLS code", 0

All four must be 0: a difference at [1] is the rewrite, at [2] the freeze, at [3] the patch, at [4] a type chosen too narrow (an accumulator that wraps). Then the synthesis::

    hls_model.build(csim=False, synth=True, cosim=False, validation=False, export=False)
    hls4ml.report.read_vivado_report("build_board")        # latency, LUT, FF, DSP, BRAM_18K

For that model (``last.keras``, 1.31 M EBOPs, ``Resource``, 4 ns, VC707), exported with keras-hexagdly 0.7.0 and hls4ml 1.3.0 (not synthesised again since; the kernels of the hexagonal layers have changed): **88 225 LUT** (29 %), 78 567 FF, 475 DSP, 225 BRAM_18K, latency 1620 to 4320 cycles (6.6 to 17.5 us), estimated Fmax
247 MHz (4.048 ns for 4.00 asked: a small margin); 54 s.

This is an ESTIMATE made before placement: for the model studied earlier (qat7) it was about three times above the figure after routing in Vivado (about 104 k LUT against 34 k). Use it to compare
variants; for a figure to quote, export the core (``hls_model.build(export=True)``) and read the utilisation of an out-of-context Vivado implementation (needs a licence). Not covered: another
architecture (the 8 filters, kernels 5 and 3, 16 and 32 channels are constants of ``board_model``), the co-simulation of the RTL, and the maximum over the boards.

The script
----------

The code of ``examples/train_hexcnn_boards_npe.py`` without its docstring (how to read the log, load a model and adapt the script):

.. literalinclude:: ../examples/train_hexcnn_boards_npe.py
   :language: python
   :start-at: import argparse
   :linenos:

Things to keep in mind
----------------------

* The gammas are merged on real noise from one of two kinds of file (:doc:`real_noise`): an ordinary simulation (with its noise) converted with ``--true-signal``, read with
  ``RealNoise(noise, simulated_charge_drop=0.950, signal="true-signal")``, which is what the example script does; or a simulation WITHOUT NSB or electronic noise converted with ``--waveform r0``, read with
  ``RealNoise(noise, simulated_charge_drop=0.970, signal="r0")``. For the second, change ``signal="true-signal"`` to ``signal="r0"`` in ``make_dataset``. In both cases ``true_image`` (the p.e. of each patch, for the board
  counts) is in the file as long as it is a simulation, whichever way it was converted.
* Counting p.e. per board is a choice of the **training**. The statistics (:doc:`statistics`) are measured on events, firing when any board does: make the model an event model first
  (``BoardMax`` then a threshold, :doc:`statistics_examples`).
* A window of 50-200 p.e. on a board does not select the events of 50-200 p.e.: a shower of 300 p.e. spread over three boards can have boards in the window.
