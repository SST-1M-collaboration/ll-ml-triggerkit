Data sources and training datasets
==================================

Describing the files: ``Simulation``
------------------------------------

:class:`~triggerkit.data.simulation.Simulation` gathers the files of each event type (paths, glob patterns or lists) with their totals (showers simulated).
At least ``gamma`` and ``nsb`` are needed to train; ``proton`` and ``muon`` are optional.

.. code-block:: python

   from triggerkit.data import Simulation, TriggerDataset

   sim = Simulation(gamma="gammas/*.hdf5", nsb="nsb/dummy.hdf5")
   dataset = TriggerDataset(sim, targets=("class", "true_image"))
   raw_train, raw_val = dataset.train_val_datasets()

The total of showers simulated is read from the run tables of the files (``n_showers x shower_reuse``) unless it is given by hand with
``Source(..., n_simulated=...)``. A source that is evaluated but not learned from is declared with ``Watch("proton")``.

Alignment
---------

The alignment (:mod:`triggerkit.alignment`) is a choice of the chain, per data source: ``Window(length, offset)``, ``align_with=<upstream chain>``,
and a mode for each source:

* ``"none"``: the samples are cut at a fixed place;
* ``"given"``: the trigger sample is given with ``at=`` (for instance the index sim_telarray gives for an aligned NSB);
* ``"on_the_fly"``: the upstream chain is run and its trigger time is used.

The windows of :mod:`triggerkit.cascade` are ``Full()``, ``Fixed(start, length)``, ``AlignedClamped(length, offset)`` and
``AlignedStrict(length, offset)``.

Targets
-------

``TriggerDataset(..., targets=(...))`` always gives the binary label ``"class"`` (gamma / NSB). Auxiliary maps are added on request:

``"true_image"``
   the photoelectrons per patch (a spatial map of where the gamma hit), used for an auxiliary mask head;
``"peak_time"``
   the argmax of the noisy waveform;
``"true_signal"``
   the noise-free signal ``(B, 432, T)`` in ADC per patch and sample (the ``true_signal_r0_alpha`` column: the sum of the 3 pixels of each patch, each rounded to an integer ADC). It
   needs HDF5 files converted with
   ``triggerkit-convert --true-signal`` (:doc:`conversion`) and is cut to the window like the waveform and permuted with it by the rotations and
   the NSB roll. A gamma with fewer than 9 p.e. has zeros, and so has the NSB. A shower file converted without ``--true-signal`` is refused at
   once. It is a feature of the batches only: no model reads it unless the training script uses it.

Any other target raises ``NotImplementedError``.

Weighting the gammas by their photoelectrons
--------------------------------------------

:class:`~triggerkit.training.npe_weighting.NpeWeighting` tells the model which gammas matter. With ``NpeWeighting(30, 50, shape="ramp", below="ignore")`` a gamma
weighs 0 under 30 p.e., 1 above 50 p.e. and grows linearly in between. The batches carry ``features["npe_channels"]``, shape ``(B, 4)`` =
``[label, positive weight, negative weight, in zone]``; the labels are not changed, the loss and the metrics read the channels. The NSB is
never weighted. The "zone" of the metrics (for instance the zone AUC) is the gammas with at least ``n_cut`` p.e. (``n_max`` adds an upper bound: a 50-200 window needs ``n_cut=50, n_max=200``) against the NSB.

.. note::
   The AUC depends strongly on how bright the gammas are: compare definitions (all gammas against the zone) before comparing numbers.

The NSB is not split between training and validation by default
---------------------------------------------------------------

``TriggerDataset`` splits the gamma files (and the extra types) between training and validation, but the NSB files are **shared**. ``max_nsb_samples_train`` and
``max_nsb_samples_val`` both read the first events of the same files, so the NSB events of the validation are all among the training ones: 30 of 30 with caps, 100 of 100
without (checked on synthetic files). Only the random roll of the NSB rows differs between the two. A validation metric that depends on the NSB (AUC, efficiency at a fraction of
the NSB) is therefore not independent of the training on that side; for a small model (the 10 weights of a TDSCAN) the effect is small, for a CNN it can be large.

The streaming reader (``load_ram=False``) draws each event from a class picked in proportion to what is left of its cap, so a training epoch mixes the classes from its first batch (before, a file was picked, and with a few noise files among many shower files the epochs came in blocks of one class).

``TriggerDataset(split_nsb=True)`` splits the NSB files like the gamma files (training and validation then read different files; on a :doc:`real_noise` each split's showers meet only the noise of its own files). It needs several NSB files: with one, the split is empty (a warning) and the file stays shared.

``train_val_datasets()`` prints what each split holds (``TriggerDataset.summary()`` returns the same table)::

    TriggerDataset: what each split holds (zone = n_pe >= 60 on at least one board)
    type     | train: files    events  in zone |   val: files    events  in zone
    gamma    |           64     49993     9269 |           16     12493     2346
    nsb      |            1     49986        0 |            1     12492        0
    proton   |          112     49993        0 |           28     12492        0
    muon     |           80      3308     1528 |           20       859      410
    total    |                 153280          |                  38336

(``examples/train_boards_triggerless.py`` on ``dataset_hdf5_v1``.) The events are counted only when the splits are in RAM (``load_ram=True``); a streamed split shows ``?``. The training is
reshuffled at every epoch and only full batches are kept, so its counts move by less than one batch from an epoch to the next.

When the NSB comes as separate sets (one file to train on, one to validate on, one kept for the statistics, as in ``dataset_hdf5_v1/nsb_triggerless/{train,val,test}``) say which is which: ``Simulation(nsb=NsbSet(train_files, val=val_files))``. Nothing is split then (``split_nsb=True`` with it is an error), and a file cannot be on both sides.

``load_ram=True`` reads the events once and keeps them in memory (an epoch of the board example takes 15 s, 4 minutes to load 50 000 events of each type); ``load_ram=False`` reads them again at every epoch, about 50 events per second here. Read from RAM, the dataset knows its number of batches and tells Keras (the progress bar shows it from the first epoch); streamed, it does not, and Keras finds out at the end of the first epoch. The training split is shuffled, and the validation is put in a random order once, with a fixed seed: the validation is the same events in the same order at every pass, and its first batches hold every class (they did not before 0.3.0: a validation read from RAM came in the order of its files, the NSB last).

Other knobs
-----------

``split="board"``
   the trigger runs on 3 FPGA boards: the label becomes one 0/1 per board, shape ``(B, 3)``. A board is positive when the event is a gamma (or a ``positive_types`` event, label 1) and
   the true p.e. summed over the board's own patches reaches ``board_n_pe_min``. With ``npe_weighting`` the n_pe of the weighting is that of the board too. The split of the camera, the shared grid and
   the weighting per board are explained, with figures, in :doc:`boards`.
``gamma_rotations=(0, 120, 240)``
   each training gamma gets one of these rotations at random, redrawn at every pass (the camera is 3-fold symmetric). It is a pixel permutation of the waveform, the pedestal, ``true_image``, ``peak_time`` and ``true_signal`` (432 patches, or the 1296 pixels of a raw r0). The NSB and the other showers are not turned, except on a :doc:`real_noise` (every row is turned). The validation is not turned. The truth features ``azimuth``, ``xcore`` and ``ycore`` are not turned (``triggerkit-convert --rotations`` and ``triggerkit-merge --rotations`` turn the truth when they write a file).
``gated_by``
   cascade training: keep only the events one or more frozen upstream chains fire on.

Reading the files yourself: patch7 and the TDSCAN
-------------------------------------------------

For your own pipeline (numpy, PyTorch, anything), without ``TriggerDataset``: read the FADC output ``r0alpha`` with h5py, then compute the two trigger stages
with sst1mpipe (``DigiCam.cluster_7_matrix`` and ``TriggerTDSCANEmulator``, one event at a time). They come out before any threshold, as ``triggerkit-convert --stages`` would write them (``dataset_hdf5_v1`` was
converted without it).

.. code-block:: python

   import glob

   import hdf5plugin  # noqa: F401  needed to read the compressed tables
   import h5py
   import numpy as np
   from sst1mpipe.constants import SUBARRAY_DESCRIPTION
   from sst1mpipe.instrument.camera import DigiCam
   from sst1mpipe.trigger import TriggerTDSCANEmulator
   from traitlets.config import Config

   DATASET = "/media/ssd/DATASET_SST1M/dataset_hdf5_v1"

   # The TDSCAN configuration, here the deployed one. Change it to try another (the thresholds must then be set again).
   EDGES_RANGE, EDGES_BITS = (16, 128), 4                               # score_quantizer: 2**4 - 1 = 15 edges from 16 to 128
   EDGES = np.linspace(*EDGES_RANGE, 2 ** EDGES_BITS - 1).astype(int)   # 16, 24, ..., 128: each sample becomes a code 0..15
   RING_WEIGHTS = np.array([   # (centre, each of the 6 neighbours) for the codes at t-2 ... t+2, in multiples of 1/128
        2 ** -1, -2 ** -7,     # t-2
       -2 ** -1, -2 ** -5,     # t-1
       -2 ** -1, -2 ** -3,     # t
        2 ** -1,  2 ** -4,     # t+1
        2 ** -1,  2 ** -2,     # t+2
   ])

   tdscan = TriggerTDSCANEmulator(SUBARRAY_DESCRIPTION, config=Config({"TriggerTDSCANEmulator": {
       "score_quantizer_edges": EDGES.tolist(), "eps_t": 2, "ring_weights": RING_WEIGHTS.reshape(5, 2).tolist()}}))     # floating point (its fixed-point mode is not used)

   PATCH7_THRESHOLD = 223    # patch7 fires when a sum reaches 223          (about 50 kHz of NSB)
   TDSCAN_THRESHOLD = 1037   # the TDSCAN fires above 1037, register units  (about 50 kHz of NSB, deployed configuration)

   # 1. Read 256 events of a gamma file. The tables hold the same events, in the same order.
   path = sorted(glob.glob(f"{DATASET}/gammas/*.hdf5"))[0]
   with h5py.File(path, "r") as f:
       alpha = f["r0alpha/event/telescope/tel_001"]["waveform"][:256]                 # (256, 432, 82) uint8: FADC output of the 432 patches
       energy = f["simulation/event/subarray/shower"]["true_energy"][:256]           # (256,) TeV
       n_pe = f["simulation/event/telescope/images/tel_001"]["true_image"][:256]     # (256, 432) true p.e. per patch, without NSB

   # 2. The trigger stages, per patch and per sample.
   beta = np.stack([DigiCam.cluster_7_matrix.dot(a.astype(np.int64)) for a in alpha])          # (256, 432, 82) patch7 sums         (r0beta)
   gamma = np.stack([np.rint(tdscan.scores(a) * 128).astype(np.int16) for a in alpha])     # (256, 432, 82) TDSCAN score x 128  (r0gamma)

   # 3. The decisions, and the first sample at which the TDSCAN fires.
   patch7_fired = (beta >= PATCH7_THRESHOLD).any(axis=(1, 2))      # (256,)
   fires_at = (gamma > TDSCAN_THRESHOLD).any(axis=1)                # (256, 82): some patch above the threshold
   tdscan_fired = fires_at.any(axis=1)                              # (256,)
   t_trig = fires_at.argmax(axis=1)                                 # first sample that fires (0 when none: use tdscan_fired)

   # 4. A window of 16 samples starting 4 before the trigger, for the events that fired.
   start = np.clip(t_trig - 4, 0, 82 - 16)
   windows = np.array([a[:, s:s + 16] for a, s in zip(alpha, start)])[tdscan_fired]   # (n fired, 432, 16)

Good to know:

* The event type is the folder (``gammas/``, ``protons/``, ``muons/``, ``nsb_triggerless/``). An NSB file has a shower table and a true image too, filled with
  placeholders (energy 0.0001 TeV, negative ``true_image``): do not read them as a shower.
* The thresholds were set on whole 82-sample windows. On a shorter window, the same threshold gives a lower rate.
* ``tdscan.scores(a)`` is the score in threshold units (``gamma / 128``, threshold ``1037 / 128``); ``score_quantizer(a, tdscan.edges)`` of ``sst1mpipe.trigger.emulator``
  the input codes. ``score x 128`` is exact for weights in multiples of 1/128 (as the FPGA); for other weights use the score.
* sst1mpipe's TDSCAN has one radius (the 6 neighbours) and one weight per ring; ``eps_t`` can change. Other radii, one weight per cell (``share_neighbors=False``) or no
  input quantizer: use the Keras chain below. Do not use its fixed-point mode with ``sst1mpipe_trigger_emulator_data.json``: those formats are not the deployed firmware.

*Checked on dataset_hdf5_v1 (2026-12-03):* ``beta`` and ``gamma`` (then computed by triggerkit's former numpy TDSCAN, which sst1mpipe's equals exactly: checked on 2 000 real events, 2026-12-07) are identical to the Keras chains of the package (TensorFlow backend) and to ``--stages`` on all 432 x 82 values of
512 events. On 20 000 windows of ``nsb_triggerless/test``, the TDSCAN fires on 341 (52 kHz) and patch7 on 307 (47 kHz), against 49.9 and 48.2 kHz in the statistics
scripts: within the statistical error.

The same with the Keras chains
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The chains of the package give exactly the same numbers. Use them for large volumes (they run on the GPU) or to keep a stage inside a Keras model (to train it,
or to put it in front of a network). A chain is built from files, which only give it the camera geometry and the number of samples; cut its model at the stage
to get the values before the maximum and the threshold. Continuing the snippet above:

.. code-block:: python

   import sys

   import keras
   from triggerkit.TriggerChain import TriggerChain

   sys.path.insert(0, "ll-ml-triggerkit/examples")   # tdscan_chain.py is an example script, not part of the package
   import tdscan_chain

   files = sorted(glob.glob(f"{DATASET}/gammas/*.hdf5"))[:1]
   nsb = glob.glob(f"{DATASET}/nsb_triggerless/test/*.hdf5")

   # The TDSCAN chain with the configuration above, and its model cut after the TDSCAN.
   chain, tdscan, threshold = tdscan_chain.build_chain(
       files, nsb,
       edges_range=EDGES_RANGE, edges_num_bit=EDGES_BITS,    # the same 15 edges as EDGES
       ring_weights=RING_WEIGHTS,
       tau=TDSCAN_THRESHOLD / 128,                           # the threshold of chain.model, in score units
   )
   tdscan_model = keras.Model(chain.model.input, tdscan.output)

   # A patch7 chain, and its model cut after the sums.
   patch7 = TriggerChain(files, simtel_nsb_path=nsb)
   sums = patch7.add_stage("digital_sum", mode="patch7")
   patch7.compile_chain()
   patch7_model = keras.Model(patch7.model.input, sums.output)

   x = alpha.astype(np.uint16)                                       # the chains take uint16
   score = tdscan_model.predict(x, batch_size=256, verbose=0)[..., 0]
   gamma = np.rint(score * 128).astype(np.int16)                     # (256, 432, 82), as above
   beta = patch7_model.predict(x, batch_size=256, verbose=0)[..., 0].astype(np.int64)

   fired = chain.model.predict(x, verbose=0)[:, 0] > 0.5            # the whole chain: max over camera and samples, then the threshold

Steps 3 and 4 of the snippet above then apply unchanged. ``build_chain`` takes the other knobs of the TDSCAN too (``eps_xy``, ``eps_t``, ``share_neighbors``, ``neighbor_reduce``,
``edges_func`` for edges that are not evenly spaced, ``edges_func=None`` for no input quantizer): see ``examples/tdscan_chain.py``.

*Checked on dataset_hdf5_v1 (2026-12-03), the two blocks as written:* ``beta``, ``gamma`` and ``fired`` of the chains (TensorFlow backend, written with ``tf.keras.Model`` then) are identical to the numpy ones, with the
deployed configuration (which also equals the defaults of sst1mpipe's ``TriggerTDSCANEmulator``) and with a changed one (edges 20 ... 132, weight of the neighbours at t+1 2^-3). On
20 000 NSB windows, the two stages take 4.5 s on the GPU against 61 s in numpy on the CPU.
