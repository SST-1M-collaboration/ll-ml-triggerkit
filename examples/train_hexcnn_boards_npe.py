"""Train a per-board hex CNN on real noise: one decision per FPGA board, a range of n_pe, protons rejected, muons caught.

WARNING: NOT VALIDATED YET: do not use RealNoise for now. The merge of simulated showers on real noise, its alignment and the efficiencies it gives are still being tested; train and evaluate on the simulated NSB (for example nsb_triggerless of dataset_hdf5_v1) instead. For the same per-board recipe on the simulated NSB, see train_boards_triggerless.py.

The recipe of ``docs/boards.rst`` as a script that runs. "Per board" means three things: the camera is split between the 3 FPGA boards (B1X, B2X, B3X); ONE network with shared weights
reads the three of them; and a shower is counted PER BOARD, on the patches the board owns. The data is simulated showers merged on the fly with real night-sky noise: nothing is written.

Run it::

    python examples/train_hexcnn_boards_npe.py "gammas/*.hdf5" "protons/*.hdf5" "muons/*.hdf5" "noise/*.hdf5" --output my_run

The four arguments are file patterns (quote them: the script expands them), of files made with::

    triggerkit-convert --to-process-file gamma_200000.simtel.gz --output-hdf5-file gammas/gamma_200000.hdf5 --true-signal      # same for protons and muons
    triggerkit-convert --to-process-file SST1M2_20261114_0050.fits.fz --output-hdf5-file noise/noise_0050.hdf5 --waveform r0 --no-emulated --pedestal-only

* Simulations: ordinary sim_telarray files (with their NSB), converted WITH ``--true-signal``: the noise-free signal of each shower is what is added to the real noise.
  Other cases of data are below ("Your data").
* Noise: the pedestal events of OBSERVATION files, not of a dark run (the camera closed: noise, but not the night sky). At least 5 files: the noise files are split between training and
  validation like the gamma files, and with fewer there is no validation file.
* Needs the ``hexcnn`` extra (``pip install '.[hexcnn]'``): the hexagonal convolutions are those of keras_hexagdly.

Options: ``--model`` ``float`` (default) or ``hgq2``, ``--output`` the folder of the results (default ``trained_boards``), ``--epochs`` (30), ``--max-samples`` the events read per type to train on, a quarter of it to validate
(50000), ``--proton-weight`` what a proton weighs as a negative: 1 as much as a NSB event, 0 read but not learned from (1).

Your data: what to change in ``make_dataset``
---------------------------------------------
The script does ONE case: showers with their own noise, real noise, a model that runs alone. For the others, two choices, independent of each other. Details: ``docs/boards.rst``, ``docs/real_noise.rst``.

1. WHERE THE SIGNAL OF THE SHOWERS COMES FROM (``RealNoise(..., signal=...)``). Merge order: the shower is added to a real pedestal event first, the window is cut after.

   * Ordinary simulation, with its NSB and electronic noise: convert with ``--true-signal``, ``signal="true-signal"`` (what the script does).
   * Simulation WITHOUT any noise: convert with ``--waveform r0`` (no ``--true-signal``), ``signal="r0"``. Nothing else changes.

2. WHERE THE WINDOW OF ``T`` SAMPLES IS PUT, which depends on what the model will follow in the real trigger.

   * The model runs ALONE (every event is seen). The window is the same samples for everybody and the peak of the shower is put at ``TARGET_SAMPLE``: ``window=Fixed(TARGET_SAMPLE - T // 2, T)``
     (what the script does). ``RealNoise(..., max_shift=N)`` moves the peak at random by up to N samples.
   * The model runs AFTER the TDSCAN (a cascade: it only sees what the TDSCAN fired on, and its window is placed on the TDSCAN trigger time, which is not at a fixed distance from the peak).
     The events are then aligned on the TDSCAN, after the merge::

         chain = <the TDSCAN, built as TriggerChain(gamma_files, simtel_nsb_path=noise_files, num_samples=50 - T, datacube_samples=50)>
         TriggerDataset(sim, window=Window(T, 8), align_with=chain, observe=Fixed(8, 50 - T), nsb_roll=False, ...)

     ``Window(T, 8)`` is ``T`` samples starting 8 before the trigger (``from triggerkit.alignment import Window``). The real data have only 50 samples: ``observe`` says where the TDSCAN may
     fire, and it must be so that the window never leaves the 50. With ``T = 16``, ``Fixed(8, 34)``: it fires on samples 8 to 41, the window starts at 0 to 33 and the trigger is always at position 8.
     A shower that would trigger in the first 8 or the last 8 samples is not fired on. ``build_chain(..., num_samples=34, datacube_samples=50)`` of ``examples/tdscan_chain.py`` makes the deployed
     TDSCAN for that case.

     With ``observe=Full()`` the aligner REFUSES the window (``needs samples -8..56``), and ``Window(T, 8, clamp=True)`` does not get round it: ``clamp`` would move a window that leaves the data
     back inside it (a trigger at sample 3 would get [0, 16) with the trigger at position 3, one at sample 48 [34, 50) with the trigger at position 14), so the trigger would not be at the same place
     for the events at the edges and the model would learn a time structure the real trigger never gives it. Restrict ``observe``, as above: the error message says how.

     The TDSCAN also filters the NOISE: only the pedestal events it fires on
     remain. Checked on 6 observation files of 2026-11-14 (3977 events read, the TDSCAN of the statistics files: score quantizer 16..128, register 1037 = 50 kHz on the simulated NSB):
     0.05 % of the noise passes (2 events) and 75 % of the 50-200 p.e. gammas, far fewer negatives than the 1 % of the simulated NSB. Lower the TDSCAN threshold, or the model has almost no
     noise to learn from (register 887 gives 1 %). Not trained.
   * With SIMULATED noise instead of real noise: ``Simulation(nsb="nsb/*.hdf5")`` for a triggerless NSB (``Fixed`` or ``Full`` window, as the first case), or
     ``NsbSet("nsb/tdscan50k/*.hdf5", align="given", at=22, n_simulated=N)`` for a NSB the TDSCAN already fired on (``Window`` + ``align_with``, ``n_simulated`` is not in the files). Not run here.

What it writes in ``--output``
------------------------------
* ``best.keras``: the model of the epoch with the best validation AUC in the n_pe window, saved as soon as that epoch ends, so a stopped run keeps it; ``last.keras``: the model after the last epoch.
* ``history.csv``: one line per epoch, with the losses and the values of ``ExactMetrics`` (``val_exact_zone_auc``, ...).
* In the log, every epoch, two lines::

    EXACT epoch=3 train_auc=... train_eff1=... val_auc=... val_eff1=... train_zone_auc=... train_zone_eff1=... val_zone_auc=... val_zone_eff1=... train_n=... val_n=...
    PARTICLES epoch=3 cut=... nsb=0.0100 gamma=... proton=... muon=...

  ``EXACT``: the exact AUC (not Keras' binned one) and ``eff1``, the efficiency at the cut that keeps 1 % of the NSB, on the first 300 batches of each split. The positives are the gammas and the
  muons, the negatives the NSB; the protons are left out, so that the cut and the AUC are those of the showers to catch against the noise alone. ``zone``: the positives are only the showers that
  have at least one board with ``N_LOW`` to ``N_HIGH`` p.e. on its own patches, the ones the loss pushes up; the other values count every shower, including those of too few p.e. to be
  reconstructed, which is why they are lower. ``PARTICLES``: with that same cut (set on the NSB of the validation, 1 %), the fraction of the validation gammas, protons and muons above it:
  this is where a proton that passes shows. Both read the ``trigger`` output, the best board of the event.

Loading a saved model
---------------------
``best.keras`` and ``last.keras`` hold the loss of the training, a function of this script that Keras cannot find again: load them without it, after importing what registers the layers::

    from triggerkit.models import load_model        # imports what registers the layers (the hexagonal ones, FoldCells / UnfoldCells of the hgq2 model, ...)
    model = load_model("my_run/best.keras", compile=False)
    outputs = model.predict(waveforms)          # waveforms (B, 432, 16): the FADC output of the 16 samples around the peak; gives {"board_logits": (B, 3), "trigger": (B, 1)}

For the statistics of the model (``compute_statistics``) the three board logits must be made an event model first: see ``docs/statistics_examples.rst``.

How to build a script like this one
-----------------------------------
A training script of this kind has five parts, and what matters is the CONTRACT between them: what each one hands to the next. In the order they are written:

1. The dataset (``make_dataset``). ``Simulation`` names the files of every type; its ``nsb`` is a ``RealNoise``, which adds the noise-free signal of every shower (files made with
   ``--true-signal``) to the raw pixels of a real pedestal event and runs the FADC again: gammas, protons and muons go through the same merge, so the model cannot tell the classes apart
   by their noise. ``TriggerDataset`` turns it into batches. Its arguments say what the labels are: ``split="board"`` (one label per board, the n_pe of a shower summed over the patches the
   board OWNS); ``npe_weighting`` (a window of n_pe: ``features["npe_channels"]`` ``(B, 3, 4)``, per board ``[label, positive weight, negative weight, in zone]``); ``negative_weights`` and
   ``positive_types`` (the protons are negatives, the muons positives); ``split_nsb`` (noise files split between training and validation, so that a validation shower never sits on a noise
   event the training has seen); ``gamma_rotations`` (a training shower is turned by 0, 120 or 240 degrees, exact symmetries of the camera). ``window`` cuts ``T`` samples of the 50 around the
   peak, which every shower has at ``TARGET_SAMPLE``. ``train_val_datasets()`` gives the two loaders (numpy batches); each yields ``(features, label)``.

2. The packers (``pack``, ``pack_eval``, ``pack_particles``). A dataset yields every feature; Keras wants ``(input, targets)``. A packer is a small numpy map from one to the other, and the
   same dataset is mapped three times because three consumers read it differently: ``pack`` for the loss (``[target, weight]`` per board, from ``bce_target_and_weight``), ``pack_eval`` for
   ``ExactMetrics`` (the hard label and "in zone", per EVENT, protons left out), ``pack_particles`` for ``ParticleRates`` (the type of every event). The keys of the target dicts are the NAMES of
   model outputs.

3. The model (``make_model``). One rule: the input is called ``waveform`` and has the shape ``(432, T)``; the outputs carry the names the packers use. ``ScatterToBoards`` puts the camera on the
   three board grids and folds the boards into the batch axis, so that every layer after it is applied to the three boards with the same weights; ``UnfoldBoards`` brings the boards back to
   the event axis, ``BoardMax`` takes the best one. ``board_logits`` ``(B, 3)`` is what the loss reads, ``trigger`` ``(B, 1)`` what the metrics read.

4. The loss (``weighted_bce``). A function of ``(y_true, y_pred)`` with ``y_true`` of the shape the packer built, ``(B, 3, 2)`` = ``[target, weight]``: a board of weight 0 counts for nothing, which is
   how the outside of the n_pe window is ignored. It is given per OUTPUT name in ``compile(loss={...})``; an output with no loss (``trigger``) is only computed.

5. The callbacks and ``fit``. ``ExactMetrics`` (exact AUC and efficiency at the cut that keeps 1 % of the NSB, put in the logs as ``val_exact_...``) and ``ParticleRates`` (the fraction of gammas,
   protons and muons above that cut) are given the datasets they read. ``ModelCheckpoint`` comes AFTER ``ExactMetrics``: it reads the value ``ExactMetrics`` has just put in the logs, and with
   ``save_best_only`` a stopped run keeps its best epoch.

To adapt it: the window is ``N_LOW`` / ``N_HIGH``; the samples the model takes are ``T`` and ``TARGET_SAMPLE``; a model of your own replaces ``make_model`` as long as it honours point 3.

The same model, quantized with HGQ2 (``--model hgq2``)
------------------------------------------------------
The network put on the FPGA is the same one with every number a fixed-point value of a LEARNED width. ``make_hgq2_model`` is ``make_model`` rewritten layer by layer, and its docstring lists
the correspondences (``Conv3D`` -> ``QConv1D``, ``hgly.Conv2d`` -> ``hgly.QConv2d``, ``Dense`` -> ``QDense``, ...). To quantize another model the recipe is:

* give every layer the quantizer of its INPUT (``iq_conf``) and of its weights and biases (``kq_conf``, ``bq_conf``); the first layer's input quantizer is the FADC (unsigned 8 bit, not trainable);
* put a ``Quantizer`` on the output the FPGA gives (``board_logits``);
* keep ONE learned width per tensor for the activations (``homogeneous_axis``): a width per channel on the input of ``dense_out`` is something hls4ml's streaming mode (``io_stream``) cannot build
  (met on earlier models), and one width per tensor is the simplest rule that never meets it;
* name the layers, the export finds them by name;
* add the size to the loss: HGQ2 computes the EBOPs (bit operations) of the network, and ``beta * EBOPs`` is added to the loss. ``FreeEBOPs`` logs them, ``BetaPID`` moves ``beta`` until the network
  reaches ``TARGET_EBOPS``, so that the size is a setting and not a result. The widths shrink where the loss does not need them.
* ``share_neighbors`` (``SHARE_NEIGHBORS``) shares the weights of the neighbours of a cell in the hexagonal convolutions: far fewer products on the FPGA for a less general filter.

What to watch. The log and ``history.csv`` get two more columns, ``ebops`` and ``beta``. At the start the widths are large (roughly 10 M EBOPs at epoch 1) and the network behaves almost like the
float one; ``BetaPID`` waits ``warmup=4`` epochs, then raises ``beta`` until ``ebops`` falls to ``TARGET_EBOPS``, and the AUC drops as the bits are taken away. Two consequences:

* ``best.keras`` is the epoch with the best AUC, and an early epoch can win because it is still big. Read the ``ebops`` of that epoch in ``history.csv`` before using it: a model that did not
  reach ``TARGET_EBOPS`` is not the model of that size. ``last.keras`` is at the end of the run, after the controller has settled.
* The EBOPs of the layers with ``share_neighbors`` are counted lower since keras-hexagdly 0.7.3 (one product per shared weight, as on the FPGA): the figures and targets of earlier runs do not compare
  with the present ones. A ``"ring"`` model of 2.5 M then is one of about 1.1 M now.
* If ``ebops`` does not come down, ``beta`` is stuck at its bounds (``min_beta`` / ``max_beta`` of the callback): widen them or lower the target.

Needs the ``qat`` extra.

From the saved model to the FPGA
--------------------------------
``best.keras`` is a Keras model with the three boards in it. What goes on a board is the core of ONE board, from the temporal convolution to the logit. ``examples/export_hls_boards.py``
extracts it, rewrites the part hls4ml has no layer for (the per-cell time convolution, a linear block, as 1x1 convolutions with the same quantizers), checks at every step that the logit
is identical to the trained model's, generates the hls4ml project and, with ``--synth``, runs the Vitis HLS synthesis, which gives the latency and an ESTIMATE of the LUT, FF, DSP and BRAM.
That estimate is made before placement and was about three times above what Vivado found after routing for this model: use it to compare variants, and route the core to quote a figure. The
docstring of that script explains each step and the choices behind it.

Cost, and what this is not
--------------------------
* Memory: the pool of noise events stays in memory; with the 6 noise files of a night (2.7 GB on disk) the process takes about 8 to 9 GB. The model is cheap (a training step of the model alone
  takes about 2 ms on a GPU, measured with random data): what costs is reading and merging the events, so the speed depends on the disk and the processors more than on the GPU.
* The quantized network is of the shape written in ``make_hgq2_model`` (8 filters, kernels 5 and 3, 16 and 32 channels): the export reads those numbers, so another architecture needs both edited.
* The float model has no quantization and no sharing: it shows how to train; the model for the boards is the HGQ2 one.
* Every shower peaks on the same sample, so the efficiencies are those of a window that is always on the peak.
* The gammas of a statistics set are not excluded: take the files you train on and the files you measure on from two lists.
"""
import argparse
import glob
import os
import sys

import keras_hexagdly as hgly
import keras
import numpy as np
from keras import ops

from triggerkit.cascade import Fixed
from triggerkit.data import RealNoise, Simulation, TriggerDataset
from triggerkit.data.simulation import PARTICLES
from triggerkit.models import BoardMax, GlobalHexMean, ScatterToBoards, TimeMean, UnfoldBoards
from triggerkit.models.boards import patch_geometry
from triggerkit.training import NpeWeighting, ParticleRates, bce_target_and_weight
from triggerkit.training.exact_metrics import ExactMetrics

# --- What the training is about (edit here) -----------------------------------
N_LOW, N_HIGH = 50.0, 200.0                     # p.e. on the OWN patches of a board, for the board to be a target
TARGET_SAMPLE = 25                              # the sample of the 50 real ones where the peak of every shower lands
T = 16                                          # samples the model takes
WINDOW = Fixed(TARGET_SAMPLE - T // 2, T)       # samples 17..32, the peak in the middle
N_PATCHES, N_BOARDS = 432, 3
BATCH_SIZE = 64
PERCENT_VALIDATION = 0.2
SEED = 1337
SHARE_NEIGHBORS = "ring"                      # --model hgq2: weights shared between the neighbours of a cell: "ring", "sym", "diag" or False
TARGET_EBOPS = 1.1e6                            # --model hgq2: size the quantized network is driven to (EBOPs, bit operations of one board; keras-hexagdly >= 0.7.3, 2.5e6 before)


def in_window(n_pe):
    """1 for N_LOW <= n_pe <= N_HIGH, else 0: the ``shape`` of the ``NpeWeighting``. ``n_pe`` is ``(B, 3)`` here, one value per board."""
    return ops.cast(ops.logical_and(n_pe >= N_LOW, n_pe <= N_HIGH), "float32")


def make_dataset(gammas, protons, muons, noise, max_samples, proton_weight):
    sim = Simulation(gamma=gammas, proton=protons, muon=muons,
                     nsb=RealNoise(noise, simulated_charge_drop=0.950, signal="true-signal", target_sample=TARGET_SAMPLE, seed=SEED))
    weighting = NpeWeighting(N_LOW, N_HIGH, shape=in_window, below="ignore", n_cut=N_LOW, n_max=N_HIGH)
    caps = {f"max_{kind}_samples_{split}": max_samples if split == "train" else max_samples // 4
            for kind in ("gamma", "nsb", "extra") for split in ("train", "val")}
    return TriggerDataset(
        sim, batch_size=BATCH_SIZE, tel_id_only=1, percent_validation=PERCENT_VALIDATION, seed=SEED,
        split="board",                                          # n_pe per board, on its own patches; adds "true_image" to the targets
        train_on=("gamma", "nsb", "proton", "muon"), negative_weights={"proton": proton_weight}, positive_types=("muon",),
        npe_weighting=weighting,                                # features["npe_channels"]: (B, 3, 4)
        split_nsb=True, window=WINDOW, nsb_roll=False, gamma_rotations=(0, 120, 240), load_ram=False, **caps)


def make_hgq2_model():
    """The SAME network as ``make_model``, fully quantized with HGQ2 (``--model hgq2``): the model that goes on the FPGA boards. Needs the ``qat`` extra.

    What changes layer by layer (float -> HGQ2):

    * ``Rescaling`` goes: the input is the raw 8-bit FADC output, and its quantizer (``input_8bit``: unsigned, 8 integer bits, NOT trainable) says so.
    * ``Conv3D((5,1,1))`` + ``ReLU`` -> ``QConv1D(8, 5, strides=2, activation="relu")``; ``Conv3D((3,1,1))`` -> ``QConv1D(8, 3)``; ``TimeMean`` -> ``QAveragePooling1D(T // 2)``. The time
      convolutions are 1D here, one time series per cell, hence ``FoldCells`` / ``UnfoldCells`` (``triggerkit.models.hgq2``) around them.
    * ``hgly.Conv2d`` -> ``hgly.QConv2d``; the ``ReLU`` becomes ``activation="relu"``. ``kernel_size=1`` is one ring of neighbours (the cell and its 6 neighbours, 7 taps).
      ``share_neighbors`` (``SHARE_NEIGHBORS``) is no longer ``False``: ``"ring"`` gives one weight to the centre and one to the whole ring (2 weights per pair of channels instead of 7), ``"sym"``
      and ``"diag"`` tie the cells in pairs (4), ``False`` shares nothing (7). Fewer weights are fewer products on the FPGA.
    * ``GlobalHexMean`` -> ``QGlobalAveragePooling2D``; ``Dense`` -> ``QDense``.
    * Every layer takes two more arguments, the quantizers: ``iq_conf`` quantizes its INPUT (``act(...)``: one learned width per tensor, a floor on the integer bits, a range for the fractional
      ones) and ``kq_conf`` / ``bq_conf`` its weights and biases (``kbi``: signed, starting at 8 bits, the width is learned per weight). The last ``Quantizer`` fixes the output of the board.
    * The training adds ``beta * EBOPs`` to the loss: see ``TARGET_EBOPS`` and the ``BetaPID`` callback in ``main``.

    Outputs, as the float model: ``board_logits`` ``(B, 3)`` (quantized: it is what the FPGA computes) and ``trigger`` ``(B, 1)`` (a plain maximum, for the metrics; not on the FPGA).
    The layers are named (``temporal_0``, ``temporal_1``, ``time_mean``, ``spatial_shared``, ``spatial_trigger``, ``global_mean``, ``dense_out``): the export finds them by name.
    """
    from hgq.constraints import MinMax
    from hgq.layers import QAveragePooling1D, QConv1D, QDense, QGlobalAveragePooling2D
    from hgq.quantizer import Quantizer, QuantizerConfig
    from triggerkit.models.hgq2 import FoldCells, UnfoldCells

    def act(ints, fracs, signed=0, axes=(0, 1, 2, 3)):
        """Quantizer of an activation: ONE learned width per tensor (``homogeneous_axis``), never below ``ints`` integer bits and 3 fractional bits."""
        ints = max(ints, 5)
        return QuantizerConfig("kif", "datalane", k0=signed, i0=ints, f0=max(fracs, 3), overflow_mode="SAT", round_mode="RND",
                               ic=MinMax(ints, 12), fc=MinMax(3, 10), homogeneous_axis=axes)

    input_8bit = QuantizerConfig("kif", "datalane", k0=0, i0=8, f0=0, overflow_mode="SAT", round_mode="RND", homogeneous_axis=(0, 1, 2), trainable=False)
    weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2)
    w = dict(kq_conf=weights, bq_conf=weights)

    waveform = keras.Input((N_PATCHES, T), name="waveform")                                 # the 8-bit ADC counts as they are
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)            # (3B, T, 19, 14, 1)
    H, W = x.shape[2], x.shape[3]
    x = FoldCells()(keras.layers.Reshape((T, H * W, 1))(x))                                 # (3B * 266, T, 1): one time series per cell
    x = QConv1D(8, 5, strides=2, padding="same", activation="relu", name="temporal_0", iq_conf=input_8bit, **w)(x)
    x = QConv1D(8, 3, padding="same", name="temporal_1", iq_conf=act(8, 4, axes=(0, 1, 2)), **w)(x)
    x = QAveragePooling1D(T // 2, name="time_mean", iq_conf=act(9, 4, signed=1, axes=(0, 1, 2)))(x)
    x = keras.layers.Reshape((H, W, 8))(UnfoldCells(H * W)(keras.layers.Reshape((8,))(x)))  # (3B, 19, 14, 8)
    x = hgly.QConv2d(16, kernel_size=1, strides=1, use_bias=True, share_neighbors=SHARE_NEIGHBORS, activation="relu",
                     name="spatial_shared", iq_conf=act(6, 4, signed=1), **w)(x)
    x = hgly.QConv2d(32, kernel_size=1, strides=2, use_bias=True, share_neighbors=SHARE_NEIGHBORS, activation="relu",
                     name="spatial_trigger", iq_conf=act(7, 4), **w)(x)
    x = QGlobalAveragePooling2D(name="global_mean", iq_conf=act(10, 4))(x)                  # (3B, 32)
    x = UnfoldBoards(N_BOARDS)(x)                                                           # (B, 3, 32)
    x = QDense(1, name="dense_out", iq_conf=act(9, 4, axes=(0, 1, 2)), **w)(x)              # (B, 3, 1): the same weights for the three boards
    board = Quantizer(act(8, 4, signed=1, axes=(0,)), name="board_logits")(keras.layers.Reshape((N_BOARDS,))(x))
    trigger = keras.layers.Reshape((1,), name="trigger")(BoardMax()(board))                 # the event fires if ANY board does
    return keras.Model(waveform, {"board_logits": board, "trigger": trigger})


def make_model():
    """The float network (``--model float``, the default): 432 patches x T samples -> one logit per board (``board_logits``, (B, 3)) and the best of them (``trigger``, (B, 1)).

    Plain Keras layers, ``hgly.Conv2d`` for the hexagonal neighbourhoods, no quantization, no sharing: ``share_neighbors=False``. ``make_hgq2_model`` is the same network quantized.
    """
    waveform = keras.Input((N_PATCHES, T), name="waveform")
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveform)            # (3B, T, 19, 14, 1): the boards are in the batch axis
    x = keras.layers.Rescaling(1.0 / 32.0)(x)
    x = keras.layers.Conv3D(8, (5, 1, 1), strides=(2, 1, 1), padding="same")(x)             # along the time of every cell
    x = keras.layers.ReLU()(x)
    x = keras.layers.Conv3D(8, (3, 1, 1), padding="same")(x)
    x = keras.layers.ReLU()(x)
    x = TimeMean()(x)                                                                       # (3B, 19, 14, 8)
    x = hgly.Conv2d(16, kernel_size=1, strides=1, use_bias=True, share_neighbors=False)(x)  # over the neighbours on the hexagonal grid
    x = keras.layers.ReLU()(x)
    x = hgly.Conv2d(32, kernel_size=1, strides=2, use_bias=True, share_neighbors=False)(x)
    x = keras.layers.ReLU()(x)
    x = GlobalHexMean()(x)                                                                  # (3B, 32)
    x = UnfoldBoards(N_BOARDS)(x)                                                           # (B, 3, 32)
    logit = keras.layers.Dense(1)(x)                                                        # (B, 3, 1): the same weights for the three boards
    board_logits = keras.layers.Reshape((N_BOARDS,), name="board_logits")(logit)
    trigger = BoardMax(name="trigger")(logit)                                               # (B, 1): the event fires if ANY board does
    return keras.Model(waveform, {"board_logits": board_logits, "trigger": trigger})


def weighted_bce(y_true, y_pred):
    """Binary cross-entropy on the board logits. ``y_true`` is ``(B, 3, 2)`` = ``[target, weight]`` per board; a board of weight 0 does not count."""
    target, weight = y_true[..., 0], y_true[..., 1]
    bce = ops.binary_crossentropy(target, y_pred, from_logits=True)
    return ops.divide_no_nan(ops.sum(weight * bce), ops.sum(weight))


def waveform(features):
    return features["waveform"].astype(np.float32).reshape(-1, N_PATCHES, T)             # a numpy batch


def pack(features, label):
    """What the loss reads: per board ``[target, weight]`` (``(B, 3, 2)``). The ``trigger`` output has no loss."""
    target, weight = bce_target_and_weight(features["npe_channels"])                        # (B, 3) each
    return waveform(features), {"board_logits": np.stack([target, weight], axis=-1)}


def pack_eval(features, label):
    """What ``ExactMetrics`` reads, per EVENT: the hard label (gamma or muon) and "at least one board is in the n_pe window". The protons are left out (the cut is set on the NSB alone)."""
    channels = features["npe_channels"]                                                     # (B, 3, 4)
    keep = features["particle"] != PARTICLES["proton"]
    targets = {"trigger": channels[..., 0].max(axis=1)[:, None],
               "in_zone": channels[..., 3].max(axis=1)[:, None]}
    return waveform(features)[keep], {name: value[keep] for name, value in targets.items()}


def pack_particles(features, label):
    """What ``ParticleRates`` reads: the type of every event."""
    return waveform(features), {"particle": features["particle"]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Quote the file patterns. The full description is in the docstring of the script and in docs/boards.rst.")
    for name in ("gammas", "protons", "muons", "noise"):
        parser.add_argument(name, metavar=f"{name.upper()}_GLOB", help=f"pattern of the {name} files (converted with triggerkit-convert)")
    parser.add_argument("--output", default="trained_boards", help="folder of the results (default: trained_boards)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model", choices=("float", "hgq2"), default="float", help="float: the plain network; hgq2: the same network fully quantized, to put on the FPGA (needs the qat extra)")
    parser.add_argument("--max-samples", type=int, default=50_000, help="events read per type to train on, a quarter of it to validate (default: 50000)")
    parser.add_argument("--proton-weight", type=float, default=1.0, help="weight of a proton as a negative: 0 reads it without learning from it (default: 1)")
    return parser.parse_args()


def main():
    args = parse_args()
    files = {name: sorted(glob.glob(getattr(args, name))) for name in ("gammas", "protons", "muons", "noise")}
    for name, found in files.items():
        if not found:
            sys.exit(f"no {name} file matches {getattr(args, name)!r}")
    print("files: " + ", ".join(f"{len(found)} {name}" for name, found in files.items()), flush=True)
    os.makedirs(args.output, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    dataset = make_dataset(files["gammas"], files["protons"], files["muons"], files["noise"], args.max_samples, args.proton_weight)
    raw_train, raw_val = dataset.train_val_datasets()                       # numpy batches (keras.utils.PyDataset), under any Keras backend
    train_ds, val_ds = (d.map(pack) for d in (raw_train, raw_val))
    eval_train, eval_val = (d.map(pack_eval) for d in (raw_train, raw_val))
    particles_val = raw_val.map(pack_particles)

    quantized = args.model == "hgq2"
    model = make_hgq2_model() if quantized else make_model()
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"board_logits": weighted_bce})
    callbacks = []
    if quantized:       # HGQ2 adds beta * EBOPs to the loss; the PID moves beta until the network has TARGET_EBOPS
        from hgq.utils.sugar import BetaPID, FreeEBOPs
        callbacks += [FreeEBOPs(), BetaPID(target_ebops=TARGET_EBOPS, init_beta=7e-9, p=1.0, i=0.1, warmup=4, log=True, min_beta=1e-11, max_beta=1e-7)]
    callbacks += [ExactMetrics(eval_train, eval_val, batches=300),                          # EXACT ...: exact AUC and efficiency at 1 % of the NSB, all and in the n_pe window
                 ParticleRates(particles_val, batches=100),                                 # PARTICLES ...: gammas, protons and muons above the cut that keeps 1 % of the NSB
                 # after ExactMetrics: it reads the value ExactMetrics has just put in the logs
                 keras.callbacks.ModelCheckpoint(os.path.join(args.output, "best.keras"), monitor="val_exact_zone_auc", mode="max", save_best_only=True),
                 keras.callbacks.CSVLogger(os.path.join(args.output, "history.csv"))]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    model.save(os.path.join(args.output, "last.keras"))


if __name__ == "__main__":
    main()
