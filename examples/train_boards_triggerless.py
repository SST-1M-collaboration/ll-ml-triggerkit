"""Quantized (HGQ2) per-board hex CNN, 3 boards, 16 samples (12..27), ring-shared weights, 1.2 M EBOPs, on the triggerless NSB. Edit the constants, then: python train_boards_triggerless.py

Data: the folder dataset_hdf5_v1 (gammas/, protons/, muons/, nsb_triggerless/{train,val}). Needs the `qat` extra. Explained in docs/boards.rst."""
import glob
import os
import keras
import keras_hexagdly as hgly
import numpy as np
from keras import ops
from hgq.constraints import MinMax
from hgq.layers import QAveragePooling1D, QConv1D, QDense, QGlobalAveragePooling2D
from hgq.quantizer import Quantizer, QuantizerConfig
from hgq.utils.sugar import BetaPID, FreeEBOPs
from triggerkit.cascade import Fixed
from triggerkit.data import NsbSet, Simulation, TriggerDataset
from triggerkit.data.simulation import PARTICLES
from triggerkit.models import BoardMax, ScatterToBoards, UnfoldBoards
from triggerkit.models.boards import patch_geometry
from triggerkit.models.hgq2 import FoldCells, UnfoldCells
from triggerkit.training import NpeWeighting, bce_target_and_weight
from triggerkit.training.exact_metrics import ExactMetrics

# --- Settings -------------------------------------------------------------------------------------------------------
DATASET = "/media/ssd/DATASET_SST1M/dataset_hdf5_v1"
OUTPUT = "trained_boards_triggerless"   # best.keras, last.keras and history.csv go here
EPOCHS = 50
EVENTS_PER_TYPE = 50_000                # events of each type read to train on; a quarter of it to validate
WINDOW = Fixed(12, 16)                  # samples 12..27 of the 82, the same for every event: nothing is aligned
TARGET_EBOPS = 1.2e6                    # size of the network: bit operations of one board, as keras-hexagdly >= 0.7.3 counts them (3e6 before)
SHARE = "ring"                          # weights shared between the neighbours of a cell: one for the centre, one for the ring
N_LOW, N_HIGH = 30, 60                  # p.e. on a board: weight 0 below 30, 1 above 60. Gammas and muons are positives, protons negatives
PROTON_WEIGHT = 1.0                     # a proton counts as much as a NSB window
SKIP = {"gammas": 120, "protons": 60}   # the first files of these types stay out of the training, for the statistics
SEED = 1337                             # the same seed gives the same initial weights, the same events and the same order of the events
DETERMINISTIC = False                   # True: identical runs, bit for bit (the GPU otherwise sums in a varying order), but a step is about 2.6x slower


# --- The model: one network for the three boards, one logit per board ----------------------------------------------
def act(i, f, signed=0, axes=(0, 1, 2, 3)):  # quantizer of an activation: one learned width per tensor, at least i integer and 3 fractional bits
    return QuantizerConfig("kif", "datalane", k0=signed, i0=max(i, 5), f0=max(f, 3), overflow_mode="SAT", round_mode="RND", ic=MinMax(max(i, 5), 12), fc=MinMax(3, 10), homogeneous_axis=axes)


def make_model():
    fadc = QuantizerConfig("kif", "datalane", k0=0, i0=8, f0=0, overflow_mode="SAT", round_mode="RND", homogeneous_axis=(0, 1, 2), trainable=False)  # the input: unsigned 8 bit, fixed
    weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2)                          # every weight and bias: signed, 8 bits to start, the width is learned
    w = dict(kq_conf=weights, bq_conf=weights)
    wf = keras.Input((432, 16), name="waveform")                                          # the 8-bit FADC output of the 432 patches
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=16)(wf)               # the 3 boards go into the batch axis: same weights
    H, W = x.shape[2], x.shape[3]                                                         # 19 x 14 cells per board
    x = FoldCells()(keras.layers.Reshape((16, H * W, 1))(x))                              # one time series per cell
    x = QConv1D(8, 5, strides=2, padding="same", activation="relu", name="temporal_0", iq_conf=fadc, **w)(x)
    x = QConv1D(8, 3, padding="same", name="temporal_1", iq_conf=act(8, 4, axes=(0, 1, 2)), **w)(x)
    x = QAveragePooling1D(8, name="time_mean", iq_conf=act(9, 4, signed=1, axes=(0, 1, 2)))(x)                            # the mean over time
    x = keras.layers.Reshape((H, W, 8))(UnfoldCells(H * W)(keras.layers.Reshape((8,))(x)))                               # back to the grid of a board
    x = hgly.QConv2d(16, kernel_size=1, use_bias=True, share_neighbors=SHARE, activation="relu", name="spatial_shared", iq_conf=act(6, 4, signed=1), **w)(x)
    x = hgly.QConv2d(32, kernel_size=1, strides=2, use_bias=True, share_neighbors=SHARE, activation="relu", name="spatial_trigger", iq_conf=act(7, 4), **w)(x)
    x = QGlobalAveragePooling2D(name="global_mean", iq_conf=act(10, 4))(x)
    x = QDense(1, name="dense_out", iq_conf=act(9, 4, axes=(0, 1, 2)), **w)(UnfoldBoards(3)(x))                             # one logit per board, same weights
    board = Quantizer(act(8, 4, signed=1, axes=(0,)), name="board_logits")(keras.layers.Reshape((3,))(x))                 # what the FPGA gives: (B, 3)
    return keras.Model(wf, {"board_logits": board, "trigger": keras.layers.Reshape((1,), name="trigger")(BoardMax()(board))})  # the event fires if any board does


def loss(y_true, y_pred):  # y_true = [target, weight] per board; a board of weight 0 counts for nothing
    bce = ops.binary_crossentropy(y_true[..., 0], y_pred, from_logits=True)
    return ops.divide_no_nan(ops.sum(y_true[..., 1] * bce), ops.sum(y_true[..., 1]))


# --- The data ---------------------------------------------------------------------------------------------------------
keras.utils.set_random_seed(SEED)   # first: the random operations of the data pipeline (rotations, shuffles) take their seed when they are built
if DETERMINISTIC and keras.backend.backend() == "tensorflow":      # a switch of the TensorFlow backend (the other backends have their own)
    import tensorflow as tf

    tf.config.experimental.enable_op_determinism()
files = {kind: sorted(glob.glob(f"{DATASET}/{kind}/*.hdf5"))[SKIP.get(kind, 0):] for kind in ("gammas", "protons", "muons")}   # without the first SKIP files
nsb = NsbSet(
    sorted(glob.glob(f"{DATASET}/nsb_triggerless/train/*.hdf5")),     # the NSB windows to train on (sorted: the same order on every machine)
    val=sorted(glob.glob(f"{DATASET}/nsb_triggerless/val/*.hdf5")),   # the NSB windows to validate on (nsb_triggerless/test stays for the statistics)
)
dataset = TriggerDataset(
    Simulation(gamma=files["gammas"], proton=files["protons"], muon=files["muons"], nsb=nsb),  # where each type of event comes from
    seed=SEED,                                      # which events are read and in which order
    batch_size=64,                                  # events per batch
    tel_id_only=1,                                  # the showers of telescope 1 (the one telescope of the files)
    percent_validation=0.2,                         # the last 20 % of the shower files validate (the NSB is split by NsbSet above)
    split="board",                                  # a shower is counted per board, on the patches the board owns: one label per board
    window=WINDOW,                                  # the same 16 samples (12..27) for every event: nothing is aligned
    nsb_roll=False,                                 # the NSB windows as they are (True turns their pixel index at random: more NSB, a blurred pedestal)
    gamma_rotations=(0, 120, 240),                  # each training gamma turned by 0, 120 or 240 degrees at random
    load_ram=True,                                  # read once and kept in memory: then an epoch takes seconds
    train_on=("gamma", "nsb", "proton", "muon"),    # the types the model learns from
    negative_weights={"proton": PROTON_WEIGHT},     # a proton is a negative, of this weight
    positive_types=("muon",),                       # a muon is a positive, like a gamma
    npe_weighting=NpeWeighting(N_LOW, N_HIGH, shape="ramp", below="ignore", n_cut=N_HIGH),  # weight 0 below 30 p.e., 1 above 60, a ramp between; the metrics count >= 60
    max_gamma_samples_train=EVENTS_PER_TYPE,        # gammas read to train on ...
    max_gamma_samples_val=EVENTS_PER_TYPE // 4,     # ... and to validate on
    max_nsb_samples_train=EVENTS_PER_TYPE,          # NSB windows, the same
    max_nsb_samples_val=EVENTS_PER_TYPE // 4,
    max_extra_samples_train=EVENTS_PER_TYPE,        # protons, and muons, each (there are only about 4 000 muons in all)
    max_extra_samples_val=EVENTS_PER_TYPE // 4,
)
train, val = dataset.train_val_datasets()            # numpy batches (keras.utils.PyDataset); prints a table of the files and the events of each type in each split


def pack(f, label):  # what the model trains on (numpy): the 16 samples of the 432 patches, and per board [target, weight] from the n_pe weighting
    waveform = f["waveform"].astype(np.float32).reshape(-1, 432, 16)
    return waveform, {"board_logits": np.stack(bce_target_and_weight(f["npe_channels"]), axis=-1)}


def event(f, label):  # what ExactMetrics reads, per event: gamma or muon, and "a board is in the zone". Protons are left out: the cut is set on the NSB alone
    keep, channels = f["particle"] != PARTICLES["proton"], f["npe_channels"]
    is_positive = channels[..., 0].max(axis=1)[:, None]                               # at least one board with the label 1
    in_zone = channels[..., 3].max(axis=1)[:, None]                                   # at least one board with n_pe >= N_HIGH
    return pack(f, label)[0][keep], {"trigger": is_positive[keep], "in_zone": in_zone[keep]}


# --- Training -----------------------------------------------------------------------------------------------------------
os.makedirs(OUTPUT, exist_ok=True)
model = make_model()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"board_logits": loss})
model.fit(train.map(pack), validation_data=val.map(pack), epochs=EPOCHS, verbose=2, callbacks=[
    FreeEBOPs(),                                                                                 # puts the EBOPs of the network in the logs
    BetaPID(target_ebops=TARGET_EBOPS, init_beta=7e-9, p=1.0, i=0.1, warmup=4, log=True, min_beta=1e-11, max_beta=1e-7),  # beta * EBOPs is in the loss; this sets beta
    ExactMetrics(train.map(event), val.map(event), batches=2000),                               # exact AUC and efficiency at 1 % of the NSB, all and in the zone
    keras.callbacks.ModelCheckpoint(f"{OUTPUT}/best.keras", monitor="val_exact_zone_auc", mode="max", save_best_only=True),  # read its ebops in history.csv
    keras.callbacks.CSVLogger(f"{OUTPUT}/history.csv"),                                         # one line per epoch: loss, ebops, beta, the exact metrics
])
model.save(f"{OUTPUT}/last.keras")
