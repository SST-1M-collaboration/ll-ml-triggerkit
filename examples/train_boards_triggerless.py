"""Quantized (HGQ2) per-board hex CNN, 3 boards, 16 samples (12..27), ring-shared weights, 3 M EBOPs, on the triggerless NSB. Edit the constants, then: python train_boards_triggerless.py

Data: the folder dataset_hdf5_v1 (gammas/, protons/, muons/, nsb_triggerless/{train,val}). Needs the `qat` extra. Explained in docs/boards.rst."""
import glob
import os
import keras_hexagdly as hgly
import tensorflow as tf
from tensorflow import keras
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

DATASET = "/media/ssd/DATASET_SST1M/dataset_hdf5_v1"
OUTPUT, EPOCHS, EVENTS_PER_TYPE = "trained_boards_triggerless", 50, 50_000
WINDOW = Fixed(12, 16)             # samples 12..27 of the 82, the same for every event: nothing is aligned
TARGET_EBOPS, SHARE = 3e6, "ring"  # size of the network (bit operations of one board), weights shared between the neighbours
N_LOW, N_HIGH = 30, 60             # p.e. on a board: weight 0 below 30, 1 above 60. Gammas and muons are positives, protons negatives
PROTON_WEIGHT = 1.0                # a proton counts as much as a NSB window
SKIP = {"gammas": 120, "protons": 60}  # the first files stay out of the training, for the statistics


def act(i, f, signed=0, axes=(0, 1, 2, 3)):  # quantizer of an activation: one learned width per tensor
    return QuantizerConfig("kif", "datalane", k0=signed, i0=max(i, 5), f0=max(f, 3), overflow_mode="SAT", round_mode="RND", ic=MinMax(max(i, 5), 12), fc=MinMax(3, 10), homogeneous_axis=axes)


def make_model():
    fadc = QuantizerConfig("kif", "datalane", k0=0, i0=8, f0=0, overflow_mode="SAT", round_mode="RND", homogeneous_axis=(0, 1, 2), trainable=False)
    w = dict(kq_conf=QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2), bq_conf=QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2))
    wf = keras.Input((432, 16), name="waveform")                                          # the 8-bit FADC output of the 432 patches
    x = ScatterToBoards.from_geometry(patch_geometry(), time_window=16)(wf)               # the 3 boards go into the batch axis: same weights
    H, W = x.shape[2], x.shape[3]
    x = FoldCells()(keras.layers.Reshape((16, H * W, 1))(x))                              # one time series per cell
    x = QConv1D(8, 5, strides=2, padding="same", activation="relu", name="temporal_0", iq_conf=fadc, **w)(x)
    x = QConv1D(8, 3, padding="same", name="temporal_1", iq_conf=act(8, 4, axes=(0, 1, 2)), **w)(x)
    x = QAveragePooling1D(8, name="time_mean", iq_conf=act(9, 4, signed=1, axes=(0, 1, 2)))(x)
    x = keras.layers.Reshape((H, W, 8))(UnfoldCells(H * W)(keras.layers.Reshape((8,))(x)))
    x = hgly.QConv2d(16, kernel_size=1, use_bias=True, share_neighbors=SHARE, activation="relu", name="spatial_shared", iq_conf=act(6, 4, signed=1), **w)(x)
    x = hgly.QConv2d(32, kernel_size=1, strides=2, use_bias=True, share_neighbors=SHARE, activation="relu", name="spatial_trigger", iq_conf=act(7, 4), **w)(x)
    x = QGlobalAveragePooling2D(name="global_mean", iq_conf=act(10, 4))(x)
    x = QDense(1, name="dense_out", iq_conf=act(9, 4, axes=(0, 1, 2)), **w)(UnfoldBoards(3)(x))  # one logit per board
    board = Quantizer(act(8, 4, signed=1, axes=(0,)), name="board_logits")(keras.layers.Reshape((3,))(x))
    return keras.Model(wf, {"board_logits": board, "trigger": keras.layers.Reshape((1,), name="trigger")(BoardMax()(board))})  # the event fires if any board does


def loss(y_true, y_pred):  # y_true = [target, weight] per board; a board of weight 0 counts for nothing
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true[..., 0], logits=y_pred)
    return tf.math.divide_no_nan(tf.reduce_sum(y_true[..., 1] * bce), tf.reduce_sum(y_true[..., 1]))


files = {kind: sorted(glob.glob(f"{DATASET}/{kind}/*.hdf5"))[SKIP.get(kind, 0):] for kind in ("gammas", "protons", "muons")}
nsb = NsbSet(glob.glob(f"{DATASET}/nsb_triggerless/train/*.hdf5"), val=glob.glob(f"{DATASET}/nsb_triggerless/val/*.hdf5"))  # the NSB to train on, the NSB to validate on (test: kept)
caps = {f"max_{kind}_samples_{split}": EVENTS_PER_TYPE // (1 if split == "train" else 4) for kind in ("gamma", "nsb", "extra") for split in ("train", "val")}
dataset = TriggerDataset(Simulation(gamma=files["gammas"], proton=files["protons"], muon=files["muons"], nsb=nsb), batch_size=64, tel_id_only=1, percent_validation=0.2,
                         split="board", window=WINDOW, nsb_roll=False, gamma_rotations=(0, 120, 240), load_ram=True,  # load_ram: read the events once, then an epoch takes seconds
                         train_on=("gamma", "nsb", "proton", "muon"), negative_weights={"proton": PROTON_WEIGHT}, positive_types=("muon",),
                         npe_weighting=NpeWeighting(N_LOW, N_HIGH, shape="ramp", below="ignore", n_cut=N_HIGH), **caps)
train, val = dataset.train_val_datasets()
pack = lambda f, label: (tf.reshape(tf.cast(f["waveform"], tf.float32), (-1, 432, 16)), {"board_logits": tf.stack(bce_target_and_weight(f["npe_channels"]), axis=-1)})


def event(f, label):  # what ExactMetrics reads, per event: gamma or muon, and "a board is in the zone". Protons are left out: the cut is set on the NSB alone
    keep, c = f["particle"] != PARTICLES["proton"], f["npe_channels"]
    return tf.boolean_mask(pack(f, label)[0], keep), {"trigger": tf.boolean_mask(tf.reduce_max(c[..., 0], axis=1)[:, None], keep), "in_zone": tf.boolean_mask(tf.reduce_max(c[..., 3], axis=1)[:, None], keep)}


os.makedirs(OUTPUT, exist_ok=True)
model = make_model()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"board_logits": loss})
model.fit(train.map(pack), validation_data=val.map(pack), epochs=EPOCHS, verbose=2, callbacks=[
    FreeEBOPs(), BetaPID(target_ebops=TARGET_EBOPS, init_beta=3e-9, p=1.0, i=0.1, warmup=4, log=True, min_beta=1e-11, max_beta=1e-7),  # beta * EBOPs is in the loss; the PID sets beta
    ExactMetrics(train.map(event), val.map(event), batches=2000),  # exact AUC and efficiency in the zone; all of the validation: with load_ram it is kept in file order (NSB last)
    keras.callbacks.ModelCheckpoint(f"{OUTPUT}/best.keras", monitor="val_exact_zone_auc", mode="max", save_best_only=True),             # read its ebops in history.csv
    keras.callbacks.CSVLogger(f"{OUTPUT}/history.csv")])
model.save(f"{OUTPUT}/last.keras")
