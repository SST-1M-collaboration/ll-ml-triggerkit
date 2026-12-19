"""The losses, metrics and training helpers written with ``keras.ops`` give the same numbers under every Keras backend installed, checked against numpy
references. The pairwise-AUC losses and metrics, and the NSB rate, used to EXTRACT the positives and the negatives of a batch (``boolean_mask``); they now weight
every pair of the batch with a mask (JAX cannot compile an array whose size depends on the labels): the references here are the extraction, so the two
formulations are compared. Each backend in its own process; a backend that is not installed is skipped."""
import importlib.util
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import os, tempfile
import numpy as np
import triggerkit.camera.sst1m          # before TensorFlow (sst1mpipe)
import keras                            # the backend before TensorFlow
from keras import ops
from ctapipe.instrument import CameraGeometry
from triggerkit.Helper.NSBRate import compute_trig_rate_from_pred
from triggerkit.Loss.RateConstrainedBCE import RateConstrainedBCE
from triggerkit.Metric.NSBRateHz import NSBRateHz
from triggerkit.models.hgq2 import FoldCells, UnfoldCells
from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors
from triggerkit.training import BalancedMapBCE, MapLogit, NpeWeighting, map_target, receptive_field_dilation, signal_mask
from triggerkit.training.losses import PairwiseAUCLoss, PairwiseAUCLossMulti, ReconstructionMSE, SoftOr, collapse_to_image
from triggerkit.training.metrics import PairwiseAUCMetric, PerFilterPairwiseAUCMetric, make_per_filter_auc_metrics
from triggerkit.training.npe_weighting import bce_target_and_weight, zone_labels
from triggerkit.training.weights import make_decreasing_ring_init

numpy = lambda t: np.asarray(ops.convert_to_numpy(t))
softplus = lambda v: np.logaddexp(0.0, v)
rng = np.random.default_rng(0)


def extracted_loss(y_true, y_pred, s):
    """The loss as it was written: the positives and the negatives are extracted, the mean over their pairs, summed over the columns."""
    y_pred = y_pred.reshape(len(y_true), -1).astype(np.float64)
    pos, neg = y_pred[y_true > 0.5], y_pred[y_true < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    return softplus(-s * (pos[:, None, :] - neg[None, :, :])).mean(axis=(0, 1)).sum()


def extracted_auc(y_true, y_pred):
    pos, neg = y_pred[y_true > 0.5].astype(np.float64), y_pred[y_true < 0.5].astype(np.float64)
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0).sum(axis=(0, 1)) + 0.5 * (diff == 0).sum(axis=(0, 1))), len(pos) * len(neg)


# --- the pairwise-AUC losses: mask against extraction
for trial in range(6):
    B, F = 48, 5
    labels = (rng.random(B) < (0.0, 1.0, 0.5, 0.3, 0.9, 0.5)[trial]).astype(np.float32)        # also a batch without positives, one without negatives
    scores = rng.normal(0, 3, (B, F)).astype(np.float32)
    for sharpness in (1.0, 0.25):
        np.testing.assert_allclose(float(numpy(PairwiseAUCLossMulti(sharpness)(labels, scores))), extracted_loss(labels, scores, sharpness), rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(float(numpy(PairwiseAUCLoss(sharpness)(labels[:, None], scores[:, :1]))), extracted_loss(labels, scores[:, :1], sharpness), rtol=2e-5, atol=1e-6)
boards = (rng.random((16, 3)) < 0.5).astype(np.float32)                                          # (B, boards) labels, (B, boards, F) scores: one sample per board
board_scores = rng.normal(0, 2, (16, 3, 4)).astype(np.float32)
np.testing.assert_allclose(float(numpy(PairwiseAUCLossMulti()(boards, board_scores))), extracted_loss(boards.reshape(-1), board_scores.reshape(48, 4), 1.0), rtol=2e-5)
try:
    PairwiseAUCLoss()(labels, scores[:, 0], sample_weight=np.ones(B, np.float32))
    raise SystemExit("a sample_weight was accepted")
except ValueError:
    pass

# --- the weighted loss (n_pe channels): with weights 1 / 1 it is the unweighted one; a ramp against its formula
weighting = NpeWeighting(n_low=10.0, n_high=30.0, below="negative")
n_pe = np.where(labels > 0.5, rng.uniform(0, 60, B), np.nan).astype(np.float32)
n_pe[3] = np.nan                                                                                  # a gamma whose n_pe is unknown: no weight at all
channels = numpy(weighting.channels(labels, n_pe))
gamma = labels > 0.5
w = np.clip((np.nan_to_num(n_pe, nan=0.0) - 10.0) / 20.0, 0.0, 1.0) * ~np.isnan(n_pe)
np.testing.assert_allclose(channels[:, 0], labels)
np.testing.assert_allclose(channels[:, 1], np.where(gamma, w, 0.0), rtol=1e-6)
np.testing.assert_allclose(channels[:, 2], np.where(gamma, np.where(np.isnan(n_pe), 0.0, 1.0 - w), 1.0), rtol=1e-6)
np.testing.assert_allclose(channels[:, 3], gamma & (np.nan_to_num(n_pe, nan=-1.0) >= 20.0))
pos, neg = channels[:, 1].astype(np.float64), channels[:, 2].astype(np.float64)
pair = pos[:, None] * neg[None, :] * (1.0 - np.eye(B))
expected = (pair[:, :, None] * softplus(-(scores[:, None, :].astype(np.float64) - scores[None, :, :]))).sum() / (labels.sum() * neg.sum())
np.testing.assert_allclose(float(numpy(PairwiseAUCLossMulti(weighted=True)(channels, scores))), expected, rtol=2e-5)
plain = np.stack([labels, labels, 1.0 - labels, labels], axis=-1)
np.testing.assert_allclose(float(numpy(PairwiseAUCLossMulti(weighted=True)(plain, scores))), extracted_loss(labels, scores, 1.0), rtol=2e-5)
target, weight = bce_target_and_weight(channels)
np.testing.assert_allclose(numpy(weight), pos + neg, rtol=1e-6)
np.testing.assert_allclose(numpy(target), np.divide(pos, pos + neg, out=np.zeros(B), where=(pos + neg) > 0), rtol=1e-6)
in_zone, is_nsb = zone_labels(channels)
np.testing.assert_array_equal(numpy(in_zone), channels[:, 3] > 0.5); np.testing.assert_array_equal(numpy(is_nsb), ~gamma)
step = NpeWeighting(n_low=10.0, n_high=30.0, shape="hard")
np.testing.assert_array_equal(numpy(step.weight(np.array([29.9, 30.0, np.nan], np.float32)))[:2], [0.0, 1.0])
custom = NpeWeighting(shape=lambda n: ops.where(n > 5.0, np.nan, 2.0))                               # a callable: NaN is no weight, the rest is clipped to 1
np.testing.assert_array_equal(numpy(custom.weight(np.array([1.0, 9.0], np.float32))), [1.0, 0.0])

# --- the AUC metrics: exact counts, ties as 0.5, several batches, per filter and best
ties = np.round(scores)                                                                              # integers: many ties
single, multi, best = PairwiseAUCMetric(), PerFilterPairwiseAUCMetric(F, column=2), PerFilterPairwiseAUCMetric(F)
correct, pairs = np.zeros(F), 0
for chunk in (slice(0, 20), slice(20, 48)):
    single.update_state(labels[chunk], ties[chunk, 0]); multi.update_state(labels[chunk], ties[chunk]); best.update_state(labels[chunk], ties[chunk])
    c, p = extracted_auc(labels[chunk], ties[chunk])
    correct, pairs = correct + c, pairs + p
np.testing.assert_allclose(float(numpy(single.result())), correct[0] / pairs, rtol=1e-6)
np.testing.assert_allclose(float(numpy(multi.result())), correct[2] / pairs, rtol=1e-6)
np.testing.assert_allclose(float(numpy(best.result())), correct.max() / pairs, rtol=1e-6)
np.testing.assert_array_equal(numpy(best.correct), correct)                                          # the counts themselves, not only their ratio
single.reset_state(); best.reset_state()
assert float(numpy(single.result())) == 0.0 and float(numpy(best.result())) == 0.0
zone = PairwiseAUCMetric(zone=True)
zone.update_state(channels, scores[:, 0])
c, p = extracted_auc(np.where(channels[:, 3] > 0.5, 1.0, np.where(gamma, np.nan, 0.0)), scores[:, :1])    # the gammas outside the zone are neither
np.testing.assert_allclose(float(numpy(zone.result())), c[0] / p, rtol=1e-6)
assert [m.name for m in make_per_filter_auc_metrics(3)] == ["auc_f0", "auc_f1", "auc_f2", "auc_best"]
assert PerFilterPairwiseAUCMetric.from_config(best.get_config()).n_filters == F

# --- the NSB rate: the background is weighted, not extracted
prob = rng.random(B).astype(np.float32)
for hard in (True, False):
    rate, fired, n_bg = (float(numpy(v)) for v in compute_trig_rate_from_pred(labels, prob, 2e-7, hard=hard))
    bg = prob[labels == 0]
    count = float((bg > 0.5).sum()) if hard else float(bg.sum())
    np.testing.assert_allclose([fired, n_bg], [count, len(bg)], rtol=1e-6)
    np.testing.assert_allclose(rate, count / (len(bg) + 1e-6) / 2e-7, rtol=1e-5)
rate_metric = NSBRateHz(window_size_sec=2e-7, hard=True)
rate_metric.update_state(labels[:20], prob[:20]); rate_metric.update_state(labels[20:], prob[20:])
np.testing.assert_allclose(float(numpy(rate_metric.result())), (prob[labels == 0] > 0.5).mean() / 2e-7, rtol=1e-4)
logits = np.log(prob / (1.0 - prob))
np.testing.assert_allclose(float(numpy(compute_trig_rate_from_pred(labels, logits, 2e-7, hard=False, from_logits=True)[0])), prob[labels == 0].sum() / (len(bg) + 1e-6) / 2e-7, rtol=1e-4)

# --- RateConstrainedBCE: the weighted cross-entropy plus alpha times the penalty on the relative rate
for rate_loss in ("mse", "mae", "huber"):
    loss = RateConstrainedBCE(2e-7, target_rate_hz=1e6, alpha=3.0, rate_loss=rate_loss, huber_delta=0.5, pos_weight=2.0, neg_weight=0.5)
    y, p = labels[:, None], prob[:, None]
    bce = -(y * np.log(p) + (1 - y) * np.log(1 - p)) * (y * 2.0 + (1 - y) * 0.5)
    rel = (p[y == 0].sum() / ((y == 0).sum() + 1e-6) / 2e-7) / 1e6 - 1.0
    penalty = {"mse": rel ** 2, "mae": abs(rel), "huber": 0.5 * rel ** 2 if abs(rel) <= 0.5 else 0.5 * (abs(rel) - 0.25)}[rate_loss]
    np.testing.assert_allclose(float(numpy(loss(y, p))), bce.mean() + 3.0 * penalty, rtol=1e-4)
    assert RateConstrainedBCE.from_config(loss.get_config()).rate_loss == rate_loss and abs(loss.get_config()["alpha"] - 3.0) < 1e-6
shared = keras.Variable(0.0, trainable=False, dtype="float32")
watched = RateConstrainedBCE(2e-7, target_rate_hz=1e6, alpha=shared)
base = float(numpy(watched(labels[:, None], prob[:, None])))
shared.assign(5.0)                                                                                   # the variable of the caller is read at every call
assert float(numpy(watched(labels[:, None], prob[:, None]))) > base

# --- the maps: the mask of the signal, its dilation by the window of a TDSCAN, the balanced cross-entropy
g = CameraGeometry.make_rectangular(4, 4)
geometry = CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)
tdscan = TDSCAN(getTDSCANNeighbors(1, "DigiCam", 432), eps_t=1, eps_xy=1, filters=2, input_geometry=geometry)
true_signal = np.zeros((2, 432, 12), np.float32)
true_signal[0, 100, 5], true_signal[1, 0, 0], true_signal[1, 431, 11] = 9.0, 7.0, 3.0
mask = numpy(signal_mask(true_signal, 4.0))
np.testing.assert_array_equal(mask, (true_signal > 4.0).astype(np.float32))
np.testing.assert_array_equal(numpy(signal_mask(true_signal, 4.0, reduce_time=True)), mask.max(axis=-1))
dilated = numpy(receptive_field_dilation(tdscan)(mask))
neigh = np.asarray(tdscan.neigh_idx)
reference = np.zeros_like(mask)
for b, n, t in zip(*np.nonzero(mask)):
    for m in range(432):
        if n in neigh[m]:
            reference[b, m, max(t - 1, 0):t + 2] = 1.0
np.testing.assert_array_equal(dilated, reference)
event_channels = numpy(NpeWeighting(n_low=10.0, n_high=30.0).channels(np.array([1.0, 0.0], np.float32), np.array([25.0, np.nan], np.float32)))
y_map = numpy(map_target(event_channels, dilated))
assert y_map.shape == (2, 432, 12, 2)
np.testing.assert_allclose(y_map[0, ..., 0], dilated[0]); np.testing.assert_allclose(y_map[0, ..., 1], 0.75)       # the gamma: its mask, its ramp weight
np.testing.assert_array_equal(y_map[1, ..., 0], 0.0); np.testing.assert_array_equal(y_map[1, ..., 1], 1.0)        # the NSB: every cell negative, weight 1
map_logits = rng.normal(0, 2, (2, 432, 12, 3)).astype(np.float32)
got = numpy(BalancedMapBCE()(y_map, map_logits))
bce = (np.maximum(map_logits, 0) - map_logits * y_map[..., :1] + np.log1p(np.exp(-np.abs(map_logits)))).astype(np.float64)
per_event = []
for b in range(2):
    t = y_map[b, ..., 0][..., None]
    pos = (bce[b] * t).sum(axis=(0, 1)) / t.sum() if t.sum() else np.zeros(3)
    neg = (bce[b] * (1 - t)).sum(axis=(0, 1)) / (1 - t).sum()
    per_event.append(((pos + neg) * y_map[b, 0, 0, 1]).sum())
np.testing.assert_allclose(float(got), np.mean(per_event), rtol=1e-4)
np.testing.assert_allclose(numpy(MapLogit(scale=0.5, bias=2.0)(map_logits)), 0.5 * (map_logits - 2.0), rtol=1e-6)

# --- small helpers
np.testing.assert_allclose(numpy(collapse_to_image(map_logits)), map_logits.sum(axis=2).sum(axis=-1), rtol=1e-5, atol=1e-5)
image = rng.random((2, 432)).astype(np.float32)
np.testing.assert_allclose(float(numpy(ReconstructionMSE()(image, map_logits[..., :1]))), ((image - map_logits[..., 0].sum(axis=2)) ** 2).mean(), rtol=1e-4)
a, b = rng.normal(0, 1, (4, 2)).astype(np.float32), rng.normal(0, 1, (4, 2)).astype(np.float32)
sig = lambda v: 1 / (1 + np.exp(-v))
np.testing.assert_allclose(numpy(SoftOr([0.1, -0.2], [2.0, 3.0])([a, b])), 1 - (1 - sig((a - 0.1) * 2.0)) * (1 - sig((b + 0.2) * 3.0)), rtol=1e-5)
rings = numpy(make_decreasing_ring_init()((3, 4, 1, 1, 2), "float32"))
assert rings.shape == (3, 4, 1, 1, 2) and (np.diff(rings, axis=1) < 0).all() and (rings > 0).all()   # ring 0 > ring 1 > ... > 0
cells = rng.random((2, 6, 5, 3)).astype(np.float32)                                                   # (B, T, P, C)
folded = numpy(FoldCells()(cells))
np.testing.assert_array_equal(folded, cells.transpose(0, 2, 1, 3).reshape(10, 6, 3))
np.testing.assert_array_equal(numpy(UnfoldCells(5)(folded[:, 0])), cells[:, 0])

# --- in a compiled training: the loss and the metrics on a model, a few epochs, the AUC goes up and the model is saved and loaded with them
x = rng.normal(0, 1, (256, 6)).astype(np.float32)
y = (x[:, 0] + 0.3 * rng.normal(0, 1, 256) > 0).astype(np.float32)
model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(3)])                                  # 3 "filters": 3 restarts of the same tiny model
model.compile(optimizer=keras.optimizers.Adam(0.05), loss=PairwiseAUCLossMulti(), metrics=make_per_filter_auc_metrics(3))
history = model.fit(x, y, batch_size=64, epochs=8, verbose=0).history
assert history["loss"][-1] < history["loss"][0] and history["auc_best"][-1] > 0.9, history
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "m.keras")
    model.save(path)
    loaded = keras.saving.load_model(path)
    np.testing.assert_allclose(numpy(loaded(x[:8])), numpy(model(x[:8])), rtol=1e-6, atol=1e-6)
    assert type(loaded.loss).__name__ == "PairwiseAUCLossMulti"
gate = keras.Sequential([keras.Input((6,)), keras.layers.Dense(1, activation="sigmoid")])
gate.compile(optimizer="adam", loss=RateConstrainedBCE(2e-7, target_rate_hz=1e6), metrics=[NSBRateHz(window_size_sec=2e-7, hard=True), PairwiseAUCMetric()])
out = gate.fit(x, y[:, None], batch_size=64, epochs=2, verbose=0).history
assert np.isfinite(out["loss"]).all() and np.isfinite(out["nsb_rate_hz"]).all() and 0.0 <= out["auc"][-1] <= 1.0
print("OK", keras.backend.backend())
'''


def _run(backend):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0, done.stderr[-5000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("OK ")]
    assert lines, done.stdout[-2000:]
    return lines[0].split()


@pytest.mark.parametrize("backend, module", [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")])
def test_the_losses_and_metrics_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    assert _run(backend)[1] == backend
