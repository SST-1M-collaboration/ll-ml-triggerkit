"""The trigger stages written with ``keras.ops`` (FADC, DigitalSum, TemporalMovingAverage, Shift, OrMerge, TrainableThreshold, TrainSoftMaxPool2D) and the
fixed-point arithmetic of ``Helper.Quantize`` give the same numbers under every Keras backend installed, checked against numpy (and against sst1mpipe for the
FADC), each backend in its own process. A backend that is not installed is skipped."""
import importlib.util
import os
import subprocess
import sys

import pytest

HEAD = r'''
import os, sys
import numpy as np
import triggerkit.camera.sst1m as sst1m          # before TensorFlow (sst1mpipe)
import keras                                     # the backend before TensorFlow (PyTorch imported after it aborts)
from keras import ops
if keras.backend.backend() == "jax":
    import jax
    if os.environ.get("X64", "1") == "1":
        jax.config.update("jax_enable_x64", True)
numpy = lambda t: np.asarray(ops.convert_to_numpy(t))
rng = np.random.default_rng(0)
'''

STAGES = HEAD + r'''
import astropy.units as u
from ctapipe.instrument import CameraGeometry
from sst1mpipe.trigger import TriggerEmulator
from triggerkit.models.boards import patch_geometry
from triggerkit.Stages.DigitalSum import DigitalSum
from triggerkit.Stages.FADC import FADC, FADCList
from triggerkit.Stages.MovingAverage import TemporalMovingAverage
from triggerkit.Stages.OrMerge import OrMerge
from triggerkit.Stages.Shift import Shift
from triggerkit.Stages.TrainableThreshold import TrainableThreshold, chain_fired
from triggerkit.Stages.TrainSoftMaxPool2D import TrainSoftMaxPool2D

# FADC: the trigger traces of sst1mpipe, on values that reach the clip at 4095, the clip at 0 and the clip at 255
waveform = rng.integers(0, 4096 + 600, size=(3, sst1m.N_PIXELS, 30)).astype(np.float32)
waveform[:, :, :10] = rng.integers(400, 460, size=(3, sst1m.N_PIXELS, 10))
pedestal = rng.uniform(400.0, 460.0, size=(3, sst1m.N_PIXELS)).astype(np.float32)
x, y = sst1m.pixel_positions().T
pixels = CameraGeometry(name="DigiCam", pix_id=np.arange(sst1m.N_PIXELS), pix_x=x * u.cm, pix_y=y * u.cm, pix_area=np.full(sst1m.N_PIXELS, 5.0) * u.cm ** 2, pix_type="hexagonal")
alpha = numpy(FADC(pixels, FADCList())([waveform, pedestal]))
expected = np.stack([TriggerEmulator._compute_trigger_traces(w, p) for w, p in zip(waveform, pedestal)])
assert alpha.dtype == np.int32 and np.array_equal(alpha, expected) and (expected == 0).any() and (expected == 255).any()
np.testing.assert_array_equal(numpy(FADC(pixels, FADCList())([waveform.astype(np.uint16), pedestal[0]])),                       # a uint16 waveform, one pedestal for the batch
                              np.stack([TriggerEmulator._compute_trigger_traces(w, pedestal[0]) for w in waveform.astype(np.uint16)]))

# DigitalSum (patch7): the sum over each cluster, shorter at the edge of the camera
patches = patch_geometry()
clusters = sst1m.patch7_clusters()
beta = numpy(DigitalSum(patches, [list(c) for c in clusters])(alpha.astype(np.float32)))
assert beta.shape == (3, 432, 30, 1) and min(len(c) for c in clusters) < 7
for patch in (0, 100, 431):
    np.testing.assert_array_equal(beta[:, patch, :, 0], alpha[:, clusters[patch]].sum(axis=1))
fired = numpy(DigitalSum(patches, [list(c) for c in clusters], threshold_flower=300)(alpha.astype(np.float32)))
np.testing.assert_array_equal(fired, (beta > 300).astype(np.float32))

# TemporalMovingAverage: the mean of a window around each sample, zeros outside the trace; odd and even windows, 3 and 4 dimensions
trace = rng.integers(0, 50, (2, 5, 12)).astype(np.float32)
for window in (1, 3, 4, 5):
    left = (window - 1) // 2                                              # "same": the extra sample of an even window is on the right
    padded = np.pad(trace, ((0, 0), (0, 0), (left, window - 1 - left)))
    reference = np.stack([padded[:, :, k:k + 12] for k in range(window)]).sum(axis=0) / window
    got = numpy(TemporalMovingAverage(patches, window_size=window)(trace))
    assert got.shape == trace.shape
    np.testing.assert_allclose(got, reference, rtol=1e-6, atol=1e-5, err_msg=f"window {window}")
both = numpy(TemporalMovingAverage(patches, window_size=3)(np.stack([trace, 2 * trace], axis=-1)))
np.testing.assert_allclose(both[..., 1], 2 * both[..., 0], rtol=1e-6)     # each channel on its own

# Shift, float and fixed point
values = np.array([[0.0, 1.3, 7.9, 200.0]], np.float32)
np.testing.assert_allclose(numpy(Shift(patches, value=1.5)(values)), values - 1.5)
x64 = keras.backend.backend() != "jax" or jax.config.jax_enable_x64
if x64:
    shifted = numpy(Shift(patches, value=1.5, quantize_step={"input": "UQ8.0", "shift_value": "UQ8.1", "output": "SQ9.1"})(values))
    np.testing.assert_array_equal(shifted, np.floor(values) - 1.5)

# OrMerge: 1 - prod(1 - p), clipped
a, b = np.array([[0.0, 1.0, 0.25, 1.2]], np.float32), np.array([[0.0, 0.0, 0.5, -0.3]], np.float32)
np.testing.assert_allclose(numpy(OrMerge()([a, b])), [[0.0, 1.0, 0.625, 1.0]], rtol=1e-6)

# TrainableThreshold: a sigmoid, or the hard decision with the gradient of the sigmoid
score = np.array([[1.0, 2.0, 3.0]], np.float32)
soft = TrainableThreshold(patches, init_tau=2.0, temp=0.5)
np.testing.assert_allclose(numpy(soft(score)), 1 / (1 + np.exp(-(score - 2.0) * 0.5)), rtol=1e-6)
for comparison, expected in (("gt", [[0, 0, 1]]), ("ge", [[0, 1, 1]])):
    hard = TrainableThreshold(patches, init_tau=2.0, temp=0.5, binary_output=True, comparison=comparison)
    np.testing.assert_array_equal(numpy(hard(score)), expected)
    np.testing.assert_array_equal(numpy(hard(score, training=True)), expected)
    np.testing.assert_array_equal(numpy(hard.hard_decision(score)), np.array(expected, bool))

# TrainSoftMaxPool2D: the max, a smooth max in training
volume = rng.random((2, 4, 5, 3)).astype(np.float32)
np.testing.assert_allclose(numpy(TrainSoftMaxPool2D()(volume)), volume.max(axis=(1, 2)), rtol=1e-6)
np.testing.assert_allclose(numpy(TrainSoftMaxPool2D(reduce_channels=True)(volume)), volume.max(axis=(1, 2, 3)), rtol=1e-6)
np.testing.assert_allclose(numpy(TrainSoftMaxPool2D(beta=5.0)(volume, training=True)), np.log(np.exp(5.0 * volume).sum(axis=(1, 2))) / 5.0, rtol=1e-5)

# a chain of stages in a model: FADC -> patch7 -> threshold, trained through the straight-through threshold, and what fired
wf_in, ped_in = keras.Input((sst1m.N_PIXELS, 30)), keras.Input((sst1m.N_PIXELS,))
summed = DigitalSum(patches, [list(c) for c in clusters])(ops.cast(FADC(pixels, FADCList())([wf_in, ped_in]), "float32"))
peak = TrainSoftMaxPool2D()(summed)
threshold = TrainableThreshold(patches, init_tau=400.0, temp=0.05, binary_output=True)
model = keras.Model([wf_in, ped_in], threshold(peak))
out = model([waveform, pedestal])
np.testing.assert_array_equal(chain_fired(model, out), beta.max(axis=(1, 2, 3)) > 400.0)
# the straight-through threshold in a training: hard values forward, the gradient of the sigmoid moves tau (scores next to tau: the sigmoid is not flat there)
gate = TrainableThreshold(patches, init_tau=2.0, temp=0.5, binary_output=True)
small = keras.Sequential([keras.Input((3,)), gate])
small.compile(optimizer=keras.optimizers.SGD(1.0), loss="mse")
small.fit(score, np.zeros((1, 3), np.float32), epochs=1, verbose=0)       # asked not to fire: tau goes up
assert float(numpy(gate.tau)) > 2.0
print("OK", keras.backend.backend(), int(alpha.sum()), float(beta.sum()))
'''

QUANTIZE = HEAD + r'''
from triggerkit.Helper.Quantize import (FixedPointConstraint, fixed_point_clip_int, fixed_point_from_int, fixed_point_quantize, fixed_point_rescale_int,
                                        fixed_point_to_int, ste_fixed_point)


def reference(values, signed, int_bits, frac_bits, overflow, rounding):
    """The register of ``values`` in numpy, with Python integers."""
    word = int_bits + frac_bits
    # in the precision of the values (float32 here), as the functions do: a float keeps its type through the scaling and the rounding
    values = np.asarray(values)
    scaled = values * values.dtype.type(2 ** frac_bits)
    raw = np.floor(scaled + values.dtype.type(0.5 if rounding == "AP_RND" else 0.0)).astype(np.int64)
    low, high = (-(2 ** (word - 1)), 2 ** (word - 1) - 1) if signed else (0, 2 ** word - 1)
    if overflow == "AP_SAT":
        return np.clip(raw, low, high)
    wrapped = np.mod(raw, 2 ** word)
    return np.where(wrapped > high, wrapped - 2 ** word, wrapped) if signed else wrapped


values = np.concatenate([rng.uniform(-300, 300, 400), [0.0, -0.5, 0.5, 127.996, -128.0, 255.99, 1e4, -1e4, 0.124, 0.125, -0.125]]).astype(np.float32)
for spec, signed, i, f in (("SQ8.8", True, 8, 8), ("UQ4.0", False, 4, 0), ("SQ1.7", True, 1, 7), ("UQ8.3", False, 8, 3), ("SQ11.7", True, 11, 7), ("SQ20.20", True, 20, 20)):
    for overflow in ("AP_WRAP", "AP_SAT"):
        for rounding in ("AP_TRN", "AP_RND"):
            expected = reference(values, signed, i, f, overflow, rounding)
            got = numpy(fixed_point_to_int(values, qspec=spec, overflow_mode=overflow, quantization_mode=rounding))
            assert got.dtype == np.int64, got.dtype
            np.testing.assert_array_equal(got, expected, err_msg=f"{spec} {overflow} {rounding}")
            real = numpy(fixed_point_quantize(values, qspec=spec, overflow_mode=overflow, quantization_mode=rounding))
            assert real.dtype == np.float32
            np.testing.assert_array_equal(real, (expected / 2 ** f).astype(np.float32), err_msg=f"{spec} {overflow} {rounding}")
            np.testing.assert_array_equal(numpy(fixed_point_from_int(expected, qspec=spec, overflow_mode=overflow)), (expected / 2 ** f).astype(np.float32))

# a register wider than 32 bits keeps its bits
wide = np.array([2 ** 40 + 3, -(2 ** 40) - 3, 2 ** 45], np.int64)
np.testing.assert_array_equal(numpy(fixed_point_clip_int(wide, qspec="SQ44.0", overflow_mode="AP_SAT")), [2 ** 40 + 3, -(2 ** 40) - 3, 2 ** 43 - 1])
np.testing.assert_array_equal(numpy(fixed_point_clip_int(wide, qspec="SQ42.0")), [2 ** 40 + 3, -(2 ** 40) - 3, 0])
np.testing.assert_array_equal(numpy(fixed_point_to_int(np.array([1, -2, 300]), qspec="SQ8.4", overflow_mode="AP_SAT")), [16, -32, 2047])      # integers in: float64 inside

# rescale: the most significant bits of the source register, floor (also for negative values), a shift to keep lower bits
source = np.array([1000, -1000, 32767, -32768, 255, -1], np.int64)
np.testing.assert_array_equal(numpy(fixed_point_rescale_int(source, src_qspec="SQ8.8", dst_qspec="SQ8.0")), np.floor_divide(source, 256))
np.testing.assert_array_equal(numpy(fixed_point_rescale_int(source, src_qspec="SQ8.8", dst_qspec="SQ8.0", shift=4, overflow_mode="AP_SAT")), np.clip(np.floor_divide(source, 16), -128, 127))
np.testing.assert_array_equal(numpy(fixed_point_rescale_int(source, src_qspec="SQ8.8", dst_qspec="SQ12.8")), source * 16)
np.testing.assert_array_equal(numpy(fixed_point_quantize(values, qspec=None)), values)                                           # no format: untouched

# the straight-through estimator: the quantized value forward, the gradient of the identity
constraint = FixedPointConstraint(qspec="SQ3.2", overflow_mode="AP_SAT", quantization_mode="AP_RND")
np.testing.assert_array_equal(numpy(constraint(np.array([0.3, 0.4, 9.0, -9.0], np.float32))), [0.25, 0.5, 3.75, -4.0])
weight = keras.Variable(np.array([[0.3], [0.9]], np.float32))


class Ste(keras.layers.Layer):
    def build(self, shape):
        self.w = self.add_weight(shape=(2, 1), initializer=keras.initializers.Constant([[0.3], [0.9]]))

    def call(self, x):
        return ops.matmul(x, ste_fixed_point(self.w, qspec="SQ3.2", overflow_mode="AP_SAT", quantization_mode="AP_RND"))


layer = Ste()
inputs = np.array([[1.0, 2.0]], np.float32)
np.testing.assert_allclose(numpy(layer(inputs)), [[0.25 + 2.0]])           # 0.3 -> 0.25, 0.9 -> 1.0
model = keras.Sequential([keras.Input((2,)), layer])
model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
model.fit(inputs, np.array([[0.0]], np.float32), epochs=1, verbose=0)
np.testing.assert_allclose(numpy(layer.w), [[0.3 - 0.1 * 2 * 2.25 * 1.0], [0.9 - 0.1 * 2 * 2.25 * 2.0]], rtol=1e-5, atol=1e-6)      # d(mse)/dw = 2 * error * x: the gradient passed through the rounding
print("OK", keras.backend.backend())
'''

NO_X64 = HEAD + r'''
from triggerkit.Helper.Quantize import fixed_point_quantize, parse_qspec
assert parse_qspec("SQ8.8")["word_bits"] == 16                             # the formats do not need 64 bits
try:
    fixed_point_quantize(np.array([1.0], np.float32), qspec="SQ8.8")
except RuntimeError as error:
    assert "jax_enable_x64" in str(error)
    print("OK", keras.backend.backend())
'''


def _run(backend, script, **env):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]), **env}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-5000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("OK ")]
    assert lines, done.stdout[-2000:]
    return lines[0].split()


BACKENDS = [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")]


@pytest.mark.parametrize("backend, module", BACKENDS)
def test_the_stages_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    assert _run(backend, STAGES)[1] == backend


def test_the_stages_under_jax_without_64_bits():
    """Only the fixed-point arithmetic needs 64 bits: the float stages run with JAX as it is by default."""
    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax is not installed")
    assert _run("jax", STAGES, X64="0")[1] == "jax"


@pytest.mark.parametrize("backend, module", BACKENDS)
def test_the_fixed_point_arithmetic_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    assert _run(backend, QUANTIZE)[1] == backend


def test_the_fixed_point_arithmetic_refuses_jax_in_32_bits():
    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax is not installed")
    assert _run("jax", NO_X64, X64="0")[1] == "jax"
