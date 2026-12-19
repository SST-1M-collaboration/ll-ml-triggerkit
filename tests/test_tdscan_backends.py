"""The TDSCAN layer is written with ``keras.ops``: under every Keras backend installed, the float path is its numpy reference (``call_numpy``), the integer
path is its numpy reference (``call_quantized_numpy``, explicit loops) bit for bit, for the four ring reductions (sum, max, or, msb_or), and it trains.
Each backend in its own process; a backend that is not installed is skipped. JAX runs with 64 bits (the integer registers need them)."""
import importlib.util
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import os, sys, tempfile
import numpy as np
import triggerkit.camera.sst1m          # before TensorFlow (sst1mpipe)
import keras                            # the backend before TensorFlow
from keras import ops
if keras.backend.backend() == "jax":
    import jax
    jax.config.update("jax_enable_x64", True)
from ctapipe.instrument import CameraGeometry
from triggerkit.Stages.TDSCAN import TDSCAN, PerFilterMeanRegularizer, getTDSCANNeighbors

numpy = lambda t: np.asarray(ops.convert_to_numpy(t))
N = 432
g = CameraGeometry.make_rectangular(4, 4)
geometry = CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)
rng = np.random.default_rng(0)
codes = rng.integers(0, 16, (2, N, 6)).astype(np.float32)                 # 4-bit codes
checks = 0


def layer(reduce, eps_xy=1, eps_t=1, filters=2, share=True, t=6, **kw):
    out = TDSCAN(getTDSCANNeighbors(eps_xy, "DigiCam", N), eps_t=eps_t, eps_xy=eps_xy, filters=filters, input_geometry=geometry, neighbor_reduce=reduce,
                 share_neighbors=share, **kw)
    out.build((None, N, t))
    weights = out.kernel_rings if share else out.kernel
    weights.assign(rng.integers(-6, 7, weights.shape).astype(np.float32) / 4.0)          # on the SQ3.2 grid
    return out


for reduce in ("sum", "max", "or", "msb_or"):
    for eps_xy, eps_t, pad in ((1, 1, 0.0), (1, 2, 9.0), (2, 1, 0.0)):
        # the float path against numpy
        f = layer(reduce, eps_xy, eps_t, pad_value=pad)
        np.testing.assert_allclose(numpy(f(codes)), f.call_numpy(codes), rtol=1e-5, atol=1e-4, err_msg=f"float {reduce} {eps_xy} {eps_t}")
        # the integer path against the numpy loops, bit for bit, and against the float path (lossless accumulators)
        q = layer(reduce, eps_xy, eps_t, pad_value=pad, quantize_step={"input": "UQ4.0", "ring_weights": "SQ3.2"})
        integer = numpy(q.call_quantized(codes))
        np.testing.assert_array_equal(integer, q.call_quantized_numpy(codes), err_msg=f"integer {reduce} {eps_xy} {eps_t}")
        np.testing.assert_array_equal(numpy(q(codes, training=False)), integer)
        f.kernel_rings.assign(ops.convert_to_numpy(q.kernel_rings))
        np.testing.assert_allclose(integer, numpy(f(codes)), atol=1e-4)
        np.testing.assert_allclose(numpy(q(codes, training=True)), integer, atol=1e-4)      # weights on the grid: the training forward is the integer one
        checks += 1

# no weight sharing (one weight per patch of the kernel), 4-dimensional input with two channels
free = layer("sum", share=False)
np.testing.assert_allclose(numpy(free(codes)), free.call_numpy(codes), rtol=1e-5, atol=1e-4)
two = TDSCAN(getTDSCANNeighbors(1, "DigiCam", N), eps_t=1, eps_xy=1, filters=3, input_geometry=geometry)
both = np.stack([codes, codes[::-1]], axis=-1)
np.testing.assert_allclose(numpy(two(both)), two.call_numpy(both), rtol=1e-5, atol=1e-4)

# narrowed accumulators, saturation and a rescale shift: the fake-quantized training forward is the integer path
step = {"input": "UQ4.0", "ring_weights": "SQ1.7", "convolution_accumulator": "SQ5.3", "temporal_accumulator": "SQ6.2"}
for overflow in ("AP_SAT", "AP_WRAP"):
    narrow = layer("sum", eps_t=2, filters=1, quantize_step=step, fake_quant_accumulators=True, overflow_mode=overflow)
    narrow.kernel_rings.assign(rng.integers(-127, 128, narrow.kernel_rings.shape).astype(np.float32) / 128.0)
    integer = numpy(narrow.call_quantized(codes))
    np.testing.assert_array_equal(integer, narrow.call_quantized_numpy(codes), err_msg=overflow)
    np.testing.assert_allclose(numpy(narrow(codes, training=True)), integer, atol=1e-5, err_msg=overflow)
deployed = layer("max", eps_t=2, filters=1, quantize_step={"input": "UQ4.0", "ring_weights": "SQ1.7"}, fake_quant_accumulators=True)
assert (deployed.quantize_step["convolution_accumulator"], deployed.quantize_step["temporal_accumulator"]) == ("SQ6.7", "SQ9.7")

# the weights travel: flat lists, the name of the stage, the config
assert len(q.get_flat_weights()) == len(q.get_flat_quantized_weights()) == ops.convert_to_numpy(q.kernel_rings).size
again = TDSCAN.from_config(q.get_config())
assert again.neighbor_reduce == q.neighbor_reduce and again.quantize_step == q.quantize_step and isinstance(q.stage_name(), str)
flat = np.asarray(q.get_flat_weights(), np.float32).reshape(q.kernel_rings.shape)
other = layer("msb_or", 2, 1, quantize_step={"input": "UQ4.0", "ring_weights": "SQ3.2"})
other.set_weights_from_params(True, ring_weights=flat)
np.testing.assert_array_equal(ops.convert_to_numpy(other.kernel_rings), ops.convert_to_numpy(q.kernel_rings))

# training: gradients reach the weights through every reduction (straight-through for the OR), the regularizer adds its penalty, the model is saved and loaded
for reduce in ("sum", "max", "or", "msb_or"):
    inputs = keras.Input((N, 6))
    stage = TDSCAN(getTDSCANNeighbors(1, "DigiCam", N), eps_t=1, eps_xy=1, filters=2, input_geometry=geometry, neighbor_reduce=reduce,
                   quantize_step={"input": "UQ4.0", "ring_weights": "SQ3.4"}, mean_penalty_lambda=0.1, std_penalty_lambda=0.1, std_penalty_target=0.5)
    model = keras.Model(inputs, ops.max(stage(inputs), axis=(1, 2)))
    before = ops.convert_to_numpy(stage.kernel_rings).copy()
    model.compile(optimizer=keras.optimizers.SGD(1e-3), loss="mse")
    history = model.fit(codes, np.zeros((2, 2), np.float32), epochs=2, batch_size=2, verbose=0).history
    assert np.isfinite(history["loss"]).all() and not np.array_equal(before, ops.convert_to_numpy(stage.kernel_rings)), reduce
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "m.keras")
        model.save(path)
        np.testing.assert_allclose(numpy(keras.saving.load_model(path)(codes)), numpy(model(codes)), rtol=1e-6, atol=1e-6)
penalty = PerFilterMeanRegularizer(lam=2.0, target=0.0, lam_std=3.0, target_std=1.0)(np.array([[1.0, 2.0], [3.0, 6.0]], np.float32))
np.testing.assert_allclose(float(numpy(penalty)), 2.0 * (2.0 ** 2 + 4.0 ** 2) + 3.0 * ((1.0 - 1.0) ** 2 + (2.0 - 1.0) ** 2), rtol=1e-5)
print("OK", keras.backend.backend(), checks)
'''

JAX32 = r'''
import numpy as np
import triggerkit.camera.sst1m
import keras
from keras import ops
from ctapipe.instrument import CameraGeometry
from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors

N = 432
g = CameraGeometry.make_rectangular(4, 4)
geometry = CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)
codes = np.random.default_rng(0).integers(0, 16, (2, N, 6)).astype(np.float32)
for reduce in ("sum", "max", "or", "msb_or"):                              # the float layer does not need 64 bits
    layer = TDSCAN(getTDSCANNeighbors(1, "DigiCam", N), eps_t=1, eps_xy=1, filters=2, input_geometry=geometry, neighbor_reduce=reduce)
    np.testing.assert_allclose(np.asarray(ops.convert_to_numpy(layer(codes))), layer.call_numpy(codes), rtol=1e-5, atol=1e-4)
quantized = TDSCAN(getTDSCANNeighbors(1, "DigiCam", N), eps_t=1, eps_xy=1, filters=2, input_geometry=geometry, quantize_step={"input": "UQ4.0", "ring_weights": "SQ3.2"})
try:
    quantized(codes)
except RuntimeError as error:
    assert "jax_enable_x64" in str(error)
    print("OK", keras.backend.backend(), 0)
'''


def _run(backend, script):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0, done.stderr[-5000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("OK ")]
    assert lines, done.stdout[-2000:]
    return lines[0].split()


@pytest.mark.parametrize("backend, module", [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")])
def test_the_tdscan_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    out = _run(backend, SCRIPT)
    assert out[1] == backend and int(out[2]) == 12


def test_the_float_tdscan_under_jax_in_32_bits_and_the_quantized_one_is_refused():
    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax is not installed")
    assert _run("jax", JAX32)[1] == "jax"
