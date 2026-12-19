"""TDSCAN-or: ``TDSCAN(neighbor_reduce="or")`` takes, per time tap, the bitwise OR of the codes of the patches of each ring instead of their sum."""
import numpy as np
from keras import ops
import pytest
from backend_tools import gradient, weight_gradients
import keras

from ctapipe.instrument import CameraGeometry

from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors

N = 432
QSTEP = {"input": "UQ4.0", "ring_weights": "SQ3.2"}


@pytest.fixture(scope="module")
def digicam_like():
    g = CameraGeometry.make_rectangular(4, 4)
    return CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)


def make_layer(geom, eps_xy=1, eps_t=1, filters=2, t=6, **kw):
    layer = TDSCAN(getTDSCANNeighbors(eps_xy, "DigiCam", N), eps_t=eps_t, eps_xy=eps_xy, filters=filters, input_geometry=geom,
                   neighbor_reduce="or", **kw)
    layer.build((None, N, t))
    return layer


def set_weights(layer, seed=0):
    rng = np.random.default_rng(seed)
    layer.kernel_rings.assign(rng.integers(-6, 7, layer.kernel_rings.shape).astype(np.float32) / 4.0)       # on the SQ3.2 grid


def codes(seed=1, b=2, t=6):
    return np.random.default_rng(seed).integers(0, 16, (b, N, t)).astype(np.float32)                         # 4-bit codes 0..15


def brute_force(layer, x):
    """The definition, with python loops and python's ``|``, and nothing of the layer but its neighbour table, ring mask and weights."""
    w = ops.convert_to_numpy(layer.kernel_rings)[:, :, 0, 0, :]                     # (L, R, O)
    neigh, mask = np.asarray(layer.neigh_idx), layer.list_kernel_mask
    pad = int(layer.pad_value)
    b, n, t = x.shape
    out = np.zeros((b, n, t, w.shape[-1]))
    for e in range(b):
        for p in range(n):
            for s in range(t):
                for tap in range(layer.L):
                    src = s + tap - layer.eps_t
                    for ring in range(layer.num_rings):
                        ored = 0
                        for k in range(layer.K):
                            if mask[k] == ring:
                                m = neigh[p, k]
                                ored |= int(x[e, m, src]) if m >= 0 and 0 <= src < t else pad
                        out[e, p, s, :] += ored * w[tap, ring]
    return out


@pytest.mark.parametrize("eps_xy, eps_t, pad", [(1, 1, 0.0), (1, 2, 3.0), (2, 1, 0.0)])
def test_or_is_the_bitwise_or_of_each_ring_per_tap(digicam_like, eps_xy, eps_t, pad):
    layer = make_layer(digicam_like, eps_xy=eps_xy, eps_t=eps_t, pad_value=pad)
    set_weights(layer)
    x = codes(b=1)
    expected = brute_force(layer, x)
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x)), expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(layer.call_numpy(x), expected, rtol=1e-5, atol=1e-4)


def test_seven_or_eight_is_fifteen(digicam_like):
    """The example of the discussion: two neighbours at 7 and 8 give 15 (the max would give 8, the sum 15), two at 8 give 8 (sum 16)."""
    layer = make_layer(digicam_like, filters=1, t=1, eps_t=0)
    layer.kernel_rings.assign(np.array([0.0, 1.0], dtype=np.float32).reshape(1, 2, 1, 1, 1))        # the score is ring 1 alone
    neigh, mask = np.asarray(layer.neigh_idx), layer.list_kernel_mask
    patch = next(p for p in range(N) if (neigh[p] >= 0).all())
    ring1 = [neigh[patch, k] for k in range(layer.K) if mask[k] == 1]
    x = np.zeros((1, N, 1), dtype=np.float32)
    x[0, ring1[:2], 0] = [7, 8]
    assert ops.convert_to_numpy(layer(x))[0, patch, 0, 0] == 15.0
    x[0, ring1[:2], 0] = [8, 8]
    assert ops.convert_to_numpy(layer(x))[0, patch, 0, 0] == 8.0
    x[0, ring1, 0] = [1, 1, 2, 4, 0, 0]
    assert ops.convert_to_numpy(layer(x))[0, patch, 0, 0] == 7.0


@pytest.mark.parametrize("eps_xy", [1, 2])
def test_quantized_paths_agree(digicam_like, eps_xy):
    q = make_layer(digicam_like, eps_xy=eps_xy, quantize_step=QSTEP)
    f = make_layer(digicam_like, eps_xy=eps_xy)
    set_weights(q); f.kernel_rings.assign(ops.convert_to_numpy(q.kernel_rings))
    x = codes()
    integer = ops.convert_to_numpy(q.call_quantized(x))
    np.testing.assert_array_equal(integer, q.call_quantized_numpy(x))                 # TensorFlow against the numpy loops
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=False)), ops.convert_to_numpy(f(x)), atol=1e-4)  # lossless accumulators: the integer path is the float one
    np.testing.assert_allclose(integer, brute_force(q, x), atol=1e-4)


def test_deployed_formats_with_derived_accumulators_are_lossless(digicam_like):
    """UQ4.0 codes and SQ1.7 weights, eps_t 2: the OR fits 4 bits as the max, so the same SQ6.7 / SQ9.7 accumulators, and the integer path is the float one."""
    step = {"input": "UQ4.0", "ring_weights": "SQ1.7"}
    q = make_layer(digicam_like, eps_t=2, filters=1, quantize_step=step, fake_quant_accumulators=True)
    f = make_layer(digicam_like, eps_t=2, filters=1)
    assert (q.quantize_step["convolution_accumulator"], q.quantize_step["temporal_accumulator"]) == ("SQ6.7", "SQ9.7")
    weights = np.random.default_rng(3).integers(-127, 128, q.kernel_rings.shape).astype(np.float32) / 128.0      # on the SQ1.7 grid
    q.kernel_rings.assign(weights); f.kernel_rings.assign(weights)
    x = codes()
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=False)), ops.convert_to_numpy(f(x)), atol=1e-5)
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=True)), ops.convert_to_numpy(f(x)), atol=1e-5)
    np.testing.assert_array_equal(ops.convert_to_numpy(q.call_quantized(x)), q.call_quantized_numpy(x))


def test_training_has_the_or_forward_and_gradients(digicam_like):
    """Float training: the forward is the OR, the gradient reaches the weights (and the inputs, through the max)."""
    layer = make_layer(digicam_like)
    set_weights(layer)
    x = codes()
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x, training=True)), layer.call_numpy(x), rtol=1e-5, atol=1e-4)
    for found in (weight_gradients(lambda: ops.sum(layer(x, training=True)), [layer.kernel_rings])[0], gradient(lambda v: ops.sum(layer(v, training=True)), x)):
        assert found is not None and np.abs(found).sum() > 0
    step = dict(QSTEP, convolution_accumulator="SQ5.2", temporal_accumulator="SQ6.2")      # accumulator-aware training path
    q = make_layer(digicam_like, quantize_step=step, fake_quant_accumulators=True, overflow_mode="AP_SAT")
    set_weights(q)
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=True)), ops.convert_to_numpy(q(x, training=False)), atol=1e-5)


def test_validation_config_and_names(digicam_like):
    nb = getTDSCANNeighbors(1, "DigiCam", N)
    with pytest.raises(ValueError, match="share_neighbors"):
        TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="or", share_neighbors=False)
    for pad in (0.5, -1.0):
        with pytest.raises(ValueError, match="pad_value"):
            TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="or", pad_value=pad)
    layer = make_layer(digicam_like)
    set_weights(layer)
    again = TDSCAN.from_config(layer.get_config())
    assert again.neighbor_reduce == "or"
    assert layer.get_params()["neighbor_reduce"] == "or" and layer.stage_name().startswith("tdscanor11h")
    maxed = TDSCAN(nb, 1, 1, 2, input_geometry=digicam_like, neighbor_reduce="max")
    maxed.build((None, N, 6))
    maxed.kernel_rings.assign(ops.convert_to_numpy(layer.kernel_rings))
    assert maxed._filename_fingerprint() != layer._filename_fingerprint()             # same weights, another stage: other file names
