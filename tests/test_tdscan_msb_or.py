"""TDSCAN-msb-or: ``TDSCAN(neighbor_reduce="msb_or")`` takes, per time tap, the MSB-select OR of the codes of the patches of each ring: the OR of the
patches whose most significant bit is set if there is one, else the OR of all (an approximation of the max)."""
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
                   neighbor_reduce="msb_or", **kw)
    layer.build((None, N, t))
    return layer


def set_weights(layer, seed=0):
    rng = np.random.default_rng(seed)
    layer.kernel_rings.assign(rng.integers(-6, 7, layer.kernel_rings.shape).astype(np.float32) / 4.0)       # on the SQ3.2 grid


def codes(seed=1, b=2, t=6):
    return np.random.default_rng(seed).integers(0, 16, (b, N, t)).astype(np.float32)                         # 4-bit codes 0..15


def msb_select_or(values, msb=8):
    """The definition for a list of ints, written as the pairwise rule chained over the list is NOT (it depends on the order): the OR of the
    values that have the MSB if any has it, else the OR of all."""
    chosen = [v for v in values if v & msb] or values
    out = 0
    for v in chosen:
        out |= v
    return out


def brute_force(layer, x):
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
                        values = [int(x[e, neigh[p, k], src]) if neigh[p, k] >= 0 and 0 <= src < t else pad
                                  for k in range(layer.K) if mask[k] == ring]
                        out[e, p, s, :] += msb_select_or(values) * w[tap, ring]
    return out


def test_two_inputs_follow_the_pairwise_rule():
    """For two values the definition is the rule of the proposal: the larger one when the MSBs differ, else x | y."""
    for x in range(16):
        for y in range(16):
            pairwise = (x if x & 8 else y) if (x ^ y) & 8 else x | y
            assert msb_select_or([x, y]) == pairwise
            assert max(x, y) <= pairwise <= x | y


@pytest.mark.parametrize("eps_xy, eps_t, pad", [(1, 1, 0.0), (1, 2, 9.0), (2, 1, 0.0)])
def test_msb_or_of_each_ring_per_tap(digicam_like, eps_xy, eps_t, pad):
    layer = make_layer(digicam_like, eps_xy=eps_xy, eps_t=eps_t, pad_value=pad)
    set_weights(layer)
    x = codes(b=1)
    expected = brute_force(layer, x)
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x)), expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(layer.call_numpy(x), expected, rtol=1e-5, atol=1e-4)


def test_examples(digicam_like):
    """7 and 8 give 8 (the OR gives 15), 4 and 3 give 7 (the max gives 4), 9, 2 and 12 give 13 (the OR of 9 and 12)."""
    layer = make_layer(digicam_like, filters=1, t=1, eps_t=0)
    layer.kernel_rings.assign(np.array([0.0, 1.0], dtype=np.float32).reshape(1, 2, 1, 1, 1))        # the score is ring 1 alone
    neigh, mask = np.asarray(layer.neigh_idx), layer.list_kernel_mask
    patch = next(p for p in range(N) if (neigh[p] >= 0).all())
    ring1 = [neigh[patch, k] for k in range(layer.K) if mask[k] == 1]
    for values, expected in (([7, 8], 8.0), ([4, 3], 7.0), ([9, 2, 12], 13.0), ([0], 0.0)):
        x = np.zeros((1, N, 1), dtype=np.float32)
        x[0, ring1[:len(values)], 0] = values
        assert ops.convert_to_numpy(layer(x))[0, patch, 0, 0] == expected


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


def test_training_has_the_msb_or_forward_and_gradients(digicam_like):
    layer = make_layer(digicam_like)
    set_weights(layer)
    x = codes()
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x, training=True)), layer.call_numpy(x), rtol=1e-5, atol=1e-4)
    for found in (weight_gradients(lambda: ops.sum(layer(x, training=True)), [layer.kernel_rings])[0], gradient(lambda v: ops.sum(layer(v, training=True)), x)):
        assert found is not None and np.abs(found).sum() > 0


def test_validation_config_and_names(digicam_like):
    nb = getTDSCANNeighbors(1, "DigiCam", N)
    with pytest.raises(ValueError, match="share_neighbors"):
        TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="msb_or", share_neighbors=False)
    with pytest.raises(ValueError, match="pad_value"):
        TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="msb_or", pad_value=0.5)
    layer = make_layer(digicam_like)
    set_weights(layer)
    assert TDSCAN.from_config(layer.get_config()).neighbor_reduce == "msb_or"
    assert layer.get_params()["neighbor_reduce"] == "msb_or" and layer.stage_name().startswith("tdscanmsbor11h")
    ored = TDSCAN(nb, 1, 1, 2, input_geometry=digicam_like, neighbor_reduce="or")
    ored.build((None, N, 6))
    ored.kernel_rings.assign(ops.convert_to_numpy(layer.kernel_rings))
    assert ored._filename_fingerprint() != layer._filename_fingerprint()
