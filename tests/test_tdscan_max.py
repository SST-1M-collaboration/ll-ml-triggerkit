"""TDSCAN-max: ``TDSCAN(neighbor_reduce="max")`` takes, per time tap, the MAX of the patches of each ring instead of their sum."""
import numpy as np
from keras import ops
import pytest
from backend_tools import weight_gradients

from ctapipe.instrument import CameraGeometry

from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors

N = 432
QSTEP = {"input": "UQ4.0", "ring_weights": "SQ3.2"}


@pytest.fixture(scope="module")
def digicam_like():
    g = CameraGeometry.make_rectangular(4, 4)
    return CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)


def make_layer(geom, eps_xy=1, eps_t=1, filters=2, t=6, **kw):
    layer = TDSCAN(getTDSCANNeighbors(eps_xy, "DigiCam", N), eps_t=eps_t, eps_xy=eps_xy, filters=filters, input_geometry=geom, **kw)
    layer.build((None, N, t))
    return layer


def set_weights(layer, seed=0):
    rng = np.random.default_rng(seed)
    layer.kernel_rings.assign(rng.integers(-6, 7, layer.kernel_rings.shape).astype(np.float32) / 4.0)       # on the SQ3.2 grid


def codes(seed=1, b=2, t=6, low=0):
    return np.random.default_rng(seed).integers(low, 15, (b, N, t)).astype(np.float32)


def brute_force(layer, x, reduce):
    """The definition, with python loops and nothing of the layer but its neighbour table, ring mask and weights."""
    w = ops.convert_to_numpy(layer.kernel_rings)[:, :, 0, 0, :]                     # (L, R, O)
    neigh, mask = np.asarray(layer.neigh_idx), layer.list_kernel_mask
    b, n, t = x.shape
    out = np.zeros((b, n, t, w.shape[-1]))
    for p in range(n):
        for s in range(t):
            for tap in range(layer.L):
                src = s + tap - layer.eps_t
                for ring in range(layer.num_rings):
                    members = [neigh[p, k] for k in range(layer.K) if mask[k] == ring]
                    values = np.stack([x[:, m, src] if m >= 0 and 0 <= src < t else np.full(b, layer.pad_value) for m in members])
                    out[:, p, s, :] += (values.max(axis=0) if reduce == "max" else values.sum(axis=0))[:, None] * w[tap, ring]
    return out


@pytest.mark.parametrize("eps_xy, eps_t", [(1, 1), (1, 2), (2, 1)])
def test_max_is_the_max_of_each_ring_per_tap(digicam_like, eps_xy, eps_t):
    layer = make_layer(digicam_like, eps_xy=eps_xy, eps_t=eps_t, neighbor_reduce="max", pad_value=1.0)
    set_weights(layer)
    x = codes(low=-5)                                                 # negative values too: a missing neighbour (pad 1.0) can then win
    expected = brute_force(layer, x, "max")
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x)), expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(layer.call_numpy(x), expected, rtol=1e-5, atol=1e-4)
    assert layer.num_rings == eps_xy + 1


def test_sum_is_unchanged_by_the_new_parameter(digicam_like):
    layer = make_layer(digicam_like, pad_value=1.0)                   # the default
    assert layer.neighbor_reduce == "sum"
    set_weights(layer)
    x = codes()
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x)), brute_force(layer, x, "sum"), rtol=1e-5, atol=1e-4)
    assert layer.stage_name().startswith("tdscan11h") and "neighbor_reduce" not in layer.get_params()


def test_the_drawing(digicam_like):
    """The example of the design sketch: centre 9 / 42 / 10 at t-1, t, t+1, the neighbours 7 10 12 13 14 plus 30 / 15 / 23:
    score = (9 w0 + 30 w1) + (42 w0 + 15 w1) + (10 w0 + 23 w1), with here one (w0, w1) per tap."""
    layer = make_layer(digicam_like, filters=1, t=3, neighbor_reduce="max")
    neigh, mask = np.asarray(layer.neigh_idx), layer.list_kernel_mask
    patch = next(p for p in range(N) if (neigh[p] >= 0).all())       # a patch with its 6 neighbours
    ring1 = [neigh[patch, k] for k in range(layer.K) if mask[k] == 1]
    x = np.zeros((1, N, 3), dtype=np.float32)
    x[0, patch] = [9, 42, 10]
    for t, sixth in enumerate((30, 15, 23)):
        x[0, ring1, t] = [7, 10, 12, 13, 14, sixth]
    w = np.array([[0.5, 0.25], [1.0, 0.5], [-0.5, 0.125]], dtype=np.float32)          # (tap, [centre, ring 1])
    layer.kernel_rings.assign(w.reshape(3, 2, 1, 1, 1))
    expected = (9 * 0.5 + 30 * 0.25) + (42 * 1.0 + 15 * 0.5) + (10 * -0.5 + 23 * 0.125)
    assert ops.convert_to_numpy(layer(x))[0, patch, 1, 0] == pytest.approx(expected)
    summed = make_layer(digicam_like, filters=1, t=3)
    summed.kernel_rings.assign(w.reshape(3, 2, 1, 1, 1))
    assert ops.convert_to_numpy(summed(x))[0, patch, 1, 0] == pytest.approx((9 * 0.5 + 86 * 0.25) + (42 * 1.0 + 71 * 0.5) + (10 * -0.5 + 79 * 0.125))


def test_a_missing_neighbour_counts_as_pad_value(digicam_like):
    layer = make_layer(digicam_like, filters=1, t=1, eps_t=0, neighbor_reduce="max", pad_value=0.0)
    neigh = np.asarray(layer.neigh_idx)
    edge = next(p for p in range(N) if (neigh[p] < 0).any())
    layer.kernel_rings.assign(np.array([0.0, 1.0], dtype=np.float32).reshape(1, 2, 1, 1, 1))        # the score is the max of ring 1
    x = np.full((1, N, 1), -3.0, dtype=np.float32)
    assert ops.convert_to_numpy(layer(x))[0, edge, 0, 0] == 0.0                     # the missing neighbour (0) is above the real ones (-3)
    inside = next(p for p in range(N) if (neigh[p] >= 0).all())
    assert ops.convert_to_numpy(layer(x))[0, inside, 0, 0] == -3.0


@pytest.mark.parametrize("eps_xy", [1, 2])
def test_quantized_paths_agree(digicam_like, eps_xy):
    q = make_layer(digicam_like, eps_xy=eps_xy, neighbor_reduce="max", quantize_step=QSTEP)
    f = make_layer(digicam_like, eps_xy=eps_xy, neighbor_reduce="max")
    set_weights(q); f.kernel_rings.assign(ops.convert_to_numpy(q.kernel_rings))
    x = codes()
    integer = ops.convert_to_numpy(q.call_quantized(x))
    np.testing.assert_array_equal(integer, q.call_quantized_numpy(x))                 # TensorFlow against the numpy loops
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=False)), ops.convert_to_numpy(f(x)), atol=1e-4)  # lossless accumulators: the integer path is the float one
    np.testing.assert_allclose(integer, brute_force(q, x, "max"), atol=1e-4)


def test_deployed_formats_with_derived_accumulators_are_lossless(digicam_like):
    """Input and weights of the deployed TDSCAN (UQ4.0, SQ1.7), eps_t 2, accumulators left to the layer: SQ6.7 and SQ9.7 (the sum has SQ8.7 and
    SQ11.7), and the integer path is the float one."""
    step = {"input": "UQ4.0", "ring_weights": "SQ1.7"}
    q = make_layer(digicam_like, eps_t=2, filters=1, neighbor_reduce="max", quantize_step=step, fake_quant_accumulators=True)
    f = make_layer(digicam_like, eps_t=2, filters=1, neighbor_reduce="max")
    assert (q.quantize_step["convolution_accumulator"], q.quantize_step["temporal_accumulator"]) == ("SQ6.7", "SQ9.7")
    weights = np.random.default_rng(3).integers(-127, 128, q.kernel_rings.shape).astype(np.float32) / 128.0      # on the SQ1.7 grid
    q.kernel_rings.assign(weights); f.kernel_rings.assign(weights)
    x = codes()
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=False)), ops.convert_to_numpy(f(x)), atol=1e-5)
    np.testing.assert_allclose(ops.convert_to_numpy(q(x, training=True)), ops.convert_to_numpy(f(x)), atol=1e-5)
    np.testing.assert_array_equal(ops.convert_to_numpy(q.call_quantized(x)), q.call_quantized_numpy(x))


def test_accumulators_are_derived_for_one_term_per_ring(digicam_like):
    summed = make_layer(digicam_like, quantize_step=QSTEP)
    maxed = make_layer(digicam_like, neighbor_reduce="max", quantize_step=QSTEP)
    assert summed.quantize_step["convolution_accumulator"] == "SQ10.2"                # 4 + 3 + ceil(log2 7)
    assert maxed.quantize_step["convolution_accumulator"] == "SQ8.2"                  # 4 + 3 + ceil(log2 2)
    assert maxed.quantize_step["temporal_accumulator"] == "SQ10.2"                    # + ceil(log2 3)


def test_training_with_fake_quant_matches_inference_and_has_gradients(digicam_like):
    step = dict(QSTEP, convolution_accumulator="SQ5.2", temporal_accumulator="SQ6.2")
    layer = make_layer(digicam_like, neighbor_reduce="max", quantize_step=step, fake_quant_accumulators=True, overflow_mode="AP_SAT")
    set_weights(layer)
    x = ops.convert_to_tensor(codes())
    np.testing.assert_allclose(ops.convert_to_numpy(layer(x, training=True)), ops.convert_to_numpy(layer(x, training=False)), atol=1e-5)
    gradient = weight_gradients(lambda: ops.sum(layer(x, training=True)), [layer.kernel_rings])[0]
    assert gradient is not None and np.abs(gradient).sum() > 0
    weights_only = make_layer(digicam_like, neighbor_reduce="max", quantize_step=QSTEP)            # the other training path (STE on the weights only)
    set_weights(weights_only)
    np.testing.assert_allclose(ops.convert_to_numpy(weights_only(x, training=True)), ops.convert_to_numpy(weights_only(x, training=False)), atol=1e-4)


def test_validation_config_and_names(digicam_like):
    nb = getTDSCANNeighbors(1, "DigiCam", N)
    with pytest.raises(ValueError, match="neighbor_reduce"):
        TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="mean")
    with pytest.raises(ValueError, match="share_neighbors"):
        TDSCAN(nb, 1, 1, 1, input_geometry=digicam_like, neighbor_reduce="max", share_neighbors=False)
    layer = make_layer(digicam_like, neighbor_reduce="max")
    set_weights(layer)
    again = TDSCAN.from_config(layer.get_config())
    assert again.neighbor_reduce == "max"
    assert layer.get_params()["neighbor_reduce"] == "max" and layer.stage_name().startswith("tdscanmax11h")
    summed = make_layer(digicam_like)
    summed.kernel_rings.assign(ops.convert_to_numpy(layer.kernel_rings))
    assert summed._filename_fingerprint() != layer._filename_fingerprint()            # same weights, another stage: other file names
    assert summed._weights_id() == layer._weights_id()                                # the id is the weights only
