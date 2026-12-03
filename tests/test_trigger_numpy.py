"""``triggerkit.camera.trigger_numpy`` (patch7 sums and TDSCAN scores before any threshold) and the ``--stages`` table of the converters."""
import os

import numpy as np
import pytest

from triggerkit.camera import sst1m, trigger_numpy as tn
from triggerkit.tools import stages_table

SIMTEL, FITS = os.environ.get("TRIGGERKIT_TEST_SIMTEL"), os.environ.get("TRIGGERKIT_TEST_FITS")


def alpha(seed=0, n_t=20):
    rng = np.random.default_rng(seed)
    out = rng.integers(0, 40, size=(sst1m.N_PATCHES, n_t))
    out[100:104, 5:9] = 255                                                   # a saturated blob
    return out


def test_patch7_sums_are_the_sums_over_each_cluster_and_are_not_clipped():
    a = alpha()
    beta = tn.patch7_sums(a)
    clusters = sst1m.patch7_clusters()
    for patch in (0, 100, 431):                                               # an edge patch, a blob patch, the last one
        assert np.array_equal(beta[patch], a[clusters[patch]].sum(axis=0))
    assert beta.max() > 255 and beta.max() <= 7 * 255
    assert np.array_equal(tn.patch7_sums(np.stack([a, a[::-1]]))[1], tn.patch7_sums(a[::-1]))     # a batch is the events one by one


def test_tdscan_scores_follow_the_definition():
    """code = number of edges reached, score = taps t-2..t+2 of (own code, sum of the neighbours' codes), zero padded: written out here sample by sample."""
    a = alpha(1)
    code, score = tn.tdscan(a)
    assert code.min() >= 0 and code.max() <= len(tn.EDGES)
    clusters = sst1m.patch7_clusters()
    patch, t = 100, 7
    expected = 0.0
    for tap in range(5):
        it = t + tap - 2
        own = int(np.searchsorted(tn.EDGES, a[patch, it], side="right"))
        around = sum(int(np.searchsorted(tn.EDGES, a[q, it], side="right")) for q in clusters[patch][1:])
        expected += tn.RING_WEIGHTS[2 * tap] * own + tn.RING_WEIGHTS[2 * tap + 1] * around
    assert score[patch, t] == pytest.approx(expected)
    register = tn.tdscan_register(a)
    assert register.dtype == np.int16 and np.array_equal(register, np.rint(score * 128).astype(np.int16))
    assert np.array_equal(score * 128, np.rint(score * 128))                  # the deployed weights make the score an exact multiple of 1/128


def _rings_around(patch, eps_xy):
    """The patches at hex distance 0, 1, ..., eps_xy from ``patch``, built from the patch7 clusters only (independent of the TDSCAN neighbour tables)."""
    clusters = sst1m.patch7_clusters()
    rings, seen = [{patch}], {patch}
    for _ in range(eps_xy):
        nxt = {q for p in rings[-1] for q in clusters[p][1:]} - seen
        rings.append(nxt)
        seen |= nxt
    return rings


def test_the_explicit_deployed_settings_are_the_defaults():
    a = alpha(3)
    default = tn.tdscan(a)
    explicit = tn.tdscan(a, tn.EDGES, tn.RING_WEIGHTS, eps_xy=1, eps_t=2, share_neighbors=True)
    assert np.array_equal(default[0], explicit[0]) and np.array_equal(default[1], explicit[1])
    assert np.array_equal(tn.tdscan(a, weights=tn.RING_WEIGHTS.reshape(5, 2))[1], default[1])        # the weights flat or (taps, rings)


@pytest.mark.parametrize("eps_xy, eps_t", [(0, 2), (1, 1), (2, 1), (2, 3)])
def test_one_lit_sample_gives_the_weight_of_its_ring_and_tap(eps_xy, eps_t):
    """A single code 1 at (patch p, sample t0): the score of patch q at sample t is the weight of (tap t0 - t + eps_t, ring = distance from q to p), 0 beyond eps_xy."""
    n_taps, p, t0, n_t = 2 * eps_t + 1, 200, 10, 21
    weights = np.arange(1, n_taps * (eps_xy + 1) + 1, dtype=float).reshape(n_taps, eps_xy + 1)   # all different: a wrong tap or ring shows
    a = np.zeros((sst1m.N_PATCHES, n_t))
    a[p, t0] = 1
    code, score = tn.tdscan(a, edges=None, weights=weights, eps_xy=eps_xy, eps_t=eps_t)
    assert np.array_equal(code, a)                                                       # edges=None: the sample is the code
    expected = np.zeros_like(score)
    for ring, patches in enumerate(_rings_around(p, eps_xy)):
        for q in patches:
            for tap in range(n_taps):
                expected[q, t0 - (tap - eps_t)] = weights[tap, ring]                     # the score at t reads the code at t + (tap - eps_t)
    np.testing.assert_array_equal(score, expected)


def test_without_quantizer_a_float_trace_is_not_truncated():
    """edges=None reads the samples as they are, as the TensorFlow layer does: 2.75 counts 2.75 (it was truncated to 2)."""
    a = np.zeros((sst1m.N_PATCHES, 9))
    a[200, 4] = 2.75
    weights = np.zeros((5, 2))
    weights[2, 0] = 1.0                                                                  # the patch itself, tap t
    code, score = tn.tdscan(a, edges=None, weights=weights)
    assert code[200, 4] == 2.75 and score[200, 4] == 2.75
    assert tn.tdscan(a.astype(np.int64), edges=None, weights=weights)[0].dtype == np.int64     # integers stay integers


def test_one_weight_per_slot_without_sharing():
    """share_neighbors=False: the lit patch p contributes to q the weight of the slot where p sits in the hexagon of q (sst1m.tdscan_neighbors)."""
    eps_xy, eps_t, p, t0 = 2, 1, 200, 5
    table = sst1m.tdscan_neighbors(eps_xy)
    weights = np.arange(1, 3 * table.shape[1] + 1, dtype=float).reshape(3, table.shape[1])
    a = np.zeros((sst1m.N_PATCHES, 11))
    a[p, t0] = 1
    _, score = tn.tdscan(a, edges=None, weights=weights, eps_xy=eps_xy, eps_t=eps_t, share_neighbors=False)
    for q in range(sst1m.N_PATCHES):
        slots = np.flatnonzero(table[q] == p)
        for tap in range(3):
            assert score[q, t0 - (tap - eps_t)] == (weights[tap, slots[0]] if len(slots) else 0)
    assert np.count_nonzero(score) == 3 * len(set().union(*_rings_around(p, eps_xy)))         # 3 taps for every patch within eps_xy of p, nothing else


def test_a_wrong_number_of_weights_is_refused_with_the_expected_shape():
    a = alpha(4)
    with pytest.raises(ValueError, match=r"\(5, 3\): one weight per ring"):
        tn.tdscan(a, eps_xy=2)                                                           # the 10 deployed weights do not fit eps_xy=2
    with pytest.raises(ValueError, match=r"\(5, 7\): one weight per slot"):
        tn.tdscan(a, share_neighbors=False)
    with pytest.raises(ValueError, match=">= 0"):
        tn.tdscan(a, eps_t=-1)


def test_the_register_takes_the_same_settings():
    a = alpha(5)
    w = np.arange(-7, 8).reshape(5, 3) / 128                                             # multiples of 1/128: exact in register units
    assert np.array_equal(tn.tdscan_register(a, weights=w, eps_xy=2), np.rint(tn.tdscan(a, weights=w, eps_xy=2)[1] * 128).astype(np.int16))


TDSCAN_SETTINGS = [(1, 2, True), (0, 2, True), (2, 1, True), (2, 2, True), (1, 1, False), (2, 2, False), (0, 1, False)]


@pytest.mark.parametrize("eps_xy, eps_t, share", TDSCAN_SETTINGS)
@pytest.mark.parametrize("quantizer", [True, False])
def test_numpy_tdscan_is_the_tensorflow_layer(eps_xy, eps_t, share, quantizer):
    """The same scores as the TensorFlow ``TDSCAN`` layer (the stage of the chains) for every setting: identical with power-of-2 weights, within float32 otherwise."""
    tf = pytest.importorskip("tensorflow")
    from ctapipe.instrument import CameraGeometry
    from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors

    g = CameraGeometry.make_rectangular(4, 4)
    geom = CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)
    layer = TDSCAN(getTDSCANNeighbors(eps_xy, "DigiCam", sst1m.N_PATCHES), eps_t=eps_t, eps_xy=eps_xy, filters=1, share_neighbors=share, input_geometry=geom)
    layer.build((None, sst1m.N_PATCHES, 20))
    shape = layer.kernel_rings.shape[:2] if share else layer.kernel.shape[:2]
    rng = np.random.default_rng(eps_xy * 10 + eps_t)
    events = np.stack([alpha(s) for s in range(3)])
    edges = tn.EDGES if quantizer else None
    code = tn.tdscan(events, edges, np.zeros(shape), eps_xy=eps_xy, eps_t=eps_t, share_neighbors=share)[0]
    for exact, weights in ((True, 2.0 ** rng.integers(-7, 0, shape) * rng.choice([-1, 1], shape)), (False, rng.normal(0, 1, shape))):
        layer.set_weights_from_params(share_weights=share, ring_weights=weights, kernel_weights=weights)
        expected = np.asarray(layer(tf.constant(code, tf.float32)))[..., 0]
        score = tn.tdscan(events, edges, weights, eps_xy=eps_xy, eps_t=eps_t, share_neighbors=share)[1]
        if exact:
            np.testing.assert_array_equal(score, expected)
        else:
            np.testing.assert_allclose(score, expected, rtol=1e-5, atol=1e-3)


def test_stage_types_hold_their_values():
    a = np.full((sst1m.N_PATCHES, 6), 255)
    alpha8, beta16, gamma16 = stages_table.stages_of(a)
    assert alpha8.dtype == np.uint8 and beta16.dtype == np.uint16 and gamma16.dtype == np.int16
    assert beta16.max() == 7 * 255                                            # does not fit 8 bits: the reason for the 16 bits
    assert np.array_equal(alpha8, a)


def test_stack_is_np_stack_of_the_three_stages_in_int16():
    a = alpha(2)
    stacked = stages_table.stack_of(a)
    assert stacked.shape == (3, sst1m.N_PATCHES, a.shape[1]) and stacked.dtype == np.int16
    assert np.array_equal(stacked[0], a) and np.array_equal(stacked[1], tn.patch7_sums(a)) and np.array_equal(stacked[2], tn.tdscan_register(a))
    full = stages_table.stack_of(np.full((sst1m.N_PATCHES, 6), 255))
    assert full[1].max() == 7 * 255 and full[2].min() < 0                     # beta needs more than 8 bits, gamma is signed


@pytest.mark.skipif(not SIMTEL, reason="TRIGGERKIT_TEST_SIMTEL is not set (a simtel file)")
def test_simulation_converter_stacks_the_stages_in_r0_and_r1_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    pytest.importorskip("ctapipe")
    from triggerkit.tools.convert_simtel import convert

    plain, stack = str(tmp_path / "plain.hdf5"), str(tmp_path / "stack.hdf5")
    assert convert(SIMTEL, plain, max_events=4, progress_every=0) == 4
    assert convert(SIMTEL, stack, max_events=4, progress_every=0, stack_stages=True) == 4
    with tables.open_file(plain) as a, tables.open_file(stack) as b:
        for group in ("r0", "r1"):                                       # the stack keeps the name r0; the plain file calls its alpha r0alpha
            wa = a.get_node(f"/{'r0alpha' if group == 'r0' else group}/event/telescope/tel_001").read()["waveform"]
            wb = b.get_node(f"/{group}/event/telescope/tel_001").read()["waveform"]
            assert wb.dtype == np.int16 and wb.shape[1] == 3 and np.array_equal(wb[:, 0], wa)
            assert np.array_equal(wb[:, 1], tn.patch7_sums(wb[:, 0].astype(np.int64))) and np.array_equal(wb[:, 2], tn.tdscan_register(wb[:, 0].astype(np.int64)))
        assert np.array_equal(a.root.dl1.event.telescope.images.tel_001.read()["image"], b.root.dl1.event.telescope.images.tel_001.read()["image"])


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_real_converter_stacks_the_stages_in_r0_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    pytest.importorskip("protozfits")
    from triggerkit.tools.convert_real import convert

    plain, stack = str(tmp_path / "plain.hdf5"), str(tmp_path / "stack.hdf5")
    assert convert(FITS, plain, max_events=10, emulated=False, progress_every=0) == 10
    assert convert(FITS, stack, max_events=10, emulated=False, progress_every=0, stack_stages=True) == 10
    with tables.open_file(plain) as a, tables.open_file(stack) as b:
        wa, wb = a.root.r0alpha.event.telescope.tel_001.read()["waveform"], b.root.r0.event.telescope.tel_001.read()["waveform"]
    assert wb.dtype == np.int16 and wb.shape[1] == 3 and np.array_equal(wb[:, 0], wa)
    assert np.array_equal(wb[:, 2], tn.tdscan_register(wb[:, 0].astype(np.int64)))


@pytest.mark.skipif(not SIMTEL, reason="TRIGGERKIT_TEST_SIMTEL is not set (a simtel file)")
def test_simulation_converter_writes_the_stages_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    pytest.importorskip("ctapipe")
    from triggerkit.tools.convert_simtel import convert

    out = str(tmp_path / "stages.hdf5")
    assert convert(SIMTEL, out, max_events=5, progress_every=0, stages=True) == 5
    with tables.open_file(out) as h5:
        stages = h5.root.r0_stages.event.telescope.tel_001.read()
        r0 = h5.root.r0alpha.event.telescope.tel_001.read()
    assert np.array_equal(stages["alpha"], r0["waveform"]) and np.array_equal(stages["event_id"], r0["event_id"])
    assert np.array_equal(stages["beta"], tn.patch7_sums(stages["alpha"].astype(np.int64)))
    assert np.array_equal(stages["gamma"], tn.tdscan_register(stages["alpha"].astype(np.int64)))
    assert not os.path.exists(out + ".stages.tmp")                            # the temporary file is gone


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_real_converter_writes_the_stages_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    pytest.importorskip("protozfits")
    from triggerkit.tools.convert_real import convert

    out = str(tmp_path / "real_stages.hdf5")
    assert convert(FITS, out, max_events=20, emulated=False, progress_every=0, stages=True) == 20
    with tables.open_file(out) as h5:
        stages = h5.root.r0_stages.event.telescope.tel_001.read()
        r0 = h5.root.r0alpha.event.telescope.tel_001.read()
    assert np.array_equal(stages["alpha"], r0["waveform"])
    assert np.array_equal(stages["gamma"], tn.tdscan_register(stages["alpha"].astype(np.int64)))
