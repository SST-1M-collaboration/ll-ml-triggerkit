"""The numpy trigger stages of triggerkit are sst1mpipe's (``DigiCam.cluster_7_matrix``, ``TriggerTDSCANEmulator``): the ``--stages`` table (``stages_table.beta`` and
``gamma``), their agreement with the definition of the deployed TDSCAN, with triggerkit's camera tables and with the TensorFlow ``TDSCAN`` layer of the chains."""
import os

import numpy as np
import pytest
from sst1mpipe.trigger.emulator import score_quantizer

from triggerkit.camera import sst1m
from triggerkit.tools import stages_table

SIMTEL, FITS = os.environ.get("TRIGGERKIT_TEST_SIMTEL"), os.environ.get("TRIGGERKIT_TEST_FITS")
DEPLOYED_EDGES = np.arange(16, 129, 8.0)                                                                              # the 4-bit score quantizer of the FPGA
DEPLOYED_WEIGHTS = np.array([[2 ** -1, -2 ** -7], [-2 ** -1, -2 ** -5], [-2 ** -1, -2 ** -3], [2 ** -1, 2 ** -4], [2 ** -1, 2 ** -2]])     # [centre, neighbours], t-2 ... t+2


def alpha(seed=0, n_t=20):
    rng = np.random.default_rng(seed)
    out = rng.integers(0, 40, size=(sst1m.N_PATCHES, n_t))
    out[100:104, 5:9] = 255                                                   # a saturated blob
    return out.astype(np.uint8)


def test_sst1mpipe_defaults_are_the_deployed_tdscan():
    tdscan = sst1m.tdscan_emulator()
    assert not tdscan.fixed_point and tdscan.eps_t == 2
    assert np.array_equal(tdscan.edges, DEPLOYED_EDGES) and np.array_equal(tdscan.weights, DEPLOYED_WEIGHTS)


def test_the_camera_tables_are_sst1mpipe_s():
    """patch_triplets / patch7_clusters come from sst1mpipe's matrices; the TDSCAN neighbours of the TensorFlow layer (hexagonal coordinates of triggerkit) are the
    neighbours of sst1mpipe's TDSCAN (``neighbor_patch_matrix``), patch by patch."""
    cam = sst1m.digicam()
    triplets, clusters = sst1m.patch_triplets(), sst1m.patch7_clusters()
    assert np.array_equal(np.sort(triplets.ravel()), np.arange(sst1m.N_PIXELS)) and np.array_equal(sst1m.patch_of_pixel()[triplets[:, 0]], np.arange(sst1m.N_PATCHES))
    assert all(c[0] == p and 3 <= len(c) <= 7 for p, c in enumerate(clusters))
    neighbours = cam.neighbor_patch_matrix.tocsr()
    table = sst1m.tdscan_neighbors(1)
    for p in range(sst1m.N_PATCHES):
        from_tf = {int(q) for q in table[p] if q >= 0 and q != p}
        assert from_tf == set(neighbours.indices[neighbours.indptr[p]:neighbours.indptr[p + 1]].tolist()) == set(clusters[p][1:]), p


def camera_config_rows():
    """The rows of sst1mpipe's camera_config.cfg, read here independently of sst1mpipe's parser, sorted by pixel_sw_id (column 8)."""
    from sst1mpipe.resources import CAMERA_CONFIG_FILE
    with CAMERA_CONFIG_FILE.open() as f:
        rows = np.array([line.split() for line in f if line.strip() and not line.startswith("#")], dtype=float)
    rows = rows[np.argsort(rows[:, 8])]
    assert np.array_equal(rows[:, 8], np.arange(sst1m.N_PIXELS))
    return rows


def test_the_patch_order_matches_camera_config_cfg():
    """No real file needed: the pixel positions (sst1mpipe's geometry, via triggerkit), the patch of each pixel and the patch7 clusters (sst1mpipe's matrices) are
    columns 9-10, 11 and 16-22 of camera_config.cfg, and sst1mpipe's order of the recorded trigger_input_traces (``PATCH_SORT_IDS["input"]``) is the rule triggerkit
    used before sst1mpipe: per sector (column 3, in the sector order of each telescope), 4 patches per module (column 14, modules by increasing id), the patch in its
    module (column 13)."""
    from sst1mpipe.constants import PATCH_SORT_IDS, TRIGGER_SECTOR_ORDER
    rows = camera_config_rows()
    assert np.array_equal(sst1m.pixel_positions(), np.round(np.c_[-rows[:, 10], -rows[:, 9]] / 10, 3))          # (-y, -x) in cm, as the historical CSVs
    assert np.array_equal(sst1m.patch_of_pixel(), rows[:, 11].astype(int))
    first = {}
    for row in rows:
        first.setdefault(int(row[11]), row)
    assert sorted(first) == list(range(sst1m.N_PATCHES))
    for p, cluster in enumerate(sst1m.patch7_clusters()):
        assert cluster == [int(q) for q in first[p][16:23] if q >= 0], p
    module_rank = {m: i for i, m in enumerate(sorted({int(r[14]) for r in first.values()}))}
    assert set(TRIGGER_SECTOR_ORDER) == {21, 22}
    for tel_id, sector_order in TRIGGER_SECTOR_ORDER.items():
        position = np.array([144 * sector_order.index(int(first[p][3])) + 4 * module_rank[int(first[p][14])] + int(first[p][13]) for p in range(sst1m.N_PATCHES)])
        assert np.array_equal(PATCH_SORT_IDS["input"][tel_id], position), tel_id


def test_sst1mpipe_fadc_is_the_tensorflow_layer():
    """The TensorFlow ``FADC`` layer (the FADC of the chains, trained on) gives sst1mpipe's FADC (``TriggerEmulator._compute_trigger_traces``, the FADC of every
    conversion) on the same raw pixels and float pedestals: both clips (4095 per pixel, 0..255 per triplet) and pixels below their pedestal, which stay negative in
    the sum. The pedestals are positive: the layer truncates them toward zero, sst1mpipe takes their floor (the same for a positive value)."""
    tf = pytest.importorskip("tensorflow")
    import astropy.units as u
    from ctapipe.instrument import CameraGeometry
    from sst1mpipe.trigger import TriggerEmulator
    from triggerkit.Stages.FADC import FADC, FADCList

    rng = np.random.default_rng(0)
    waveform = rng.integers(0, 4096 + 600, size=(3, sst1m.N_PIXELS, 30)).astype(np.float32)            # above 4095 + pedestal: the clip at 4095 is reached
    waveform[:, :, :10] = rng.integers(400, 460, size=(3, sst1m.N_PIXELS, 10))                              # a noise-like baseline: sums that need the clip at 0
    pedestal = rng.uniform(400.0, 460.0, size=(3, sst1m.N_PIXELS)).astype(np.float32)
    first = sst1m.patch_triplets()[0]
    waveform[0, first, 0] = pedestal[0, first].astype(int) + np.array([30, -20, 5])                         # +30 -20 +5 = 15, not 35: no clip before the sum
    x, y = sst1m.pixel_positions().T
    geometry = CameraGeometry(name="DigiCam", pix_id=np.arange(sst1m.N_PIXELS), pix_x=x * u.cm, pix_y=y * u.cm, pix_area=np.full(sst1m.N_PIXELS, 5.0) * u.cm ** 2,
                              pix_type="hexagonal")
    layer = FADC(geometry, FADCList())
    from_tf = np.asarray(layer([tf.constant(waveform), tf.constant(pedestal)]))
    from_sst1mpipe = np.stack([TriggerEmulator._compute_trigger_traces(w, p) for w, p in zip(waveform, pedestal)])
    assert np.array_equal(from_tf, from_sst1mpipe)
    assert from_sst1mpipe[0, 0, 0] == 15 and (from_sst1mpipe == 0).any() and (from_sst1mpipe == 255).any()


def test_beta_is_the_sum_over_each_cluster_and_is_not_clipped():
    a = alpha()
    beta = stages_table.beta(a)
    clusters = sst1m.patch7_clusters()
    for patch in (0, 100, 431):                                               # an edge patch, a blob patch, the last one
        assert np.array_equal(beta[patch], a[clusters[patch]].astype(np.int64).sum(axis=0))
    assert beta.max() > 255 and beta.max() <= 7 * 255


def test_gamma_follows_the_definition_of_the_deployed_tdscan():
    """code = number of edges reached, score = taps t-2..t+2 of (own code, sum of the neighbours' codes), zero padded: written out here sample by sample."""
    a = alpha(1)
    gamma = stages_table.gamma(a)
    clusters = sst1m.patch7_clusters()
    for patch, t in ((100, 7), (0, 0), (431, 19)):
        expected = 0.0
        for tap in range(5):
            it = t + tap - 2
            if not 0 <= it < a.shape[1]:
                continue
            own = int(np.searchsorted(DEPLOYED_EDGES, a[patch, it], side="right"))
            around = sum(int(np.searchsorted(DEPLOYED_EDGES, a[q, it], side="right")) for q in clusters[patch][1:])
            expected += DEPLOYED_WEIGHTS[tap, 0] * own + DEPLOYED_WEIGHTS[tap, 1] * around
        assert gamma[patch, t] == expected * sst1m.SCORE_UNIT                  # exact: the deployed weights are multiples of 1/128
    assert gamma.dtype == np.int16


@pytest.mark.parametrize("power_of_two", [True, False])
def test_sst1mpipe_tdscan_is_the_tensorflow_layer(power_of_two):
    """The TensorFlow ``TDSCAN`` layer (the stage of the chains, eps_xy 1, eps_t 2, shared rings) gives sst1mpipe's scores on the same codes: identical with the
    deployed weights and with power-of-2 weights, within float32 otherwise."""
    tf = pytest.importorskip("tensorflow")
    from ctapipe.instrument import CameraGeometry
    from traitlets.config import Config
    from sst1mpipe.constants import SUBARRAY_DESCRIPTION
    from sst1mpipe.trigger import TriggerTDSCANEmulator
    from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors

    g = CameraGeometry.make_rectangular(4, 4)
    geom = CameraGeometry(name="DigiCam", pix_id=g.pix_id, pix_x=g.pix_x, pix_y=g.pix_y, pix_area=g.pix_area, pix_type=g.pix_type)
    layer = TDSCAN(getTDSCANNeighbors(1, "DigiCam", sst1m.N_PATCHES), eps_t=2, eps_xy=1, filters=1, share_neighbors=True, input_geometry=geom)
    layer.build((None, sst1m.N_PATCHES, 20))
    assert tuple(layer.kernel_rings.shape[:2]) == (5, 2)
    rng = np.random.default_rng(3)
    cases = [DEPLOYED_WEIGHTS, 2.0 ** rng.integers(-7, 0, (5, 2)) * rng.choice([-1, 1], (5, 2))] if power_of_two else [rng.normal(0, 1, (5, 2))]
    events = [alpha(s) for s in range(3)]
    codes = np.stack([score_quantizer(a, DEPLOYED_EDGES) for a in events])
    for weights in cases:
        emulator = TriggerTDSCANEmulator(SUBARRAY_DESCRIPTION, config=Config({"TriggerTDSCANEmulator": {"ring_weights": weights.tolist()}}))
        layer.set_weights_from_params(share_weights=True, ring_weights=weights.ravel(), kernel_weights=weights.ravel())
        expected = np.asarray(layer(tf.constant(codes, tf.float32)))[..., 0]
        score = np.stack([emulator.filter(c) for c in codes])
        if power_of_two:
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
    assert np.array_equal(stacked[0], a) and np.array_equal(stacked[1], stages_table.beta(a)) and np.array_equal(stacked[2], stages_table.gamma(a))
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
            assert all(np.array_equal(w[1], stages_table.beta(w[0])) and np.array_equal(w[2], stages_table.gamma(w[0])) for w in wb)
        assert np.array_equal(a.root.dl1.event.telescope.images.tel_001.read()["image"], b.root.dl1.event.telescope.images.tel_001.read()["image"])


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_real_converter_stacks_the_stages_in_r0_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    from triggerkit.tools.convert_real import convert

    plain, stack = str(tmp_path / "plain.hdf5"), str(tmp_path / "stack.hdf5")
    assert convert(FITS, plain, max_events=10, emulated=False, progress_every=0) == 10
    assert convert(FITS, stack, max_events=10, emulated=False, progress_every=0, stack_stages=True) == 10
    with tables.open_file(plain) as a, tables.open_file(stack) as b:
        wa, wb = a.root.r0alpha.event.telescope.tel_001.read()["waveform"], b.root.r0.event.telescope.tel_001.read()["waveform"]
    assert wb.dtype == np.int16 and wb.shape[1] == 3 and np.array_equal(wb[:, 0], wa)
    assert all(np.array_equal(w[2], stages_table.gamma(w[0])) for w in wb)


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
    assert all(np.array_equal(b, stages_table.beta(a)) for a, b in zip(stages["alpha"], stages["beta"]))
    assert all(np.array_equal(g, stages_table.gamma(a)) for a, g in zip(stages["alpha"], stages["gamma"]))
    assert not os.path.exists(out + ".stages.tmp")                            # the temporary file is gone


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_real_converter_writes_the_stages_on_request(tmp_path):
    tables = pytest.importorskip("tables")
    from triggerkit.tools.convert_real import convert

    out = str(tmp_path / "real_stages.hdf5")
    assert convert(FITS, out, max_events=20, emulated=False, progress_every=0, stages=True) == 20
    with tables.open_file(out) as h5:
        stages = h5.root.r0_stages.event.telescope.tel_001.read()
        r0 = h5.root.r0alpha.event.telescope.tel_001.read()
    assert np.array_equal(stages["alpha"], r0["waveform"])
    assert all(np.array_equal(g, stages_table.gamma(a)) for a, g in zip(stages["alpha"], stages["gamma"]))
