"""The decoding of a real camera event through sst1mpipe (``triggerkit.realdata.source``), on synthetic camera events: no file needed, so it runs in a plain ``pytest``.

A synthetic camera event is built the way the camera and the FPGA make one: each readout channel carries a pixel id (``pixelsIndices``, shuffled) and its samples;
the FPGA sums the channels by these pixel ids (its FADC: written out in :func:`fadc`, not sst1mpipe's) and sends its patch traces in its readout order (3 sectors x 192
channels, the first 144 used), the trigger outputs as packed bits (3 sectors x 18 bytes, least significant bit first). The readout order of the patches is
sst1mpipe's measured table (``PATCH_SORT_IDS``, checked against real files by ``test_convert_real``); what is tested here is that triggerkit's decoding gives pixels
in pixel id order with the trigger traces on the same pixels, swapped modules included. Sample 0 of every pixel is 2000 + its pixel id as recorded, so each
decoded row says which channel it came from.

Also: the swapped modules applied by :func:`source._pixel_order`, and the values frozen to see a change of sst1mpipe (the alpha is pinned to a git tag).
"""
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from triggerkit.camera import sst1m
from triggerkit.realdata import source

N_T = 20
ID_CODE = 2000                                                                         # sample 0 of a pixel = ID_CODE + its recorded pixel id
CameraEvent = namedtuple("CameraEvent", "telescopeID hiGain local_time_sec local_time_nanosec eventNumber pixels_flags trig event_type "
                                        "trigger_input_traces trigger_output_patch7 trigger_output_patch19 trigger_output_muon")
SWAPS = {21: ("2026-01-01T00:00:00", (8, 9)), 22: ("2024-01-01T00:00:00", (59, 88))}    # inside each period of sst1mpipe's list
OUTSIDE = "2026-03-01T00:00:00"


def unix_tai(iso):
    from astropy.time import Time
    return int(Time(iso, scale="utc").unix_tai)


def fadc(pixels, pedestal, flags=None):
    """The FADC of the FPGA, written out: pixel - floor(pedestal) (ADC), upper clip 4095, pixels without data 0, triplet sum clipped to 0..255."""
    x = pixels.astype(np.int64) - np.floor(pedestal).astype(np.int64)[:, None]
    x = np.minimum(x, 4095)
    if flags is not None:
        x[flags == 0] = 0
    return np.clip(x[sst1m.patch_triplets()].sum(axis=1), 0, 255).astype(np.uint8)


def module_pixels(module):
    """Pixel ids of a camera module, read from sst1mpipe's DigiCam pixel mapping file (columns ``module`` and ``pixel_sw_id``)."""
    from astropy.io import ascii
    from sst1mpipe.resources import PIXEL_MAPPING_FILE
    mapping = ascii.read(PIXEL_MAPPING_FILE)
    return np.sort(np.asarray(mapping[mapping["module"] == module]["pixel_sw_id"]))


def patch_of_pixel():
    out = np.empty(sst1m.N_PIXELS, dtype=int)
    out[sst1m.patch_triplets()] = np.arange(sst1m.N_PATCHES)[:, None]
    return out


def readout(traces_sw, kind, tel_id):
    """(432, T) traces in patch_sw_id order -> the readout order of the camera event (the inverse of sst1mpipe's ``PATCH_SORT_IDS``)."""
    from sst1mpipe.constants import PATCH_SORT_IDS
    out = np.empty_like(traces_sw)
    out[PATCH_SORT_IDS[kind][tel_id]] = traces_sw
    return out


def synthetic_event(tel_id, iso, seed=0, event_type=1):
    """``(camera_event, truth)``: ``truth`` holds the FPGA traces and outputs in patch_sw_id order of the RECORDED pixel ids."""
    rng = np.random.default_rng(seed)
    baseline_16 = rng.integers(390 * 16, 410 * 16, sst1m.N_PIXELS).astype(np.int16)    # 1/16 ADC, with a fractional part: the floor matters
    flags = np.ones(sst1m.N_PIXELS, dtype=np.uint16)
    off = rng.choice(sst1m.N_PIXELS, 12, replace=False)
    flags[off] = 0
    baseline_16[off[:6]] = -55                                                         # pixels without data can have a negative baseline
    by_id = (np.floor(baseline_16 / 16)[:, None] + rng.integers(-4, 5, (sst1m.N_PIXELS, N_T))).clip(0)
    by_id[rng.choice(sst1m.N_PIXELS, 200, replace=False), 8:12] += rng.integers(5, 120, (200, 4))      # pulses
    by_id[:, 0] = ID_CODE + np.arange(sst1m.N_PIXELS)
    by_id = by_id.astype(np.uint16)
    traces = fadc(by_id, np.maximum(baseline_16, 0) / 16, flags)                    # a negative baseline counts as 0
    outputs = {name: rng.random((sst1m.N_PATCHES, N_T)) < 0.05 for name in ("trigger_output_patch7", "trigger_output_muon")}

    channel_ids = rng.permutation(sst1m.N_PIXELS)                                      # the order of the channels in the camera event
    inputs = np.full((N_T, 3, 192), 99, dtype=np.uint8)                                # channels 144-191 of each sector are not patches
    inputs[:, :, :144] = readout(traces, "input", tel_id).T.reshape(N_T, 3, 144)
    packed = {name: np.packbits(readout(bits, "output", tel_id).T.reshape(N_T, 3, 144), axis=-1, bitorder="little").ravel() for name, bits in outputs.items()}
    waveforms = SimpleNamespace(pixelsIndices=channel_ids.astype(np.uint16), samples=by_id[channel_ids].ravel(), baselines=baseline_16[channel_ids])
    event = CameraEvent(telescopeID=tel_id, hiGain=SimpleNamespace(waveforms=waveforms), local_time_sec=unix_tai(iso), local_time_nanosec=0, eventNumber=7,
                        pixels_flags=flags[channel_ids], trig=None, event_type=event_type, trigger_input_traces=inputs.ravel(),
                        trigger_output_patch7=packed["trigger_output_patch7"], trigger_output_patch19=None, trigger_output_muon=packed["trigger_output_muon"])
    return event, SimpleNamespace(traces=traces, baseline_16=baseline_16, flags=flags, **outputs)


def recorded_ids(r0):
    """The recorded pixel id of each decoded pixel row (read back from sample 0)."""
    return r0.waveform[0][:, 0].astype(int) - ID_CODE


def check_the_traces_follow_the_pixels(r0, truth):
    """Every decoded patch carries the FPGA trace and outputs of the recorded patch its 3 pixels came from, and the FADC of the decoded pixels is the decoded trace."""
    source_patch = patch_of_pixel()[recorded_ids(r0)[sst1m.patch_triplets()]]           # (432, 3): the recorded patch of each pixel of each decoded patch
    assert np.all(source_patch == source_patch[:, :1])                                  # whole patches move
    q = source_patch[:, 0]
    np.testing.assert_array_equal(r0.trigger_input_traces, truth.traces[q])
    np.testing.assert_array_equal(r0.trigger_output_patch7, truth.trigger_output_patch7[q])
    np.testing.assert_array_equal(r0.trigger_output_muon, truth.trigger_output_muon[q])
    np.testing.assert_array_equal(source.emulated_traces(r0), source.recorded_traces(r0))


@pytest.mark.parametrize("tel_id", [21, 22])
def test_to_r0_gives_the_pixels_in_pixel_id_order_with_their_trigger_traces(tel_id):
    event, truth = synthetic_event(tel_id, OUTSIDE, seed=tel_id)
    r0 = source.to_r0(event)
    np.testing.assert_array_equal(recorded_ids(r0), np.arange(sst1m.N_PIXELS))          # pixel id order, whatever the channel order
    assert r0.waveform.shape == (1, sst1m.N_PIXELS, N_T) and r0.pedestal.dtype == np.float32
    np.testing.assert_array_equal(r0.pedestal, np.maximum(truth.baseline_16, 0) / 16)    # baseline / 16, negatives raised to 0, not floored
    np.testing.assert_array_equal(r0.pixel_flags, truth.flags.astype(bool))
    assert r0.trigger_output_patch19 is None                                            # a field the camera did not send
    assert r0.trigger_input_traces.dtype == np.uint8 and r0.trigger_output_patch7.dtype == bool
    check_the_traces_follow_the_pixels(r0, truth)
    assert source.fired(r0.trigger_output_patch7) and not source.fired(r0.trigger_output_patch19)


@pytest.mark.parametrize("tel_id", [21, 22])
def test_to_r0_moves_the_swapped_modules_back_with_their_trigger_traces(tel_id):
    iso, (m1, m2) = SWAPS[tel_id]
    event, truth = synthetic_event(tel_id, iso, seed=10 + tel_id)
    r0 = source.to_r0(event)
    ids = recorded_ids(r0)
    p1, p2 = module_pixels(m1), module_pixels(m2)
    moved = np.flatnonzero(ids != np.arange(sst1m.N_PIXELS))
    np.testing.assert_array_equal(moved, np.union1d(p1, p2))                            # only the two modules move ...
    assert set(ids[p1]) == set(p2) and set(ids[p2]) == set(p1)                          # ... into each other's place
    check_the_traces_follow_the_pixels(r0, truth)


def test_an_odd_event_is_decoded_with_its_odd_fields_left_out():
    event, truth = synthetic_event(22, OUTSIDE, seed=3)
    event = event._replace(event_type=None, trigger_output_muon=event.trigger_output_muon[:-5])
    r0 = source.to_r0(event)
    from sst1mpipe.io.containers import CameraEventType
    assert r0.event_type == CameraEventType(0) and source.event_type(event) == -1
    assert r0.trigger_output_muon is None
    np.testing.assert_array_equal(r0.trigger_output_patch7, truth.trigger_output_patch7)    # the rest is decoded as usual


# ------------------------------------------------------------------------------------------------------------------ the swapped modules, on the pixel order alone
@pytest.mark.parametrize("tel_id", [21, 22])
def test_the_pixel_order_swaps_the_two_modules_only_inside_their_period(tel_id):
    from astropy.time import Time
    iso, (m1, m2) = SWAPS[tel_id]
    ids = np.arange(sst1m.N_PIXELS)
    order = source._pixel_order(tel_id, ids, Time(unix_tai(iso), format="unix_tai"))
    p1, p2 = module_pixels(m1), module_pixels(m2)
    assert len(p1) == len(p2) == 12
    np.testing.assert_array_equal(np.flatnonzero(order != ids), np.union1d(p1, p2))
    np.testing.assert_array_equal(order[order], ids)                                    # a swap: done twice, nothing moved
    assert set(order[p1]) == set(p2)
    np.testing.assert_array_equal(source._pixel_order(tel_id, ids, Time(unix_tai(OUTSIDE), format="unix_tai")), ids)
    other = 22 if tel_id == 21 else 21
    np.testing.assert_array_equal(source._pixel_order(other, ids, Time(unix_tai(iso), format="unix_tai")), ids)     # the other telescope is not touched


def test_the_swapped_modules_are_the_known_ones():
    """Frozen: a change of sst1mpipe's list changes the real files triggerkit converts."""
    got = {(s["tel_id"], s["start"], s["stop"], tuple(s["modules"])) for s in source.swapped_modules()}
    assert got == {(22, "2023-09-01T00:00:00", "2024-07-18T00:00:00", (59, 88)), (21, "2025-12-17T12:00:00", "2026-01-15T12:00:00", (8, 9))}


# ------------------------------------------------------------------------------------------------------------------ values frozen against a change of sst1mpipe
def test_the_baseline_sample_is_6():
    from sst1mpipe.trigger.emulator import BASELINE_SAMPLE
    assert BASELINE_SAMPLE == 6


def test_the_nsb_model_gives_its_frozen_values():
    """sst1mpipe 0.32.0a2, telescope 22 (values of 2026-12-08). A change of the model changes the NSB of the night reports: update these on purpose."""
    from sst1mpipe.utils.nsb_tools import default_model
    from triggerkit.realdata.reader import nsb_from_variance
    model = default_model()
    frozen = {120.0: 741.781041196166, 150.0: 990.1124620108922, 215.0: 1676.1886472909393, 300.0: 3163.7828403336193}
    for variance, mhz in frozen.items():
        assert float(model.nsb_rate(22, variance).to_value("MHz")) == pytest.approx(mhz, rel=1e-9)
    variance = np.linspace(120, 300, sst1m.N_PIXELS)
    camera = nsb_from_variance(variance, 22)
    assert camera == pytest.approx(1711.7783290961136, rel=1e-9)
    assert camera != pytest.approx(float(model.nsb_rate(22, variance.mean()).to_value("MHz")), rel=1e-3)   # the mean of the pixel rates, not the rate of the mean variance


# ------------------------------------------------------------------------------------------------------------------ the other users of sst1mpipe's FADC and TDSCAN
def test_the_hdf5_reader_gives_the_fadc_of_the_matching_telescope_s_raw_pixels(tmp_path):
    """A file with a raw ``r0`` and no ``r0alpha``, two telescopes, not every telescope in every event: the opener gives, for each (event, telescope), the FADC of THAT row."""
    import h5py
    from synthetic import write_ctapipe_h5
    from triggerkit.FileIO.FileOpenerCTAOHDF5 import FileOpenerCTAOHDF5
    path = write_ctapipe_h5(tmp_path / "two.h5", n_events=8, tels=(1, 2), tel_present=lambda i: (1, 2) if i % 2 else (2,), raw=True, seed=4)
    rng = np.random.default_rng(1)
    with h5py.File(path, "r+") as f:
        del f["r0alpha"]                                                                # the FADC can only come from the raw pixels
        for name in ("tel_001", "tel_002"):
            table = f[f"r0/event/telescope/{name}"]
            rows = table[()]
            rows["pedestal"] += rng.uniform(0, 0.99, rows["pedestal"].shape).astype(np.float32)       # fractional pedestals: the floor matters
            rows["waveform"][:, :50, 3] = 4095                                         # saturated pixels: the clips matter
            table[...] = rows
        raw = {int(name[-3:]): f[f"r0/event/telescope/{name}"][()] for name in ("tel_001", "tel_002")}
    seen = 0
    with FileOpenerCTAOHDF5(path, native_waveform=True) as opener:
        for event in opener:
            for tel, wf, stat in zip(event[0], event[1], event[8]):
                row = raw[int(tel)][raw[int(tel)]["event_id"] == stat["event_id"]][0]
                assert wf.dtype == np.uint8
                np.testing.assert_array_equal(wf, fadc(row["waveform"], row["pedestal"]))
                seen += 1
    assert seen == len(raw[1]) + len(raw[2]) == 4 + 8


def test_the_viewer_trigger_stages_are_the_fadc_patch7_and_tdscan_written_out():
    """``viewer.core.EventData.set_baseline``: the R0alpha is the FADC of the raw pixels, the codes the number of deployed edges reached, patch7 the cluster sums, the score the TDSCAN."""
    from test_trigger_stages import DEPLOYED_EDGES
    from triggerkit.tools import stages_table
    from triggerkit.viewer import core
    rng = np.random.default_rng(2)
    raw = rng.integers(395, 405, (sst1m.N_PIXELS, N_T)).astype(np.float64)
    raw[rng.choice(sst1m.N_PIXELS, 150, replace=False), 6:10] += rng.uniform(5, 300, (150, 4))
    base = rng.uniform(398, 402, sst1m.N_PIXELS)
    cam = core.Camera(x=np.zeros(sst1m.N_PIXELS), y=np.zeros(sst1m.N_PIXELS), focal=5.6, pitch=0.024, hex_angle=0.0, groups=core.trigger_groups(sst1m.N_PIXELS),
                      pix2patch=np.zeros(sst1m.N_PIXELS, int), tri_index={}, npix=sst1m.N_PIXELS)
    ed = core.EventData(path="none", event_id=1, tel=1, meta={}, cam=cam, adc=raw - base[:, None], ns=N_T, pe=None, readout_time=0.0, rel_trigger=0.0,
                        raw=raw, base={"monitoring": np.floor(base), "median": base})
    ed.set_baseline("monitoring")
    expected = fadc(raw, np.floor(base))
    np.testing.assert_array_equal(ed.PT, expected)
    np.testing.assert_array_equal(ed.code, np.searchsorted(DEPLOYED_EDGES, expected, side="right"))
    clusters = sst1m.patch7_clusters()
    np.testing.assert_array_equal(ed.p7, np.array([expected[c].astype(np.int64).sum(axis=0) for c in clusters]))
    np.testing.assert_array_equal(np.rint(ed.score * sst1m.SCORE_UNIT), stages_table.gamma(expected))     # gamma: written out in test_trigger_stages
    assert ed.code.max() > 0 and ed.score.max() > 0
