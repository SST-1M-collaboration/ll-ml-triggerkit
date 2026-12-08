"""``triggerkit.tools.convert_real`` and ``triggerkit.realdata.source``: the raw pixels as ``r0`` stores them, the reading through sst1mpipe, and (with a real file) the whole conversion."""
import os
import types
from collections import namedtuple

import numpy as np
import pytest
from sst1mpipe.trigger import TriggerEmulator

from triggerkit.camera import sst1m
from triggerkit.realdata import source
from triggerkit.tools import convert_real as cr

FITS = os.environ.get("TRIGGERKIT_TEST_FITS")
FADC = TriggerEmulator._compute_trigger_traces


def test_the_stored_raw_pixels_give_the_fadc_of_the_event_with_flagged_pixels():
    """``raw_pixels`` replaces a pixel without data by its own pedestal: the FADC of what ``r0`` stores is sst1mpipe's FADC of the event with its flags."""
    rng = np.random.default_rng(0)
    waveform = rng.integers(180, 220, size=(sst1m.N_PIXELS, 6)).astype(np.uint16)
    baseline = np.full(sst1m.N_PIXELS, 200.4, dtype=np.float32)
    flags = np.ones(sst1m.N_PIXELS, dtype=np.uint8)
    flags[sst1m.patch_triplets()[7]] = 0                       # the three pixels of patch 7 have no data
    flags[sst1m.patch_triplets()[9][0]] = 0                    # one pixel of patch 9
    pixels, pedestal = cr.raw_pixels(waveform, baseline, flags)
    assert np.array_equal(FADC(pixels, pedestal), FADC(waveform, baseline, flags))
    assert np.all(FADC(pixels, pedestal)[7] == 0)


def test_a_flagged_pixel_with_a_negative_baseline_is_stored_as_zero():
    """A pixel without data and a negative baseline: written as 0 with a pedestal of 0 (a negative value wrapped in the uint16 table), still a contribution of 0."""
    waveform = np.full((sst1m.N_PIXELS, 4), 220, dtype=np.int16)
    baseline = np.full(sst1m.N_PIXELS, 200.4, dtype=np.float32)
    flags = np.ones(sst1m.N_PIXELS, dtype=np.uint8)
    dead = sst1m.patch_triplets()[7][0]
    baseline[dead], flags[dead] = -3.4, 0
    pixels, pedestal = cr.raw_pixels(waveform, baseline, flags)
    assert pixels[dead].max() == 0 and pedestal[dead] == 0
    assert np.all(FADC(pixels.astype(np.uint16), pedestal)[7] == 2 * (220 - 200))          # 2 x 20 ADC, the floor of the baseline of the other two


def test_the_swapped_modules_are_sst1mpipe_s_list():
    entries = source.swapped_modules()
    assert entries and all({"tel_id", "start", "stop", "modules"} <= set(e) for e in entries)
    assert {e["tel_id"] for e in entries} <= {21, 22}


def test_file_names_are_read_by_sst1mpipe():
    assert source.file_name_info("/data/SST1M2_20261026_0012.fits.fz") == (22, "20261026", 12)
    assert source.file_name_info("other.fits.fz") is None


def test_an_event_without_recorded_traces_is_refused_with_a_clear_message():
    with pytest.raises(ValueError, match="no trigger_input_traces"):
        source.recorded_traces(types.SimpleNamespace(trigger_input_traces=None))
    assert source.fired(None) is False and source.fired(np.zeros((432, 5), bool)) is False and source.fired(np.eye(432, 5, dtype=bool)) is True


def test_odd_event_types_and_malformed_trigger_fields_are_not_given_to_fill_r0_event():
    """The substitution only (``fill_r0_event`` itself is exercised by the real-file test below): an empty or unknown event type becomes 0, a trigger field of
    the wrong size None, and a normal event is returned as it is (the same object)."""
    Event = namedtuple("Event", ["event_type", *source.TRIGGER_FIELD_SIZES])
    good = Event(5, np.zeros(2 * 576, np.uint8), np.zeros(2 * 54, np.uint8), np.zeros(0, np.uint8), None)
    assert source._decodable(good) is good
    for event_type in (None, 1 << 10):
        assert source._decodable(good._replace(event_type=event_type)).event_type == 0
    odd = source._decodable(good._replace(trigger_input_traces=np.zeros(577, np.uint8), trigger_output_patch7=np.zeros(53, np.uint8)))
    assert odd.trigger_input_traces is None and odd.trigger_output_patch7 is None and odd.event_type == 5


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_an_odd_event_of_a_real_file_is_read_without_its_odd_fields():
    with source.open_file(FITS) as f:
        event = next(iter(f.Events))
    r0 = source.to_r0(event)
    if r0.trigger_input_traces is None or r0.trigger_output_muon is None:
        pytest.skip("the first event of this file has no trigger_input_traces or no trigger_output_muon: nothing to alter")
    odd = event._replace(event_type=None, trigger_input_traces=np.asarray(event.trigger_input_traces)[:-1], trigger_output_muon=np.asarray(event.trigger_output_muon)[:-1])
    r0_odd = source.to_r0(odd)
    assert np.array_equal(r0.waveform, r0_odd.waveform) and np.array_equal(r0.pedestal, r0_odd.pedestal)
    assert (r0.trigger_output_patch7 is None) == (r0_odd.trigger_output_patch7 is None)
    assert r0.trigger_output_patch7 is None or np.array_equal(r0.trigger_output_patch7, r0_odd.trigger_output_patch7)
    assert source.event_type(odd) == -1 and not r0_odd.event_type
    assert r0_odd.trigger_input_traces is None and r0_odd.trigger_output_muon is None and not source.fired(r0_odd.trigger_output_muon)
    with pytest.raises(ValueError, match="no trigger_input_traces"):
        source.recorded_traces(r0_odd)


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_the_emulated_decisions_are_the_fpga_decisions_of_a_real_file():
    """patch7 (sst1mpipe's cluster sums, lag 0) and the TDSCAN (sst1mpipe's emulator, the FPGA output at t is the score at t - ``reader.LAG``) on the recorded traces:
    one threshold per algorithm separates every fired patch x sample from every quiet one (the FPGA fires on a strict ``>``; the threshold itself is not in the file).
    Holds for a file whose thresholds were not changed while it was recorded."""
    from triggerkit.realdata.reader import LAG
    from triggerkit.tools.stages_table import beta, gamma
    lowest_fired, highest_quiet, n_fired = {}, {}, {"p7": 0, "td": 0}
    with source.open_file(FITS) as f:
        for i, camera_event in enumerate(f.Events):
            if i == 2000:
                break
            r0 = source.to_r0(camera_event)
            if r0.trigger_input_traces is None:
                continue
            alpha = source.recorded_traces(r0)
            for tag, output, score, lag in (("p7", r0.trigger_output_patch7, beta(alpha), 0), ("td", r0.trigger_output_muon, gamma(alpha), LAG)):
                if output is None:
                    continue
                score, output = score[:, :score.shape[1] - lag], output[:, lag:]
                if output.any():
                    lowest_fired[tag] = min(lowest_fired.get(tag, np.inf), score[output].min())
                    n_fired[tag] += int(output.sum())
                highest_quiet[tag] = max(highest_quiet.get(tag, -np.inf), score[~output].max())
    assert lowest_fired, "no FPGA trigger output fired in the first 2000 events"
    for tag, low in lowest_fired.items():
        assert highest_quiet[tag] < low, (tag, highest_quiet[tag], low, n_fired[tag])


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_conversion_of_a_real_file(tmp_path):
    """The emulated traces equal the recorded ones at sample 6 (BASELINE_SAMPLE), for almost every patch of the first events (not all: measured on the first 50
    events, every patch of 2026-09-22 file 0296, 98.4 % of those of 2026-09-23 file 0000)."""
    pytest.importorskip("tables")
    out = str(tmp_path / "real.hdf5")
    assert cr.convert(FITS, out, max_events=50, progress_every=0) == 50
    gap = cr.compare_recorded_emulated(out)
    assert gap["events"] == 50
    assert gap["identical_at_sample_6"] >= 0.98


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_the_waveform_option_chooses_r0alpha_r0_or_both(tmp_path):
    """r0alpha is the recorded traces, r0 the raw pixels with the pedestal that gives the emulated traces; ``both`` has the two, with the same events."""
    tables = pytest.importorskip("tables")
    out = {w: str(tmp_path / f"{w}.hdf5") for w in ("r0alpha", "r0", "both")}
    for w, path in out.items():
        assert cr.convert(FITS, path, max_events=60, progress_every=0, waveform=w) == 60
    with tables.open_file(out["r0alpha"]) as h5:
        assert "/r0" not in h5 and h5.root.r0alpha.event.telescope.tel_001.read()["waveform"].shape[1] == sst1m.N_PATCHES
    with tables.open_file(out["r0"]) as h5:
        assert "/r0alpha" not in h5
        raw = h5.root.r0.event.telescope.tel_001.read()
        emulated = h5.root.real.event.emulated_traces.tel_001.read()
        real = h5.root.real.event.telescope.tel_001.read()
    assert raw["waveform"].dtype == np.uint16 and raw["waveform"].shape[1] == sst1m.N_PIXELS and raw["pedestal"].shape[1:] == (sst1m.N_PIXELS,)
    assert np.array_equal(raw["event_id"], real["event_id"])
    for row, trace in zip(raw, emulated):                                                       # the FADC of the raw pixels is the emulated trace of the event
        assert np.array_equal(FADC(row["waveform"], row["pedestal"]), trace["waveform"])
    with tables.open_file(out["both"]) as h5, tables.open_file(out["r0alpha"]) as alpha_only:
        assert np.array_equal(h5.root.r0.event.telescope.tel_001.read()["waveform"], raw["waveform"])
        assert np.array_equal(h5.root.r0alpha.event.telescope.tel_001.read()["waveform"], alpha_only.root.r0alpha.event.telescope.tel_001.read()["waveform"])
    # a pedestal event (the real noise of RealNoise) is a row with the pedestal bit, whose flags say which pixels had no data
    assert raw["pixels_flags"].dtype == np.uint8 and (real["event_type"] & cr.PEDESTAL_BIT).any()


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_pedestal_only_keeps_the_pedestal_events_and_every_table_aligned(tmp_path):
    tables = pytest.importorskip("tables")
    whole, only = str(tmp_path / "whole.hdf5"), str(tmp_path / "only.hdf5")
    cr.convert(FITS, whole, max_events=600, progress_every=0, waveform="both")
    with tables.open_file(whole) as a:
        real_a = a.root.real.event.telescope.tel_001.read()
    keep = (real_a["event_type"] & cr.PEDESTAL_BIT) > 0
    assert keep.sum() > 0                                                  # a file of pedestal events only (2026-09-23 file 0000) keeps all of them
    n = cr.convert(FITS, only, max_events=int(keep.sum()), progress_every=0, waveform="both", pedestal_only=True)      # --max-events counts the events WRITTEN
    assert n == keep.sum()
    with tables.open_file(whole) as a, tables.open_file(only) as b:
        real_b = b.root.real.event.telescope.tel_001.read()
        assert (real_b["event_type"] & cr.PEDESTAL_BIT).all() and np.array_equal(real_b["event_id"], real_a["event_id"][keep])
        for name in ("r0", "r0alpha"):                                                             # the same rows, in the same order, in every table
            x, y = a.get_node(f"/{name}/event/telescope/tel_001").read(), b.get_node(f"/{name}/event/telescope/tel_001").read()
            assert np.array_equal(y["event_id"], real_b["event_id"]) and np.array_equal(y["waveform"], x["waveform"][keep])
        assert b.root.real.event.emulated_traces.tel_001.nrows == n and b.root.simulation.event.subarray.shower.nrows == n


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_pedestal_only_of_a_file_without_pedestal_events_is_an_error(tmp_path, monkeypatch):
    from triggerkit.FileIO import layout
    monkeypatch.setattr(layout, "PEDESTAL_BIT", 0x1000)                      # a bit no event of the file has
    with pytest.raises(RuntimeError, match="no pedestal event"):
        cr.convert(FITS, str(tmp_path / "o.hdf5"), max_events=20, progress_every=0, pedestal_only=True)
    assert not list(tmp_path.iterdir())                                       # nothing left behind


def test_the_stack_cannot_be_combined_with_a_raw_r0(tmp_path):
    with pytest.raises(ValueError, match="--stack-stages"):
        cr.convert("x.fits.fz", str(tmp_path / "o.hdf5"), stack_stages=True, waveform="r0")
    with pytest.raises(ValueError, match="waveform must be one of"):
        cr.convert("x.fits.fz", str(tmp_path / "o.hdf5"), waveform="pixels")


def test_one_command_tells_simulation_from_real_data(tmp_path):
    import pytest as _pytest
    from triggerkit.tools.convert import detect_kind, main

    assert detect_kind("gamma_200_ATM53_200000.corsika.gz.NSBmed4.simtel.gz") == "simtel"
    assert detect_kind("/data/SST1M2_20261026_0012.fits.fz") == "real"
    odd = tmp_path / "run.dat"
    odd.write_bytes(b"SIMPLE  = T")
    assert detect_kind(str(odd)) == "real"
    odd.write_bytes(b"not a fits file")
    with _pytest.raises(ValueError):
        detect_kind(str(odd))
    with _pytest.raises(SystemExit):                       # an option of the other kind is refused
        main(["--to-process-file", "x.fits.fz", "--output-hdf5-file", "y.hdf5", "--photoelectron-times"])
    with _pytest.raises(SystemExit):
        main(["--to-process-file", "x.simtel.gz", "--output-hdf5-file", "y.hdf5", "--no-emulated"])
    with _pytest.raises(SystemExit):
        main(["--to-process-file", "x.simtel.gz", "--output-hdf5-file", "y.hdf5", "--pedestal-only"])
    with _pytest.raises(SystemExit):                       # the stack has its own r0
        main(["--to-process-file", "x.simtel.gz", "--output-hdf5-file", "y.hdf5", "--stack-stages", "--waveform", "r0"])


def test_help_describes_every_option_and_groups_them(capsys):
    """``triggerkit-convert --help`` must tell what each option does: every option has a help text, and the help names what a file contains and the cost."""
    from triggerkit.tools.convert import build_parser

    parser = build_parser()
    options = {a.option_strings[0] for a in parser._actions if a.option_strings and a.option_strings[0] != "-h"}
    assert {"--stages", "--stack-stages", "--photoelectron-times", "--true-signal", "--no-emulated", "--waveform", "--pedestal-only", "--kind", "--max-events"} <= options
    assert all(a.help for a in parser._actions if a.option_strings), [a.option_strings for a in parser._actions if not a.help]
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for word in ("simulation only", "real data only", "WHAT EVERY FILE CONTAINS", "COST", "EXAMPLES", "BEFORE any threshold"):
        assert word in text
    assert parser.parse_args(["--to-process-file", "a", "--output-hdf5-file", "b", "--stack_stages"]).stack_stages


@pytest.mark.skipif(not FITS, reason="TRIGGERKIT_TEST_FITS is not set (a real SST1M2_*.fits.fz file)")
def test_a_truncated_or_empty_fits_file_is_refused_before_it_is_read(tmp_path):
    convert_real = cr
    cut = tmp_path / "cut.fits.fz"
    cut.write_bytes(open(FITS, "rb").read(1_000_000))
    with pytest.raises(RuntimeError, match="truncated|readable"):
        convert_real.convert(str(cut), str(tmp_path / "o.hdf5"), max_events=5, progress_every=0)
    empty = tmp_path / "empty.fits.fz"; empty.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        convert_real.convert(str(empty), str(tmp_path / "o.hdf5"), max_events=5, progress_every=0)
    assert not [p for p in os.listdir(tmp_path) if p.endswith((".partial", ".hdf5"))]       # no segfault, nothing left behind
