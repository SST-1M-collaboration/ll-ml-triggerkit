"""The data loaders must not copy or select more than they have to, and what they give must not depend on the path taken:
* a window that does not depend on the event is cut by the reader (what is kept in memory, or in the shuffle buffer of a streamed split, is the window);
  only a source aligned on a trigger, or a gate, needs the selection pass (``SelectedBatches``);
* the NSB roll is one roll per NSB row.
Each test compares with the general path or with a numpy reference.
"""
import numpy as np
import pytest

from synthetic import N_PIX, write_ctapipe_h5
from triggerkit.cascade import Fixed
from triggerkit.data import Simulation, TriggerDataset

BATCH = 8


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("copies")
    gamma = [write_ctapipe_h5(d / f"g{i}.h5", n_events=30, seed=11 + i, true_signal=True) for i in range(2)]
    nsb = [write_ctapipe_h5(d / "n.h5", n_events=30, kind="nsb", seed=14, true_signal=True)]
    return gamma, nsb


def dataset(files, **kw):
    gamma, nsb = files
    kw.setdefault("load_ram", False)
    return TriggerDataset(Simulation(gamma=gamma, nsb=nsb), batch_size=BATCH, tel_id_only=1, percent_validation=0.5,
                          targets=("class", "true_signal"), window=Fixed(18, 16), **kw)


def batches(ds):
    return [({k: np.asarray(v) for k, v in features.items()}, np.asarray(label)) for features, label in ds]


def same(a, b):
    assert len(a) == len(b)
    for (fa, la), (fb, lb) in zip(a, b):
        assert fa.keys() == fb.keys()
        for key in fa:
            np.testing.assert_array_equal(fa[key], fb[key], err_msg=key)
        np.testing.assert_array_equal(la, lb)


@pytest.mark.parametrize("split", [0, 1], ids=["train", "validation"])
def test_without_an_aligner_the_batches_are_the_same_as_the_general_path(files, monkeypatch, split):
    fast = batches(dataset(files).train_val_datasets()[split])
    assert fast
    monkeypatch.setattr(TriggerDataset, "_drops_events", staticmethod(lambda plans: True))         # the path that gathers and re-batches
    general = batches(dataset(files).train_val_datasets()[split])
    same(fast, general)


def test_without_an_aligner_there_is_no_selection_and_every_batch_is_full(files, monkeypatch):
    from triggerkit.data.keras_dataset import SelectedBatches, StreamBatches

    train, val = dataset(files).train_val_datasets()
    for ds in (train, val):
        assert isinstance(ds, StreamBatches) and ds.select is None                              # nothing can be refused: no selection, no re-batching
    assert all(len(label) == BATCH for _, label in batches(val))
    in_ram = dataset(files, load_ram=True).train_val_datasets()[1]
    assert not isinstance(in_ram, SelectedBatches) and all(len(label) == BATCH for _, label in batches(in_ram))
    monkeypatch.setattr(TriggerDataset, "_drops_events", staticmethod(lambda plans: True))
    assert dataset(files).train_val_datasets()[1].select is not None                             # the general path still selects
    assert isinstance(dataset(files, load_ram=True).train_val_datasets()[1], SelectedBatches)


def test_the_cut_keeps_the_window_start_and_the_signal_of_the_window(files):
    for features, _ in batches(dataset(files).train_val_datasets()[1]):
        assert features["waveform"].shape[-1] == 16 and features["true_signal"].shape[1:] == (N_PIX, 16)
        np.testing.assert_array_equal(features["window_start"], 18)
        np.testing.assert_array_equal(features["t_trig"], -1)


def test_the_nsb_roll_is_one_roll_per_nsb_row_and_leaves_the_gammas_alone(files):
    """Reference in numpy: with the roll off, an NSB row is the original; with it on, it is that row rolled on the pixel axis."""
    plain = batches(dataset(files, nsb_roll=False).train_val_datasets()[1])
    rolled = batches(dataset(files, nsb_roll=True).train_val_datasets()[1])
    assert len(plain) == len(rolled)
    n_nsb = 0
    for (fp, lp), (fr, lr) in zip(plain, rolled):
        np.testing.assert_array_equal(lp, lr)
        for i in range(len(lp)):
            if lp[i] == 1:                                                  # gamma: untouched, whatever the roll drew
                for key in ("waveform", "pedestal", "true_signal"):
                    np.testing.assert_array_equal(fr[key][i], fp[key][i], err_msg=key)
            else:                                                           # NSB: the pixels of the original, rolled by one shift for all arrays
                n_nsb += 1
                wf, ped = fp["waveform"][i, 0], fp["pedestal"][i]
                shifts = [s for s in range(N_PIX) if np.array_equal(np.roll(wf, s, axis=0), fr["waveform"][i, 0])]
                assert shifts, "the rolled waveform is not a circular roll of the original"
                shift = shifts[0]
                np.testing.assert_array_equal(np.roll(ped, shift, axis=0), fr["pedestal"][i])
                np.testing.assert_array_equal(np.roll(fp["true_signal"][i], shift, axis=0), fr["true_signal"][i])
    assert n_nsb > 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# what the shuffle buffer holds: the window (not the datacube), the true signal as float16
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_reader_holds_the_window_and_the_signal_as_float16(files):
    """What the reader gives one event at a time (and so what its shuffle buffer, or the memory of ``load_ram``, holds): the window, not the datacube."""
    ds = dataset(files)
    reader, static = ds._reader(ds.split_files()[0], training=True)
    assert static
    features, _ = next(reader._stream_factory()())
    assert features["waveform"].shape[-1] == 16 and features["true_signal"].shape == (N_PIX, 16)       # the window, not the 50 samples of the file
    assert features["true_signal"].dtype == np.float16
    assert int(features["window_start"]) == 18 and int(features["t_trig"]) == -1
    whole = (1 * N_PIX * 50) * 2 + N_PIX * 50 * 4                                                       # uint16 waveform + float32 signal of the whole datacube
    kept = sum(int(np.asarray(features[k]).nbytes) for k in ("waveform", "true_signal"))
    assert kept < 0.4 * whole, (kept, whole)


def test_the_batches_carry_a_float32_signal_and_the_values_of_the_file(files):
    """float16 is what the file stores, so the cast loses nothing: a batch holds exactly the values of the table."""
    import tables
    gamma, _ = files
    for features, label in dataset(files).train_val_datasets()[1].take(2):
        assert features["true_signal"].dtype == np.float32
    ids = {}
    for path in gamma:
        with tables.open_file(path) as h:
            table = h.root.simulation.event.telescope.true_signal.tel_001.read()
        ids.update({(int(e), i): s for i, (e, s) in enumerate(zip(table["event_id"], table["true_signal_r0_alpha"]))})
    stored = {int(e): s for (e, _), s in ids.items()}
    checked = 0
    for features, label in dataset(files).train_val_datasets()[1]:
        for event, lab, ts in zip(np.asarray(features["event_id"]), np.asarray(label), np.asarray(features["true_signal"])):
            if lab == 1 and int(event) in stored:
                np.testing.assert_array_equal(ts, stored[int(event)][:, 18:34].astype(np.float32))
                checked += 1
    assert checked > 0


def test_a_window_that_leaves_the_datacube_is_reported_not_swallowed(files):
    """The cut is now made in the reader, where ``ignore_errors`` skips a file: the skip must say why."""
    bad = dataset(files).__class__(Simulation(gamma=files[0], nsb=files[1]), batch_size=BATCH, tel_id_only=1, percent_validation=0.5,
                                   load_ram=False, targets=("class", "true_signal"), window=Fixed(45, 16))
    with pytest.warns(RuntimeWarning, match="leaves the datacube"), pytest.raises(ValueError, match="no batch"):
        bad.train_val_datasets()                                    # every file is skipped (with the reason): a split without a batch is refused


def test_the_nsb_zeros_are_one_read_only_array(files):
    from triggerkit.FileIO.FileOpenerCTAO import SimTelTFDataset
    ds = SimTelTFDataset.__new__(SimTelTFDataset)
    a, b = ds._zeros_signal((N_PIX, 16)), ds._zeros_signal((N_PIX, 16))
    assert a is b and a.dtype == np.float16 and not a.flags.writeable and not a.any()
    assert ds._zeros_signal((N_PIX, 8)) is not a


def test_given_and_unaligned_sources_are_cut_in_the_reader_as_the_alignment_stage_does(files, monkeypatch):
    """Each source has its own window start and trigger sample (gamma given at 24, NSB given at 22): the reader's cut equals the general path's."""
    from triggerkit.alignment import Window
    from triggerkit.data import NsbSet, Source
    gamma, nsb = files
    make = lambda: TriggerDataset(Simulation(gamma=Source("gamma", gamma, align="given", at=24), nsb=NsbSet(nsb, align="given", at=22, n_simulated=1000)),
                                  batch_size=BATCH, tel_id_only=1, percent_validation=0.5, load_ram=False, targets=("class", "true_signal"),
                                  window=Window(16, 4))
    fast = batches(make().train_val_datasets()[1])
    monkeypatch.setattr(TriggerDataset, "_drops_events", staticmethod(lambda plans: True))
    general = batches(make().train_val_datasets()[1])
    same(fast, general)
    starts = {int(l): set(np.unique(f["window_start"][lab == l])) for f, lab in fast for l in (0, 1) if (lab == l).any()}
    assert starts[1] == {20} and starts[0] == {18}                                                      # 24 - 4 and 22 - 4


# ---------------------------------------------------------------------------------------------------------------------------------------------
# a watched source
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_watched_source_is_cut_like_the_training_sources(files):
    """The watched source follows the same rule: its batches carry the window, ``window_start`` and the cut signal."""
    gamma, nsb = files
    watched = TriggerDataset(Simulation(gamma=gamma, nsb=nsb, proton=gamma), batch_size=BATCH, tel_id_only=1, percent_validation=0.5, load_ram=False,
                             targets=("class", "true_signal"), window=Fixed(18, 16), watch=["proton"], watch_max=16).watch_datasets()["proton"]
    got = batches(watched)
    assert got
    for features, _ in got:
        assert features["waveform"].shape[-1] == 16 and features["true_signal"].shape[-1] == 16
        np.testing.assert_array_equal(features["window_start"], 18)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the reader gives the waveform as stored
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_native_waveform_has_the_values_of_the_float_one_and_is_smaller(files):
    from triggerkit.FileIO.AsyncFileOpener import FileOpenerCTAO
    import pickle
    path = files[0][0]
    with FileOpenerCTAO(path) as legacy, FileOpenerCTAO(path, native_waveform=True) as native:
        for a, b in zip(legacy, native):
            wf_legacy, wf_native = a[1][0], b[1][0]
            assert wf_legacy.dtype == np.float32 and wf_native.dtype != np.float32
            np.testing.assert_array_equal(wf_native.astype(np.float32), wf_legacy)
            if b[2]:                                                    # the file has an R1 table too: it is the same record, so one array
                assert b[1][0] is b[2][0]
            assert len(pickle.dumps(wf_native)) < 0.6 * len(pickle.dumps(wf_legacy))          # uint16 here (a quarter with the uint8 of the productions)
            break


def test_the_batches_are_the_same_with_the_native_or_the_float_waveform(files, monkeypatch):
    from triggerkit.FileIO.AsyncFileOpener import AsyncFileOpenerProcess
    native = batches(dataset(files).train_val_datasets()[1])
    monkeypatch.setattr(AsyncFileOpenerProcess, "accepts_native_waveform", False)              # the reader is asked for float32 again
    legacy = batches(dataset(files).train_val_datasets()[1])
    same(native, legacy)
    assert native[0][0]["waveform"].dtype == np.uint16


def test_an_opener_without_the_native_option_still_works(files):
    """A test double (or any opener class) that does not take ``native_waveform`` is not given it."""
    from triggerkit.FileIO.FileOpenerCTAO import SimTelTFDataset, SimTelTFDatasetConfig

    class Plain:
        def __init__(self, path, **kwargs):
            assert "native_waveform" not in kwargs, kwargs

    assert not getattr(Plain, "accepts_native_waveform", False)
    ds = SimTelTFDataset.__new__(SimTelTFDataset)
    ds.opener_cls = Plain
    assert getattr(ds.opener_cls, "accepts_native_waveform", False) is False


def test_load_ram_gives_the_same_events_as_the_stream_with_the_window_cut_in_the_reader(files):
    """The cached path stacks every feature of the reader, including the ones added by the cut in the reader (``window_start``, ``t_trig``) and the float16 signal."""
    def rows(load_ram):
        out = {}
        for features, label in dataset(files, load_ram=load_ram, nsb_roll=False).train_val_datasets()[1].take(6):
            for i in range(len(label)):
                out[(int(features["event_id"][i]), int(label[i]))] = (np.asarray(features["waveform"][i]), np.asarray(features["true_signal"][i]), int(features["window_start"][i]))
        return out
    stream, cached = rows(False), rows(True)
    common = sorted(set(stream) & set(cached))
    assert len(common) >= 16
    for key in common:
        np.testing.assert_array_equal(stream[key][0], cached[key][0])
        np.testing.assert_array_equal(stream[key][1], cached[key][1])
        assert stream[key][2] == cached[key][2] == 18
    assert next(iter(cached.values()))[1].dtype == np.float32
