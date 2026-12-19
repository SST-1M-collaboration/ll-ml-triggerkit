"""``triggerkit.data.keras_dataset`` (exploratory, branch keras-pure): the batches of a split without ``tf.data``, a ``keras.utils.PyDataset`` on numpy arrays.

It must give the SAME events as the ``tf.data`` path of ``TriggerDataset`` (same files, caps, window, order of the validation), roll only the NSB, and refuse
what it does not cover."""
import numpy as np
import pytest

pytest.importorskip("tensorflow")
from synthetic import write_ctapipe_h5
from triggerkit.cascade import Fixed
from triggerkit.data import NsbSet, Simulation, TriggerDataset
from triggerkit.data.keras_dataset import NumpyBatches, nsb_roll, particle_codes, train_val_batches


def _files(tmp_path, n_gamma=8, n_nsb=2):
    gamma = [write_ctapipe_h5(tmp_path / f"g{i}.h5", n_events=10, seed=i) for i in range(n_gamma)]
    nsb = [write_ctapipe_h5(tmp_path / f"n{i}.h5", n_events=40, kind="nsb", seed=20 + i) for i in range(n_nsb)]
    return gamma, nsb


def _dataset(tmp_path, **kw):
    gamma, nsb = _files(tmp_path)
    return TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True,
                          **{"targets": ("class", "true_image"), **kw})


def _arrays(n=40, p=6, s=5, seed=0):
    rng = np.random.default_rng(seed)
    features = {"waveform": rng.integers(0, 4000, (n, 1, p, s)).astype(np.uint16), "pedestal": rng.integers(0, 300, (n, p)).astype(np.int32),
                "true_image": rng.random((n, p)).astype(np.float32), "event_id": np.arange(n, dtype=np.int64)}
    return features, (np.arange(n) % 2).astype(np.int32)


@pytest.mark.parametrize("window", [None, Fixed(12, 16)])
def test_same_batches_as_tf_data_on_the_validation(tmp_path, window):
    """Without the roll (its random numbers are not TensorFlow's) the validation batches are the same arrays, in the same order."""
    ds = _dataset(tmp_path, window=window, nsb_roll=False)
    _, reference = ds.train_val_datasets()
    _, val = train_val_batches(ds)
    reference = list(reference)
    assert len(reference) == len(val) > 0
    for i, (features, label) in enumerate(reference):
        got_features, got_label = val[i]
        np.testing.assert_array_equal(np.asarray(label), got_label)
        assert set(features) == set(got_features)
        for key in features:
            expected = np.asarray(features[key])
            assert got_features[key].dtype == expected.dtype and got_features[key].shape == expected.shape, key
            np.testing.assert_array_equal(expected, got_features[key], err_msg=key)


def test_same_events_as_tf_data_in_the_training(tmp_path):
    """The training is shuffled differently, and drops another short batch: the events of the split are the same set."""
    ds = _dataset(tmp_path, nsb_roll=False)
    train, _ = train_val_batches(ds)
    reference, _ = ds.train_val_datasets()
    from collections import Counter
    # the event ids start again in every file: the events are counted, not listed
    cached = Counter(zip(train.features["event_id"].tolist(), train.labels.tolist()))
    seen = Counter((int(e), int(l)) for features, label in reference for e, l in zip(np.asarray(features["event_id"]), np.asarray(label).reshape(-1)))
    assert seen == cached                                    # no window: the tf.data path keeps the last, short batch
    got = Counter((int(e), int(l)) for i in range(len(train)) for e, l in zip(train[i][0]["event_id"], train[i][1]))
    assert got == cached                                     # an epoch reads every event once


def test_the_roll_turns_the_nsb_only_and_every_map_together():
    features, labels = _arrays(n=16)
    before = {key: value.copy() for key, value in features.items()}
    out, _ = nsb_roll(features, labels, np.random.default_rng(3))
    shifts = set()
    for row in range(16):
        if labels[row] == 1:
            for key in before:
                np.testing.assert_array_equal(out[key][row], before[key][row])
            continue
        match = [k for k in range(6) if np.array_equal(out["pedestal"][row], np.roll(before["pedestal"][row], k))]
        assert len(match) == 1
        np.testing.assert_array_equal(out["waveform"][row, 0], np.roll(before["waveform"][row, 0], match[0], axis=0))
        np.testing.assert_array_equal(out["true_image"][row], np.roll(before["true_image"][row], match[0]))
        shifts.add(match[0])
    assert len(shifts) > 1                                             # each NSB row has its own shift


def test_shuffle_is_a_new_order_at_every_epoch_and_reproducible():
    features, labels = _arrays()

    def epochs(seed):
        batches = NumpyBatches({key: value.copy() for key, value in features.items()}, labels, 8, shuffle=True, seed=seed)
        out = []
        for _ in range(2):
            out.append(np.concatenate([batches[i][0]["event_id"] for i in range(len(batches))]))
            batches.on_epoch_end()
        return out

    first, second = epochs(1), epochs(1)
    assert sorted(first[0]) == sorted(first[1]) == list(range(40))                # every event, once
    assert not np.array_equal(first[0], first[1])                                 # another order at the next epoch
    np.testing.assert_array_equal(first[0], second[0]); np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0], epochs(2)[0])


def test_a_validation_is_the_same_at_every_pass_and_the_cache_is_not_written():
    features, labels = _arrays()
    kept = {key: value.copy() for key, value in features.items()}
    batches = NumpyBatches(features, labels, 8, shuffle=False, seed=5, transforms=[nsb_roll, particle_codes])
    first = [batches[i] for i in range(len(batches))]
    batches.on_epoch_end()
    for i, (f, l) in enumerate(first):
        again, again_label = batches[i]
        np.testing.assert_array_equal(l, again_label)
        for key in f:
            np.testing.assert_array_equal(f[key], again[key])
        np.testing.assert_array_equal(f["particle"], l)
    for key in kept:
        np.testing.assert_array_equal(features[key], kept[key])                   # the roll wrote in the batch, not in the arrays of the split
    assert len(batches) == 5 and first[0][0]["waveform"].shape == (8, 1, 6, 5)
    short = NumpyBatches(features, labels, 16, drop_remainder=False)
    assert len(short) == 3 and len(short[2][1]) == 8 and len(NumpyBatches(features, labels, 16)) == 2


def test_keras_trains_on_the_batches(tmp_path):
    """``model.fit`` takes the PyDataset as it is, with a pack function in numpy and worker threads."""
    import keras

    def pack(features, label, rng):
        return features["waveform"].reshape(len(label), -1).astype(np.float32) / 4096.0, np.asarray(label, np.float32).reshape(-1, 1)

    ds = _dataset(tmp_path, window=Fixed(12, 16), nsb_roll=True)
    train, val = train_val_batches(ds, pack=pack, workers=2)
    model = keras.Sequential([keras.Input((432 * 16,)), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    history = model.fit(train, validation_data=val, epochs=2, verbose=0).history
    assert len(history["loss"]) == 2 and np.isfinite(history["val_loss"]).all()
    assert train.epoch >= 2                                                        # Keras told the dataset when the epochs ended: new orders were drawn


def test_what_is_not_covered_is_refused(tmp_path):
    gamma, nsb = _files(tmp_path)
    simulation = Simulation(gamma=gamma, nsb=NsbSet(nsb))
    with pytest.raises(NotImplementedError, match="load_ram"):
        train_val_batches(TriggerDataset(simulation, batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=False))
    gated = TriggerDataset(simulation, batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True)
    gated.gated_by = [object()]                                        # a gate drops events: the batches of an epoch are not known in advance
    with pytest.raises(NotImplementedError, match="gated_by"):
        train_val_batches(gated)
    with pytest.raises(ValueError, match="one batch"):
        NumpyBatches(*_arrays(n=4), 8)


def _gather_roll(features, label, shifts):
    """The definition, written as a gather: for an NSB row, out[p] = in[(p - shift) mod P] on the pixel axis of every per-pixel array."""
    out = {key: value.copy() for key, value in features.items()}
    n_pix = features["waveform"].shape[2]
    for row, shift in zip(np.flatnonzero(label == 0), shifts):
        index = (np.arange(n_pix) - shift) % n_pix
        out["waveform"][row] = features["waveform"][row][:, index]
        for key in ("pedestal", "true_image", "peak_time", "true_signal"):
            if key in features:
                out[key][row] = features[key][row][index]
    return out


def test_the_roll_is_the_gather_it_replaces_for_every_per_pixel_array():
    features, labels = _arrays(n=32, p=9, s=4)
    rng = np.random.default_rng(1)
    features["peak_time"] = rng.random((32, 9)).astype(np.float32)
    features["true_signal"] = rng.random((32, 9, 4)).astype(np.float16)
    shifts = np.random.default_rng(7).integers(0, 9, size=int((labels == 0).sum()))          # the draws nsb_roll makes from the same generator
    expected = _gather_roll(features, labels, shifts)
    out, out_label = nsb_roll({key: value.copy() for key, value in features.items()}, labels, np.random.default_rng(7))
    assert out_label is labels and set(out) == set(expected)
    for key in expected:
        assert out[key].dtype == features[key].dtype and out[key].shape == features[key].shape, key
        np.testing.assert_array_equal(out[key], expected[key], err_msg=key)
    np.testing.assert_array_equal(out["event_id"], features["event_id"])                      # what is not per pixel does not move


def test_the_roll_without_nsb_and_with_a_zero_shift_changes_nothing():
    features, _ = _arrays(n=8)
    before = {key: value.copy() for key, value in features.items()}
    out, _ = nsb_roll(features, np.ones(8, np.int32), np.random.default_rng(0))                # only gammas
    for key in before:
        np.testing.assert_array_equal(out[key], before[key])

    class Zeros:
        def integers(self, low, high, size):
            return np.zeros(size, dtype=np.int64)

    out, _ = nsb_roll(features, np.zeros(8, np.int32), Zeros())                                # only NSB, every shift 0
    for key in before:
        np.testing.assert_array_equal(out[key], before[key])


def test_the_shifts_cover_the_camera_and_differ_from_a_batch_and_an_epoch_to_the_next():
    n, p = 512, 12
    features = {"waveform": np.tile(np.arange(p, dtype=np.uint16)[None, None, :, None], (n, 1, 1, 2)), "pedestal": np.tile(np.arange(p, dtype=np.int32), (n, 1))}
    batches = NumpyBatches(features, np.zeros(n, np.int32), 64, shuffle=True, seed=3, transforms=[nsb_roll])

    def shifts():
        return np.stack([batches[i][0]["pedestal"][:, 0] for i in range(len(batches))])      # (batches, 64): the pixel that came to place 0 gives the shift

    first = shifts()
    assert set(np.unique(first)) == set(range(p))                                             # every shift is drawn
    assert not np.array_equal(first[0], first[1])                                             # another draw in the next batch
    np.testing.assert_array_equal(first, shifts())                                            # the same batch read twice is the same
    batches.on_epoch_end()
    assert not np.array_equal(first, shifts())                                                # another epoch, other shifts
    waveform, pedestal = batches[0][0]["waveform"], batches[0][0]["pedestal"]
    np.testing.assert_array_equal(waveform[:, 0, :, 0], pedestal)                             # the waveform and the pedestal of a row turned together


def test_a_shuffled_epoch_does_not_write_in_the_split_and_keeps_the_types():
    features, labels = _arrays()
    kept, kept_labels = {key: value.copy() for key, value in features.items()}, labels.copy()
    batches = NumpyBatches(features, labels, 8, shuffle=True, seed=2, transforms=[nsb_roll, particle_codes])
    for _ in range(2):
        for i in range(len(batches)):
            got, got_label = batches[i]
            got["waveform"][:] = 0; got_label[:] = 9                                           # a model (or a transform) that writes in its batch
            for key in kept:
                assert got[key].dtype == kept[key].dtype, key
        batches.on_epoch_end()
    for key in kept:
        np.testing.assert_array_equal(features[key], kept[key])
    np.testing.assert_array_equal(labels, kept_labels)


def test_batches_built_by_threads_are_those_built_one_after_the_other():
    """A batch depends only on (seed, epoch, index): worker threads, in any order, give the same batches."""
    from concurrent.futures import ThreadPoolExecutor

    features, labels = _arrays(n=640)
    batches = NumpyBatches(features, labels, 16, shuffle=True, seed=4, transforms=[nsb_roll, particle_codes])
    for _ in range(2):
        sequential = [batches[i] for i in range(len(batches))]
        with ThreadPoolExecutor(8) as pool:
            threaded = list(pool.map(batches.__getitem__, reversed(range(len(batches)))))[::-1]
        for (a, la), (b, lb) in zip(sequential, threaded):
            np.testing.assert_array_equal(la, lb)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        batches.on_epoch_end()


def test_the_transforms_run_in_order_and_the_last_one_may_pack():
    features, labels = _arrays()
    seen = []

    def first(f, l, rng):
        seen.append("first")
        return {**f, "mark": np.ones(len(l))}, l

    def pack(f, l, rng):
        seen.append("pack")
        assert "mark" in f and "particle" in f
        return f["waveform"].astype(np.float32), {"trigger": l.astype(np.float32)}

    x, y = NumpyBatches(features, labels, 8, transforms=[first, particle_codes, pack])[0]
    assert seen == ["first", "pack"] and x.dtype == np.float32 and x.shape == (8, 1, 6, 5) and set(y) == {"trigger"}


def test_an_index_outside_the_epoch_is_refused():
    batches = NumpyBatches(*_arrays(), 8)
    with pytest.raises(IndexError):
        batches[len(batches)]
    with pytest.raises(IndexError):
        batches[-1]


def test_the_split_matches_the_caps_and_the_window_of_the_dataset(tmp_path):
    """The caps, the validation share and the window of TriggerDataset are those of the batches: counted against what the tf.data path reads."""
    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True, window=Fixed(12, 16),
                        max_gamma_samples_train=40, max_nsb_samples_train=24, max_nsb_samples_val=16, nsb_roll=False)
    train, val = train_val_batches(ds)
    reference_train, reference_val = ds.train_val_datasets()
    for batches, reference in ((train, reference_train), (val, reference_val)):
        expected = np.concatenate([np.asarray(label).reshape(-1) for _, label in reference])
        assert len(batches) * 8 == len(expected) and batches.drop_remainder
        assert int((batches.labels == 1).sum()) >= int((expected == 1).sum()) and int((batches.labels == 0).sum()) >= int((expected == 0).sum())
        assert batches.features["waveform"].shape[1:] == (1, 432, 16)
        assert set(np.unique(batches.features["window_start"])) == {12} and set(np.unique(batches.features["t_trig"])) == {-1}
    assert int((train.labels == 1).sum()) == 40 and int((train.labels == 0).sum()) == 24 and int((val.labels == 0).sum()) == 16


def test_the_ram_arrays_of_the_reader_are_the_cache_of_its_tf_data(tmp_path):
    from triggerkit.FileIO.FileOpenerCTAO import AsyncFileOpenerProcess, SimTelTFDataset, SimTelTFDatasetConfig

    gamma, nsb = _files(tmp_path, n_gamma=3, n_nsb=1)

    def reader(**kw):
        return SimTelTFDataset(gamma, nsb, AsyncFileOpenerProcess, SimTelTFDatasetConfig(batch_size=8, load_ram=True, repeat=False, shuffle_samples=False, permute_cache=True, **kw))

    one, two = reader(), reader()
    features, labels = one.ram_arrays()
    assert one.ram_arrays()[1] is labels and one.n_cached_events == len(labels) == 70          # read once, kept
    streamed = [(np.asarray(f["event_id"]), np.asarray(l)) for f, l in two.dataset()]
    np.testing.assert_array_equal(np.concatenate([l for _, l in streamed]), labels)
    np.testing.assert_array_equal(np.concatenate([e for e, _ in streamed]), features["event_id"])
    with pytest.raises(ValueError, match="load_ram"):
        SimTelTFDataset(gamma, nsb, AsyncFileOpenerProcess, SimTelTFDatasetConfig(load_ram=False)).ram_arrays()
