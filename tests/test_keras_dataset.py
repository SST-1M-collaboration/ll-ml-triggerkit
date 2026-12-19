"""``triggerkit.data.keras_dataset``: the batches of a split without ``tf.data``, a ``keras.utils.PyDataset`` on numpy arrays.

It replaced the ``tf.data`` path of ``TriggerDataset`` (same files, caps, window, order of the validation): it rolls only the NSB, and refuses what it does
not cover."""
import numpy as np
import pytest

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


def test_a_training_epoch_reads_every_event_of_the_split_once(tmp_path):
    """The order is shuffled; the events of an epoch are the events of the split, each once. (The equality with the removed tf.data path, batch for batch
    on the validation, was tested at commit 715328c, the last one that had both.)"""
    from collections import Counter

    train, _ = _dataset(tmp_path, nsb_roll=False).train_val_datasets()
    # the event ids start again in every file: the events are counted, not listed
    cached = Counter(zip(train.features["event_id"].tolist(), train.labels.tolist()))
    got = Counter((int(e), int(l)) for i in range(len(train)) for e, l in zip(train[i][0]["event_id"], train[i][1]))
    assert got == cached                                     # no window: the last, short batch is kept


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


def test_a_split_that_does_not_fill_a_batch_is_refused():
    with pytest.raises(ValueError, match="one batch"):
        NumpyBatches(*_arrays(n=4), 8)


def test_a_script_written_for_tf_data_still_runs(tmp_path):
    """A training script written before the tf.data pipeline was removed, unchanged: ``train_val_datasets()``, a packer written with TensorFlow operations,
    ``.map(pack, num_parallel_calls=tf.data.AUTOTUNE)``, ``.take``, ``.numpy()`` on the features, ``fit``. It needs TensorFlow (its own packer does); the
    same script with a numpy packer needs no backend in particular."""
    import keras

    tf = pytest.importorskip("tensorflow")
    if keras.backend.backend() != "tensorflow":
        pytest.skip("a script whose packer is written with TensorFlow operations runs under the TensorFlow backend")

    def pack(features, label):
        wf = tf.reshape(tf.cast(features["waveform"], tf.float32), (-1, 432 * 16)) / 4096.0
        return wf, tf.cast(tf.reshape(label, (-1, 1)), tf.float32)

    ds = _dataset(tmp_path, window=Fixed(12, 16), nsb_roll=True)
    raw_train, raw_val = ds.train_val_datasets()
    for features, label in raw_val.take(1):
        assert features["waveform"].numpy().shape == (8, 1, 432, 16) and label.numpy().shape == (8,)        # .numpy(), as on a tensor
    train_ds, val_ds = (d.map(pack, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE) for d in (raw_train, raw_val))
    model = keras.Sequential([keras.Input((432 * 16,)), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    history = model.fit(train_ds, validation_data=val_ds, epochs=2, verbose=0).history
    assert len(history["loss"]) == 2 and np.isfinite(history["val_loss"]).all()
    assert sum(len(y) for _, y in val_ds) == 8 * len(raw_val)                                                # iterated like a dataset


def test_the_arrays_of_a_batch_are_numpy_arrays_with_a_numpy_method():
    from triggerkit.data.keras_dataset import BatchArray

    features, labels = _arrays()
    batch_features, batch_labels = NumpyBatches(features, labels, 8)[0]
    assert isinstance(batch_features["waveform"], np.ndarray) and isinstance(batch_features["waveform"], BatchArray)
    plain = batch_features["waveform"].numpy()
    assert type(plain) is np.ndarray and np.shares_memory(plain, batch_features["waveform"]) and type(batch_labels.numpy()) is np.ndarray
    np.testing.assert_array_equal(plain, features["waveform"][:8])


def test_a_selection_that_does_not_fill_a_batch_is_refused():
    """Keras would only say "The PyDataset has length 0": the loader says how many events passed."""
    from triggerkit.data.keras_dataset import SelectedBatches

    features, labels = _arrays()

    def nothing_passes(waveform, pedestal, label):
        return np.zeros(len(label), dtype=bool), None, None, None

    with pytest.raises(ValueError, match="0 of the 40 event"):
        SelectedBatches(features, labels, 8, select=nothing_passes)
