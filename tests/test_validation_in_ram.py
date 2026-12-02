"""The validation read from RAM is mixed, the NSB of the validation can be given as its own files, ExactMetrics says when it has nothing to compare.

Found by running ``examples/train_boards_triggerless.py`` on a real dataset: with ``load_ram=True`` the validation cache kept the order of loading (every gamma file, then the NSB), the
first 300 batches that ``ExactMetrics`` reads held no NSB, and the AUC was NaN at every epoch without a word.
"""
import warnings

import numpy as np
import pytest

pytest.importorskip("tensorflow")
from synthetic import write_ctapipe_h5
from triggerkit.data import NsbSet, Simulation, TriggerDataset


def _files(tmp_path, n_gamma=8, n_nsb=4):
    gamma = [write_ctapipe_h5(tmp_path / f"g{i}.h5", n_events=10, seed=i) for i in range(n_gamma)]
    nsb = [write_ctapipe_h5(tmp_path / f"n{i}.h5", n_events=40, kind="nsb", seed=20 + i) for i in range(n_nsb)]
    return gamma, nsb


def test_the_validation_cache_in_ram_is_mixed_from_its_first_batches(tmp_path):
    gamma, nsb = _files(tmp_path, n_gamma=48, n_nsb=1)                 # as the real dataset: many gamma files, ONE NSB file, which the reader only reaches when the gammas are nearly over
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.5, load_ram=True)
    _, val = ds.train_val_datasets()
    labels = []
    for _, label in val.take(3):                                       # 24 events: in the order of loading they were all gammas, and ExactMetrics(batches=300) never met an NSB
        labels += list(np.asarray(label).reshape(-1))
    assert len(labels) == 24 and 0 in labels, labels


def test_the_validation_in_ram_is_the_same_events_at_every_pass(tmp_path):
    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True)
    _, val = ds.train_val_datasets()
    first = [np.asarray(label).reshape(-1) for _, label in val]
    second = [np.asarray(label).reshape(-1) for _, label in val]
    assert len(first) == len(second) > 0
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_the_nsb_of_the_validation_can_be_given_as_its_own_files(tmp_path):
    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb[:2], val=nsb[2:3])), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=False)
    train, val = ds.split_nsb_files()
    assert train == nsb[:2] and val == nsb[2:3]                       # the third file of the four is neither: it stays for the statistics
    assert ds.nsb_files == nsb[:2]                                    # what ``Simulation.files("nsb")`` and the counts of the training read


def test_the_nsb_validation_files_are_checked_like_the_training_ones(tmp_path):
    gamma, nsb = _files(tmp_path)
    bad = tmp_path / "empty.h5"
    bad.write_text("not an hdf5 file")
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb[:2], val=[str(bad)])), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=False)
    with pytest.raises((OSError, ValueError)):
        ds.train_val_datasets()


def test_a_nsb_validation_and_split_nsb_are_two_ways_to_say_the_same_thing(tmp_path):
    gamma, nsb = _files(tmp_path)
    with pytest.raises(ValueError, match="split_nsb"):
        TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb[:2], val=nsb[2:])), batch_size=8, tel_id_only=1, split_nsb=True, load_ram=False)


def test_a_file_cannot_train_and_validate(tmp_path):
    _, nsb = _files(tmp_path)
    with pytest.raises(ValueError, match="both for training and for validation"):
        NsbSet(nsb[:2], val=nsb[1:3])


class Batches(list):
    def take(self, n):
        return self[:n]


def test_exact_metrics_says_when_a_split_has_no_negative():
    from triggerkit.training.exact_metrics import ExactMetrics

    class Stub:
        def predict_on_batch(self, x):
            return {"trigger": np.asarray(x)}

    callback = ExactMetrics(None, None, batches=3)
    callback.set_model(Stub())
    with pytest.warns(RuntimeWarning, match="negatives"):
        out = callback._score(Batches([(np.arange(4.0)[:, None], {"trigger": np.ones((4, 1))}) for _ in range(3)]))          # three batches of positives only
    assert np.isnan(out["all"][0]) and out["n"] == 12


def test_exact_metrics_is_silent_when_both_classes_are_there():
    from triggerkit.training.exact_metrics import ExactMetrics

    class Stub:
        def predict_on_batch(self, x):
            return {"trigger": np.asarray(x)}

    labels = np.array([[1.0], [1.0], [0.0], [0.0]])
    callback = ExactMetrics(None, None, batches=1)
    callback.set_model(Stub())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = callback._score(Batches([(np.array([[3.0], [2.0], [1.0], [0.0]]), {"trigger": labels})]))
    assert out["all"][0] == 1.0


def test_a_dataset_read_from_ram_tells_keras_how_many_batches_it_has(tmp_path):
    """The filter that drops the last short batch made the cardinality UNKNOWN, and Keras warned "Your input ran out of data" at the end of every epoch."""
    from triggerkit.cascade import Fixed

    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True, window=Fixed(0, 16))
    for split in ds.train_val_datasets():
        n = int(split.cardinality())
        assert n > 0 and n == sum(1 for _ in split), n                  # the announced number of batches is the number read (tf.data checks it too)


def test_a_streamed_dataset_still_has_an_unknown_cardinality(tmp_path):
    from triggerkit.cascade import Fixed

    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=False, window=Fixed(0, 16))
    train, _ = ds.train_val_datasets()
    assert int(train.cardinality()) < 0                                 # not known before reading: nothing is claimed


def test_train_val_datasets_prints_what_each_split_holds(tmp_path, capsys):
    from triggerkit.cascade import Fixed

    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb[:3], val=nsb[3:])), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=True, window=Fixed(0, 16))
    train, val = ds.train_val_datasets()
    printed = capsys.readouterr().out
    assert "TriggerDataset: what each split holds" in printed and "gamma" in printed and "nsb" in printed
    for name, split in (("train", train), ("val", val)):
        read = {"gamma": 0, "nsb": 0}
        for features, _ in split:
            particle = features["particle"].numpy().reshape(-1)
            read["gamma"] += int((particle == 1).sum()); read["nsb"] += int((particle == 0).sum())
        counted = ds._splits[name]["events"]
        assert sum(counted.values()) == sum(read.values()), name                              # full batches only, as the training reads them
        if name == "val":
            assert counted == {k: v for k, v in read.items() if v}                            # the validation: the same events at every pass
        else:
            assert all(abs(counted.get(k, 0) - v) < 8 for k, v in read.items())               # the training is reshuffled: the dropped short batch differs, by less than a batch
    assert ds._splits["train"]["files"]["nsb"] == nsb[:3] and ds._splits["val"]["files"]["nsb"] == nsb[3:]
    assert ds.summary() in printed                                    # a second call gives the same table, from the kept counts


def test_a_streamed_split_is_not_counted(tmp_path, capsys):
    from triggerkit.cascade import Fixed

    gamma, nsb = _files(tmp_path)
    ds = TriggerDataset(Simulation(gamma=gamma, nsb=NsbSet(nsb)), batch_size=8, tel_id_only=1, percent_validation=0.25, load_ram=False, window=Fixed(0, 16))
    ds.train_val_datasets()
    printed = capsys.readouterr().out
    assert "?" in printed and "not counted" in printed
