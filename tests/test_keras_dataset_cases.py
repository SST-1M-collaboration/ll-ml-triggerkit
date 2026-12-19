"""``triggerkit.data.keras_dataset.train_val_batches`` on the other cases of ``TriggerDataset``: extra event types and their weights, the n_pe channels, the
per-board labels, the true signal, a real noise, the gamma rotations. Where nothing is drawn (a validation without the NSB roll) the batches must be the
arrays of the ``tf.data`` path, feature by feature; where something is drawn (the rotations) the transform is checked on its own."""
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("tensorflow")
from synthetic import write_ctapipe_h5, write_real_raw_h5
from triggerkit.cascade import Fixed, Full
from triggerkit.data import NsbSet, RealNoise, Simulation, TriggerDataset
from triggerkit.data.keras_dataset import _channels, binary_label, board_labels, npe_channels, particle_codes, rotate, train_val_batches
from triggerkit.training import NpeWeighting


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    d = tmp_path_factory.mktemp("cases")
    kw = dict(n_events=12, n_samples=82, pulse_samples=(40, 45), true_signal=True)
    return dict(gamma=[write_ctapipe_h5(d / f"g{i}.h5", seed=i, **kw) for i in range(4)],
                proton=[write_ctapipe_h5(d / f"p{i}.h5", seed=10 + i, **kw) for i in range(4)],
                muon=[write_ctapipe_h5(d / f"m{i}.h5", seed=20 + i, **kw) for i in range(2)],
                nsb=[write_ctapipe_h5(d / f"n{i}.h5", n_events=30, n_samples=82, kind="nsb", seed=30 + i) for i in range(2)],
                real=[write_real_raw_h5(d / f"real{i}.hdf5", n_events=n, seed=i, event_id_start=1000 * (i + 1)) for i, n in enumerate((16, 12))])


def make(tree, types=("gamma", "nsb"), nsb=None, **kw):
    simulation = Simulation(nsb=NsbSet(tree["nsb"]) if nsb is None else nsb, **{name: tree[name] for name in types if name != "nsb"})
    kw.setdefault("nsb_roll", False)
    return TriggerDataset(simulation, train_on=types, batch_size=8, tel_id_only=1, percent_validation=0.5, load_ram=True, **kw)


def assert_same_validation(dataset, expected_keys=(), close=()):
    """The validation of the numpy path is the validation of the tf.data path: the same batches, every feature and the labels, values and types. The ``close``
    features are compared to 1e-5: they come from a matrix product (the p.e. of a board), which numpy and TensorFlow do not sum in the same order."""
    _, reference = dataset.train_val_datasets()
    _, val = train_val_batches(dataset)
    reference = list(reference)
    assert len(reference) == len(val) > 0
    for i, (features, label) in enumerate(reference):
        got_features, got_label = val[i]
        expected_label = np.asarray(label)
        assert got_label.dtype == expected_label.dtype and got_label.shape == expected_label.shape
        np.testing.assert_array_equal(got_label, expected_label)
        assert set(features) == set(got_features), set(features) ^ set(got_features)
        for key in features:
            expected = np.asarray(features[key])
            assert got_features[key].dtype == expected.dtype and got_features[key].shape == expected.shape, (key, got_features[key].dtype, expected.dtype)
            if key in close:
                np.testing.assert_allclose(got_features[key], expected, rtol=1e-5, atol=1e-6, err_msg=key)
            else:
                np.testing.assert_array_equal(got_features[key], expected, err_msg=key)
    for key in expected_keys:
        assert key in val[0][0], key
    return val


def test_extra_types_their_codes_and_their_weights(tree):
    dataset = make(tree, ("gamma", "nsb", "proton", "muon"), negative_weights={"proton": 0.25}, positive_types=("muon",), window=Fixed(12, 50))
    val = assert_same_validation(dataset, ("particle", "particle_weight"))
    particle = np.concatenate([val[i][0]["particle"] for i in range(len(val))])
    label = np.concatenate([val[i][1] for i in range(len(val))])
    assert set(particle) == {0, 1, 2, 3}
    np.testing.assert_array_equal(label, np.isin(particle, (1, 3)).astype(label.dtype))            # gammas and muons (a positive type) against the rest
    # the training holds the same events of each type, with the same labels and weights, as the tf.data one
    train, _ = train_val_batches(dataset)
    reference, _ = dataset.train_val_datasets()
    count = lambda rows: Counter((int(p), int(l), float(w)) for p, l, w in rows)
    got = count((p, l, w) for i in range(len(train)) for p, l, w in zip(train[i][0]["particle"], train[i][1], train[i][0]["particle_weight"]))
    expected = count((p, l, w) for f, lab in reference for p, l, w in zip(np.asarray(f["particle"]), np.asarray(lab).reshape(-1), np.asarray(f["particle_weight"])))
    assert sum(got.values()) == sum(expected.values()) and {key[:2] for key in got} == {key[:2] for key in expected}
    assert {key for key in got if key[0] == 2} == {(2, 0, 0.25)} and {key for key in got if key[0] == 3} == {(3, 1, 1.0)}


@pytest.mark.parametrize("below", ["ignore", "negative"])
def test_the_n_pe_channels(tree, below):
    weighting = NpeWeighting(n_low=20.0, n_high=400.0, below=below, n_max=5000.0)
    assert_same_validation(make(tree, npe_weighting=weighting), ("npe_channels",))
    assert_same_validation(make(tree, ("gamma", "nsb", "proton"), negative_weights={"proton": 0.5}, npe_weighting=weighting, window=Fixed(12, 50)), ("npe_channels", "particle_weight"))


def test_the_board_labels_and_the_board_channels(tree):
    val = assert_same_validation(make(tree, split="board", board_n_pe_min=5.0, targets=("class", "true_image")))
    assert val[0][1].shape == (8, 3)
    val = assert_same_validation(make(tree, split="board", npe_weighting=NpeWeighting(n_low=2.0, n_high=40.0)), ("npe_channels",), close=("npe_channels",))
    assert val[0][0]["npe_channels"].shape == (8, 3, 4)


def test_the_true_signal_is_cut_with_the_window_and_float32(tree):
    val = assert_same_validation(make(tree, targets=("class", "true_signal"), window=Fixed(30, 20)), ("true_signal",))
    features, label = val[0]
    assert features["true_signal"].dtype == np.float32 and features["true_signal"].shape == (8, 432, 20) and features["waveform"].shape == (8, 1, 432, 20)
    assert features["true_signal"][label == 1].max() > 0 and not features["true_signal"][label == 0].any()


def test_a_real_noise_merged_with_the_gammas(tree):
    noise = RealNoise(tree["real"], signal="true-signal", seed=11, simulated_charge_drop=1.0)
    assert_same_validation(make(tree, nsb=noise, targets=("class", "true_signal"), window=Full()), ("true_signal",))


def test_a_callable_weighting_is_computed_by_the_weighting():
    from keras import ops

    weighting = NpeWeighting(shape=lambda n: ops.where(n > 10.0, 1.0, 0.25))
    label, n_pe = np.array([1, 1, 0, 1], np.float32), np.array([5.0, 50.0, np.nan, np.nan], np.float32)
    np.testing.assert_allclose(_channels(weighting, label, n_pe), np.asarray(ops.convert_to_numpy(weighting.channels(label, n_pe))))
    ramp = NpeWeighting(n_low=10.0, n_high=30.0, below="negative")
    got = _channels(ramp, label, n_pe)
    np.testing.assert_allclose(got, np.asarray(ops.convert_to_numpy(ramp.channels(label, n_pe))), rtol=1e-6)
    assert got.dtype == np.float32 and not np.isnan(got).any()                                   # an unknown n_pe weighs 0, it is not a NaN weight


def _batch(n=64, patches=432, pixels=1296, seed=0):
    rng = np.random.default_rng(seed)
    particle = (np.arange(n) % 3).astype(np.int32)                                              # NSB, gamma, proton
    return {"waveform": rng.integers(0, 200, (n, 1, patches, 4)).astype(np.uint16), "pedestal": rng.integers(0, 50, (n, patches)).astype(np.int32),
            "true_image": rng.random((n, patches)).astype(np.float32), "true_signal": rng.random((n, patches, 4)).astype(np.float32),
            "raw_pedestal": rng.random((n, pixels)).astype(np.float32), "particle": particle}, particle.copy()


def test_the_rotation_turns_the_gammas_only_and_every_map_together(tree):
    dataset = make(tree, gamma_rotations=(0, 120, 240))
    patch, pixel = dataset._rotation_index, dataset._pixel_rotation_index
    features, label = _batch()
    features.pop("raw_pedestal")
    before = {key: value.copy() for key, value in features.items()}
    out, _ = rotate(patch, pixel, every_row=False)(features, label, np.random.default_rng(1))
    used = set()
    for row in range(64):
        if label[row] != 1:
            for key in before:
                np.testing.assert_array_equal(out[key][row], before[key][row])                   # the NSB and the protons are not turned
            continue
        which = [r for r in range(3) if np.array_equal(out["true_image"][row], before["true_image"][row][patch[r]])]
        assert len(which) == 1
        table = patch[which[0]]
        np.testing.assert_array_equal(out["waveform"][row, 0], before["waveform"][row, 0][table])    # out[p] = in[table[p]], the convention of the tf.data path
        np.testing.assert_array_equal(out["pedestal"][row], before["pedestal"][row][table])
        np.testing.assert_array_equal(out["true_signal"][row], before["true_signal"][row][table])
        used.add(which[0])
    assert used == {0, 1, 2}
    # a raw r0: 1296 pixels on the waveform and its pedestal, turned with the pixel table; every row with a real noise
    raw, label = _batch()
    raw["waveform"] = np.random.default_rng(2).integers(0, 200, (64, 1, 1296, 4)).astype(np.uint16)
    raw["pedestal"] = raw.pop("raw_pedestal")
    kept = {key: value.copy() for key, value in raw.items()}
    out, _ = rotate(patch, pixel, every_row=True)(raw, label, np.random.default_rng(3))
    for row in range(64):
        which = [r for r in range(3) if np.array_equal(out["true_image"][row], kept["true_image"][row][patch[r]])]
        assert len(which) == 1                                                                   # every row is turned, the NSB too
        np.testing.assert_array_equal(out["waveform"][row, 0], kept["waveform"][row, 0][pixel[which[0]]])
        np.testing.assert_array_equal(out["pedestal"][row], kept["pedestal"][row][pixel[which[0]]])
    with pytest.raises(ValueError, match="pixels"):
        rotate(patch, pixel, every_row=True)({**_batch()[0], "true_image": np.zeros((64, 7), np.float32)}, label, np.random.default_rng(0))


def test_a_rotated_training_keeps_the_events_and_only_turns_the_gammas(tree):
    dataset = make(tree, gamma_rotations=(0, 120, 240), targets=("class", "true_image"))
    train, val = train_val_batches(dataset)
    names = lambda batches: [getattr(t, "__name__", "") for t in batches.transforms]
    assert "rotate_gammas" in names(train) and "rotate_gammas" not in names(val)                  # the validation is not turned
    cache = train.features
    for i in range(len(train)):
        features, label = train[i]
        for row in range(len(label)):
            source = np.flatnonzero((cache["event_id"] == features["event_id"][row]) & (train.labels == label[row]))
            images = cache["true_image"][source]
            if label[row] == 0:
                assert any(np.array_equal(features["waveform"][row], cache["waveform"][s]) for s in source)                 # an NSB row is an event of the split, as it is
            else:
                assert any(np.array_equal(features["true_image"][row], image[table]) for image in images for table in dataset._rotation_index)
    assert_same_validation(dataset)


def test_the_transforms_agree_with_their_definition():
    features, label = _batch()
    features, label = particle_codes(features, label, None)
    out, binary = binary_label({"proton": 0.2}, ())(features, label, None)
    np.testing.assert_array_equal(binary, (label == 1).astype(label.dtype))
    np.testing.assert_allclose(out["particle_weight"], np.where(label == 2, 0.2, 1.0))
    own = __import__("triggerkit.camera.sst1m", fromlist=["x"]).board_own_mask()               # (3, 432)
    boards, board_label = board_labels(72.0)(out, binary, None)
    np.testing.assert_array_equal(board_label, ((binary == 1)[:, None] & (out["true_image"] @ own.T.astype(np.float32) >= 72.0)).astype(binary.dtype))
    assert board_label.shape == (64, 3) and board_label.any() and not board_label.all()
    with_channels, _ = npe_channels(NpeWeighting(n_low=60.0, n_high=90.0), per_board=True)(out, binary, None)
    assert with_channels["npe_channels"].shape == (64, 3, 4)
    np.testing.assert_allclose(with_channels["npe_channels"][..., 2], np.broadcast_to(np.where(binary == 1, 0.0, out["particle_weight"])[:, None], (64, 3)))      # the negatives count as their weight


# ------------------------------------------------------------------------------ events selected: a gate, an upstream trigger
from triggerkit.alignment import Window
from triggerkit.data.keras_dataset import SelectedBatches
from triggerkit.TriggerChain import TriggerChain


@pytest.fixture(scope="module")
def gated_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("selected")
    gamma = [write_ctapipe_h5(d / f"g{i}.h5", n_events=20, seed=i) for i in range(4)]
    nsb = [write_ctapipe_h5(d / "n.h5", n_events=60, kind="nsb", seed=10)]
    gamma82 = [write_ctapipe_h5(d / f"g82_{i}.h5", n_events=20, seed=i + 1, n_samples=82, pulse_samples=(30, 35)) for i in range(2)]
    nsb82 = [write_ctapipe_h5(d / "n82.h5", n_events=20, kind="nsb", seed=11, n_samples=82)]
    return gamma, nsb, gamma82, nsb82


def patch7_chain(gamma, nsb, tau, num_samples=None):
    chain = TriggerChain(gamma, simtel_nsb_path=nsb, num_samples=num_samples)
    chain.add_stage("digital_sum", mode="patch7")
    chain.add_stage("global_max_pooling_2d")
    chain.add_stage("threshold", init_tau=tau, temp=1.0, binary_output=True)
    chain.compile_chain()
    return chain


def test_a_gate_keeps_what_it_fires_on_as_the_tf_data_path_does(gated_files):
    gamma, nsb, _, _ = gated_files
    gate = patch7_chain(gamma, nsb, tau=750.0)                         # the synthetic pulses pass, the NSB baseline does not
    dataset = TriggerDataset(gamma, nsb, batch_size=8, tel_id_only=1, percent_validation=0.5, load_ram=True, gated_by=gate, nsb_roll=False)
    val = assert_same_validation(dataset)                              # the same batches, in the same order
    assert isinstance(val, SelectedBatches) and 0 < val.n_selected < len(val.labels)
    train, _ = train_val_batches(dataset)
    reference, _ = dataset.train_val_datasets()
    for i in range(len(train)):
        features, label = train[i]
        assert len(label) == 8 and dataset.gate_mask(features["waveform"][:, 0].astype(np.uint16), features["pedestal"].astype(np.int32)).all()
    # the training is shuffled: the same number of full batches (the events a gate keeps do not depend on the order)
    assert len(train) == sum(1 for _ in reference) > 0


def test_a_rolled_nsb_is_selected_again_at_every_epoch_and_keras_follows(gated_files):
    import keras

    gamma, nsb, _, _ = gated_files
    gate = patch7_chain(gamma, nsb, tau=704.0)                         # just above the NSB baseline (7 patches of 100): a part of the NSB passes, which one depends on the roll
    dataset = TriggerDataset(gamma, nsb, batch_size=4, tel_id_only=1, percent_validation=0.5, load_ram=True, gated_by=gate, nsb_roll=True)

    def pack(features, label, rng):
        return features["waveform"].reshape(len(label), -1).astype(np.float32) / 4096.0, np.asarray(label, np.float32).reshape(-1, 1)

    train, val = train_val_batches(dataset, pack=pack)
    plain, _ = train_val_batches(dataset)
    seen = []
    for epoch in range(3):
        rows = [plain[i] for i in range(len(plain))]
        for features, label in rows:
            assert dataset.gate_mask(features["waveform"][:, 0].astype(np.uint16), features["pedestal"].astype(np.int32)).all()      # the ROLLED event passes the gate
        seen.append((plain.n_selected, len(plain)))
        assert len(plain) == plain.n_selected // 4
        plain.on_epoch_end(); plain.on_epoch_end()                     # Keras calls it twice between two epochs: one new epoch
        assert plain.epoch == epoch + 1
    first = [val[i][0].sum() for i in range(len(val))]
    val.on_epoch_end()
    assert first == [val[i][0].sum() for i in range(len(val))]         # the validation: the same rolls and the same selection at every pass
    model = keras.Sequential([keras.Input((432 * 50,)), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    history = model.fit(train, validation_data=val, epochs=3, verbose=0).history
    assert len(history["loss"]) == 3 and np.isfinite(history["loss"]).all() and np.isfinite(history["val_loss"]).all()


def test_a_window_aligned_on_the_upstream_trigger(gated_files):
    _, _, gamma82, nsb82 = gated_files
    upstream = patch7_chain(gamma82, nsb82, tau=730.0, num_samples=50)
    simulation = Simulation(gamma=gamma82, nsb=NsbSet(nsb82, align="given", at=22, n_simulated=1000, made_by=dict(trigger="digital_sum", threshold=730.0)))
    dataset = TriggerDataset(simulation, batch_size=8, tel_id_only=1, percent_validation=0.5, load_ram=True, window=Window(16, 4), align_with=upstream,
                             observe=Fixed(16, 50), nsb_roll=False)
    val = assert_same_validation(dataset, ("t_trig", "window_start"))
    features, label = val[0]
    assert features["waveform"].shape == (8, 1, 432, 16)
    gammas = np.concatenate([val[i][1] for i in range(len(val))]) == 1
    start = np.concatenate([val[i][0]["window_start"] for i in range(len(val))])
    trig = np.concatenate([val[i][0]["t_trig"] for i in range(len(val))])
    np.testing.assert_array_equal(start[gammas], trig[gammas] - 4)                     # the trigger sample sits 4 samples into the window
    assert (trig[~gammas] == 22).all() and (start[~gammas] == 18).all()                # the NSB was aligned already: cut at 22 - 4
    # an upstream that never fires: every gamma is dropped, the NSB (given) stays
    quiet = patch7_chain(gamma82, nsb82, tau=5000.0, num_samples=50)
    simulation = Simulation(gamma=gamma82, nsb=NsbSet(nsb82, align="given", at=22, n_simulated=1000, made_by=dict(trigger="digital_sum")))
    dropped = TriggerDataset(simulation, batch_size=4, tel_id_only=1, percent_validation=0.5, load_ram=True, window=Window(16, 4), align_with=quiet,
                             observe=Fixed(16, 50), nsb_roll=False)
    train, _ = train_val_batches(dropped)
    labels = np.concatenate([train[i][1] for i in range(len(train))])
    assert len(labels) > 0 and (labels == 0).all()


def test_a_gate_with_a_fixed_window_cuts_after_the_gate(gated_files):
    _, _, gamma82, nsb82 = gated_files
    gate = patch7_chain(gamma82, nsb82, tau=730.0)                     # sees the whole 82 samples
    dataset = TriggerDataset(gamma82, nsb82, batch_size=4, tel_id_only=1, percent_validation=0.5, load_ram=True, gated_by=gate, window=Fixed(20, 30), nsb_roll=False)
    val = assert_same_validation(dataset, ("t_trig", "window_start"))
    assert val[0][0]["waveform"].shape == (4, 1, 432, 30) and set(val[0][0]["window_start"]) == {20}
