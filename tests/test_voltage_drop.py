"""The voltage drop of the SiPMs in the merge of simulated showers on real pedestal events (``triggerkit.camera.voltage_drop``, ``RealNoise``, ``triggerkit-merge``).

These tests run with sst1mpipe's model (the other test files get a charge drop of 1: ``conftest.unit_charge_drop``)."""
import os
import warnings

import h5py
import numpy as np
import pytest

from synthetic import write_real_raw_h5
from triggerkit.camera import sst1m, voltage_drop
from triggerkit.data import RealNoise
from triggerkit.data.real_noise import NoisePool, shift_signal
from triggerkit.tools import merge

N_PIXELS = sst1m.N_PIXELS
SIMTEL, FITS = os.environ.get("TRIGGERKIT_TEST_SIMTEL"), os.environ.get("TRIGGERKIT_TEST_FITS")
RAW = "r0/event/telescope/tel_001"


def sst1mpipe_charge_drop(tel_id, variance):
    """sst1mpipe's own number, asked directly (not through triggerkit)."""
    from sst1mpipe.utils.nsb_tools import SiPMVoltageDropModel
    from sst1mpipe.utils.utils import get_subarray
    return SiPMVoltageDropModel(subarray=get_subarray()).charge_drop(tel_id, np.asarray(variance, dtype=float))


def noisy_real_file(path, sigma_of_event, *, n_samples=20, seed=0, off_pixels=(), tel_id=22):
    """A converted real file of pedestal events whose pixel noise is set per event: ``sigma_of_event`` ``(n_events, 1296)`` (ADC, std of the samples)."""
    sigma_of_event = np.asarray(sigma_of_event, dtype=float)
    write_real_raw_h5(path, n_events=len(sigma_of_event), n_samples=n_samples, seed=seed, off_pixels=off_pixels, pedestal=2000.0)
    rng = np.random.default_rng(seed + 100)
    with h5py.File(path, "r+") as f:
        raw, real = f[RAW][()], f["real/event/telescope/tel_001"][()]
        pixels = np.rint(2000 + rng.normal(0, 1, raw["waveform"].shape) * sigma_of_event[:, :, None])
        pixels[:, list(off_pixels)] = 2000
        raw["waveform"] = np.clip(pixels, 0, 4095).astype(np.uint16)
        real["tel_id"] = tel_id
        del f[RAW], f["real/event/telescope/tel_001"]
        f[RAW], f["real/event/telescope/tel_001"] = raw, real
    return str(path)


# ------------------------------------------------------------------------------------------------------------------------------ the numbers
def test_the_chunks_are_100_consecutive_events_and_the_rest_joins_the_last():
    assert voltage_drop.chunk_slices(0) == []
    assert voltage_drop.chunk_slices(50) == [slice(0, 50)] and voltage_drop.chunk_slices(199) == [slice(0, 199)]            # fewer than two chunks: one
    assert voltage_drop.chunk_slices(200) == [slice(0, 100), slice(100, 200)]
    assert voltage_drop.chunk_slices(871) == [slice(100 * k, 100 * k + 100) for k in range(7)] + [slice(700, 871)]          # a night file: 8 chunks, the 71 events left in the last
    covered = np.concatenate([np.arange(871)[part] for part in voltage_drop.chunk_slices(871)])
    assert np.array_equal(covered, np.arange(871))                                                                           # every event in exactly one chunk


def test_the_variance_is_the_square_of_the_mean_std_per_event_as_sst1mpipe():
    rng = np.random.default_rng(1)
    waveforms = rng.normal(400, 1, (40, N_PIXELS, 50)) * 1.0
    waveforms[20:] = 400 + (waveforms[20:] - 400) * 5                                 # the noise changes between events: the two definitions then differ
    stds = np.stack([voltage_drop.event_std(w) for w in waveforms])
    np.testing.assert_allclose(stds, waveforms.std(axis=2), rtol=1e-5)
    v = voltage_drop.variance(stds)
    np.testing.assert_allclose(v, waveforms.std(axis=2).mean(axis=0) ** 2, rtol=1e-5)
    assert not np.allclose(v, waveforms.std(axis=2).__pow__(2).mean(axis=0), rtol=0.05)   # NOT the mean of the variances
    # a pixel flagged without data in some events is measured on the others; flagged in all of them, it has no variance
    off = np.zeros((40, N_PIXELS), bool)
    off[:20, 7], off[:, 9] = True, True
    masked = voltage_drop.variance(stds, off)
    np.testing.assert_allclose(masked[7], stds[20:, 7].mean() ** 2, rtol=1e-6)
    assert np.isnan(masked[9]) and np.array_equal(np.delete(masked, [7, 9]), np.delete(v, [7, 9]))


def test_the_charge_drop_is_the_one_of_sst1mpipe_inside_its_range_and_nan_outside():
    for tel_id, inside, outside in ((21, [0.0, 23.5, 30.8, 74.0], [74.3, 80.0, 100.0]), (22, [0.0, 40.1, 56.2, 221.0, 339.9], [340.0, 400.0, 600.0])):
        np.testing.assert_allclose(voltage_drop.charge_drop(tel_id, inside), sst1mpipe_charge_drop(tel_id, inside), rtol=1e-12)
        assert np.isnan(voltage_drop.charge_drop(tel_id, outside)).all()
        assert not np.isnan(sst1mpipe_charge_drop(tel_id, outside)).any()             # sst1mpipe extrapolates there (the reason for the NaN here) ...
    assert sst1mpipe_charge_drop(21, 80.0) < 0                                         # ... down to a negative charge
    assert np.isnan(voltage_drop.charge_drop(22, [np.nan, 50.0])[0])
    # the values the study was made with (sst1mpipe 0.32.0a2): a change of the model shows here
    np.testing.assert_allclose(voltage_drop.charge_drop(22, [56.2, 221.0]), [0.948, 0.746], atol=2e-3)
    np.testing.assert_allclose(voltage_drop.charge_drop(21, [30.8]), [0.853], atol=1e-2)
    assert voltage_drop.charge_drop(22, np.full((3, 4), 50.0)).shape == (3, 4)


def test_the_charge_drop_of_a_simulation_tuned_for_an_nsb_rate():
    assert voltage_drop.charge_drop_at_rate(22, 177) == pytest.approx(0.970, abs=1e-3)      # the "low" tuning of the noise-free gammas
    assert voltage_drop.charge_drop_at_rate(22, 300) == pytest.approx(0.950, abs=1e-3)      # NSBmed4
    with pytest.raises(ValueError, match="covers"):
        voltage_drop.charge_drop_at_rate(22, 1e6)


def test_simulated_charge_drop_is_required_and_in_0_1(tmp_path):
    path = write_real_raw_h5(tmp_path / "real.hdf5", n_events=3, n_samples=10)
    with pytest.raises(TypeError, match="simulated_charge_drop"):
        RealNoise([path])                                                              # no default: it depends on the simulation
    for bad in (0, -0.5, 1.2, "low", None, np.nan):
        with pytest.raises(ValueError, match=r"simulated_charge_drop must be"):
            RealNoise([path], simulated_charge_drop=bad)
        with pytest.raises(ValueError, match=r"simulated_charge_drop must be"):
            merge.merge(["g.simtel.gz"], ["r.fits.fz"], str(tmp_path / "o.hdf5"), simulated_charge_drop=bad)
    with pytest.raises(TypeError, match="simulated_charge_drop"):
        merge.merge(["g.simtel.gz"], ["r.fits.fz"], str(tmp_path / "o.hdf5"))
    with pytest.raises(SystemExit):
        merge.main(["--simtel", __file__, "--real", __file__, "--output-hdf5-file", str(tmp_path / "o.hdf5")])                                    # required on the command line too
    with pytest.raises(SystemExit):
        merge.main(["--simtel", __file__, "--real", __file__, "--output-hdf5-file", str(tmp_path / "o.hdf5"), "--simulated-charge-drop", "1.5"])
    noise = RealNoise([path], simulated_charge_drop=0.97)
    assert noise.subset([path]).simulated_charge_drop == 0.97                          # kept by the split of the noise files


def test_the_factor_is_the_charge_drop_over_the_simulated_one_and_1_without_a_variance():
    k = voltage_drop.factor(np.array([0.97, 0.485, np.nan], np.float32), 0.97)
    np.testing.assert_allclose(k, [1.0, 0.5, 1.0], rtol=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------ the chunks of a file
def test_a_chunk_with_a_pixel_out_of_the_model_is_not_usable():
    stds = np.full((300, N_PIXELS), 5.0)                                               # variance 25: inside for both telescopes
    stds[100:200, 11] = 20.0                                                           # 400 ADC²: above the 339.9 of telescope 22, in the second chunk only
    off = np.zeros((300, N_PIXELS), bool)
    off[:, 3] = True                                                                   # flagged in every event: no variance, and no reason to refuse a chunk
    chunks = voltage_drop.chunks_of(stds, off, 22)
    assert chunks.usable.tolist() == [True, False, True]
    assert np.array_equal(chunks.chunk, np.repeat([0, 1, 2], 100))
    assert np.isnan(chunks.variance[:, 3]).all() and np.isnan(chunks.charge_drop[:, 3]).all()
    assert chunks.variance[1, 11] == pytest.approx(400) and np.isnan(chunks.charge_drop[1, 11])
    np.testing.assert_allclose(chunks.charge_drop[0, 11], sst1mpipe_charge_drop(22, 25.0), rtol=1e-6)
    # the same noise is out of the model of telescope 21 (74.2 ADC² at most) at 9 ADC of std
    stds21 = np.full((100, N_PIXELS), 5.0)
    stds21[:, 4] = 9.0
    assert voltage_drop.chunks_of(stds21, None, 21).usable.tolist() == [False] and voltage_drop.chunks_of(stds21, None, 22).usable.tolist() == [True]


def test_the_pool_drops_the_events_of_an_unusable_chunk_and_says_so(tmp_path):
    sigma = np.full((250, N_PIXELS), 4.0)
    sigma[:100, 40] = 25.0                                                             # the first chunk has a pixel at 625 ADC²
    path = noisy_real_file(tmp_path / "real.hdf5", sigma)
    with pytest.warns(UserWarning, match=r"1 of 2 chunks of pedestal events \(100 of 250 events\) are not used"):
        pool = NoisePool(path)
    assert len(pool) == 150 and pool.n_dropped == 100 and pool.tel_id == 22
    assert list(pool.event_id) == list(range(1100, 1250))                              # the events of the second chunk (the 50 left joined to it)
    assert pool.chunk_usable.tolist() == [False, True] and (pool.chunk == 1).all()
    assert pool.waveforms.shape[0] == pool.pedestal.shape[0] == pool.off.shape[0] == 150
    noise = RealNoise([path], simulated_charge_drop=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert noise.size() == 150                                                     # the NSB events of the dataset are those the showers can be merged on
    # every chunk out of the model: nothing to merge on
    sigma[:, 40] = 25.0
    with pytest.raises(ValueError, match="every chunk of pedestal events has a pixel"):
        NoisePool(noisy_real_file(tmp_path / "bright.hdf5", sigma))


def test_the_pool_refuses_a_file_without_the_telescope(tmp_path):
    path = write_real_raw_h5(tmp_path / "real.hdf5", n_events=3, n_samples=10)
    with h5py.File(path, "r+") as f:
        real = f["real/event/telescope/tel_001"][()]
        del f["real/event/telescope/tel_001"]
        f["real/event/telescope/tel_001"] = real[[name for name in real.dtype.names if name != "tel_id"]]
    with pytest.raises(KeyError, match="no tel_id column"):
        NoisePool(path)


# ------------------------------------------------------------------------------------------------------------------------------ the merge
def test_realnoise_scales_each_pixel_by_its_own_charge_drop(tmp_path):
    """The merged event is the real event + k x the signal, k = sst1mpipe's charge drop at the variance of the pixel in the chunk / simulated_charge_drop, recomputed here from the raw file."""
    rng = np.random.default_rng(5)
    sigma = np.tile(rng.uniform(2.0, 16.0, N_PIXELS), (120, 1))                        # a different noise in every pixel: variances 4 to 256 ADC²
    path = noisy_real_file(tmp_path / "real.hdf5", sigma, off_pixels=(301,), n_samples=50)
    noise = RealNoise([path], simulated_charge_drop=0.970, seed=4)
    signal = np.zeros((N_PIXELS, 82), np.int16)
    signal[300:330, 39:42] = [[100, 200, 100]]
    alpha, target = noise.merge("g.hdf5", 7, None, signal)
    _, row, _ = noise.pair("g.hdf5", 7)
    with h5py.File(path, "r") as f:
        raw = f[RAW][()]
    variance = raw["waveform"].astype(np.float32).std(axis=2).astype(np.float64).mean(axis=0) ** 2      # one chunk (120 events); the std of an event is kept in float32, as in the package
    k = sst1mpipe_charge_drop(22, variance).astype(np.float32).astype(np.float64) / 0.970                 # and so is the charge drop of a chunk
    k[301] = 1.0                                                                       # flagged without data in every event: no variance, the signal as it is (it is not added to the event anyway)
    assert 0.7 < k[300:330].min() < k[300:330].max() < 1.04 and np.ptp(k[300:330]) > 0.05      # a real spread between the pixels of the shower
    placed = shift_signal(signal.astype(float), 25 - 40, 50) * k[:, None]
    np.testing.assert_array_equal(target.astype(float), np.rint(placed)[sst1m.patch_triplets()].sum(axis=1))      # the true signal of the batch is the scaled gamma (the flagged pixel included)
    flags = np.ones(N_PIXELS, np.uint8)
    flags[301] = 0
    np.testing.assert_array_equal(alpha[0], merge.merge_pixels(raw["waveform"][row], raw["pedestal"][row], flags, placed))
    unscaled = merge.merge_pixels(raw["waveform"][row], raw["pedestal"][row], flags, shift_signal(signal.astype(float), 25 - 40, 50))
    assert (alpha[0] != unscaled).any()
    # a nominal simulation (1.0) gets a smaller signal than one that already carries a drop (0.970): k is 3 % lower
    nominal = RealNoise([path], simulated_charge_drop=1.0, seed=4).merge("g.hdf5", 7, None, signal)[1].astype(float)
    assert nominal.sum() == pytest.approx(target.astype(float).sum() * 0.970, rel=2e-3)


def test_the_peak_and_the_pair_do_not_depend_on_the_voltage_drop(tmp_path):
    sigma = np.full((110, N_PIXELS), 3.0)
    sigma[:, :600] = 17.0                                                              # half of the camera under a bright sky: its signal is reduced
    path = noisy_real_file(tmp_path / "real.hdf5", sigma, n_samples=50)
    signal = np.zeros((N_PIXELS, 82), np.int16)
    signal[0:30, 30], signal[700:730, 50] = 100, 90                                    # the brighter pulse (sample 30) is in the reduced half: scaled, it is the smaller one
    a, b = RealNoise([path], simulated_charge_drop=1.0, seed=2), RealNoise([path], simulated_charge_drop=0.5, seed=2)
    assert a.pair("g.hdf5", 3) == b.pair("g.hdf5", 3)
    target = a.merge("g.hdf5", 3, None, signal)[1].astype(float)
    assert target[:, 25].sum() > 0 and target[:, 45].sum() > 0                         # sample 30 landed on 25: the peak of the signal as simulated
    assert target[:, 25].sum() < target[:, 45].sum()                                   # although it is no longer the highest after the voltage drop


@pytest.mark.skipif(not (SIMTEL and FITS), reason="TRIGGERKIT_TEST_SIMTEL and TRIGGERKIT_TEST_FITS are not set (a simtel file and a real file)")
def test_the_merge_command_writes_the_chunks_and_scales_the_signal(tmp_path):
    tables = pytest.importorskip("tables")
    from triggerkit.realdata import source

    if not merge.pedestal_chunks(FITS).chunks.usable.any():           # a bright night (SST1M2_20261026_0028): the refusal is what is tested, the merge needs a darker file
        with pytest.raises(RuntimeError, match="usable pedestal event"):
            merge.merge([SIMTEL], [FITS], str(tmp_path / "none.hdf5"), max_events=8, progress_every=0, simulated_charge_drop=1.0)
        assert not os.path.exists(tmp_path / "none.hdf5")
        pytest.skip("the real file has no chunk of pedestal events the voltage drop model covers (a bright night): give a darker TRIGGERKIT_TEST_FITS for the rest of this test")

    def run(name, drop):
        out = str(tmp_path / f"{name}.hdf5")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                                            # a bright night can have unusable chunks: said by a warning, checked below
            assert merge.merge([SIMTEL], [FITS], out, max_events=8, progress_every=0, true_signal=True, simulated_charge_drop=drop) == 8
        with tables.open_file(out) as h5:
            import json
            return (h5.root.merge.event.telescope.tel_001.read(), h5.root.merge.pedestal_chunks.tel_001.read(), h5.root.simulation.event.telescope.true_signal.tel_001.read(),
                    json.loads(h5.root.merge.event.telescope.tel_001.attrs.settings))

    info, chunks, truth, settings = run("full", 1.0)
    assert settings["simulated_charge_drop"] == 1.0 and settings["chunk_size"] == 100
    # the chunks of the file: every pedestal event in one, 100 events each but the last
    assert (chunks["real_file"] == 0).all() and np.array_equal(chunks["chunk"], np.arange(len(chunks))) and (chunks["n_events"][:-1] == 100).all()
    assert len(chunks) == 1 or 100 <= chunks["n_events"][-1] < 200                    # the events left at the end are in the last chunk
    with source.open_file(FITS) as fits:
        assert chunks["n_events"].sum() == sum(1 for event in fits.Events if source.event_type(event) >= 0 and (source.event_type(event) & merge.PEDESTAL_BIT) > 0)      # every pedestal event of the file
    tel_id = int(chunks["tel_id"][0])
    assert chunks["usable"].any() and (chunks["tel_id"] == tel_id).all() and tel_id in (21, 22)
    # the first chunk, recomputed from the FITS file with sst1mpipe: variance and charge drop of every pixel
    stds, off = [], []
    with source.open_file(FITS) as fits:
        for event in fits.Events:
            if (source.event_type(event) & merge.PEDESTAL_BIT) > 0 and source.event_type(event) >= 0:
                r0 = source.to_r0(event)
                stds.append(np.asarray(r0.waveform[0], dtype=float).std(axis=1))
                off.append(np.asarray(r0.pixel_flags) == 0)
                if len(stds) == chunks["n_events"][0]:
                    break
    stds, on = np.array(stds), ~np.array(off)
    variance = np.where(on.any(axis=0), (stds * on).sum(axis=0) / np.maximum(on.sum(axis=0), 1), np.nan) ** 2
    np.testing.assert_allclose(chunks["variance"][0], variance, rtol=1e-4, equal_nan=True)
    low, high = voltage_drop.model().variance_range(tel_id)
    inside = (variance >= low) & (variance <= high)
    np.testing.assert_allclose(chunks["charge_drop"][0][inside], sst1mpipe_charge_drop(tel_id, variance[inside]), rtol=1e-4)
    assert np.isnan(chunks["charge_drop"][0][~inside]).all() and chunks["usable"][0] == (not (~inside & ~np.isnan(variance)).any())
    # only usable chunks are merged on, and each event says which
    assert chunks["usable"][info["real_chunk"]].all()
    for row, chunk in zip(info["real_row"], info["real_chunk"]):
        assert chunks["first_row"][chunk] <= row <= chunks["last_row"][chunk]
    # a simulation that already carries half of the charge gets twice the signal of a nominal one, on the same pairs
    info_half, _, truth_half, _ = run("half", 0.5)
    assert np.array_equal(info["real_row"], info_half["real_row"]) and np.array_equal(info["shift"], info_half["shift"])
    full, half = truth["true_signal_r0_alpha"].astype(float), truth_half["true_signal_r0_alpha"].astype(float)
    assert full.sum() > 0 and half.sum() == pytest.approx(2 * full.sum(), rel=0.02)
