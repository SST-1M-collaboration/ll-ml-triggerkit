"""``triggerkit.synthetic``: the shipped laws, the gamma / proton / muon / NSB generators, the known-gaps warnings, and (with real files) the
measurements and fits.

Bit-identity with the research code the laws were validated with (python-reference/synthetic_gammas of digicam-tdscan-triggering) was checked
once on 2026-12-08 on the GPU box: 300 gammas, 300 protons, 300 muons and 30 NSB events identical for the same seeds; the measurements of 2-3 files
and the refits of the three shipped laws identical to the research outputs. These tests do not need that code.

``TRIGGERKIT_TEST_DATASET``: the folder of ``dataset_hdf5_v1`` (``gammas/``, ``protons/``, ``muons/``) for the measurement and fit test.
"""
import glob
import os
import warnings

import numpy as np
import pytest

from triggerkit.camera import sst1m
from triggerkit.synthetic import (GammaGenerator, KnownGapsWarning, Library, MuonGenerator, MuonLaw, NsbGenerator, ProtonGenerator, ProtonLaw,
                                  RealNsbGenerator, ShowerLaw, measure)

DATASET = os.environ.get("TRIGGERKIT_TEST_DATASET")


def quiet(cls, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", KnownGapsWarning)
        return cls(**kwargs)


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_a_shower_event_is_a_patch_signal_with_its_true_image(cls):
    gen = quiet(cls, seed=3)
    for _ in range(20):
        signal, true_image, info = gen.event()
        assert signal.shape == (sst1m.N_PATCHES, 82) and signal.dtype == np.float32
        assert true_image.shape == (sst1m.N_PATCHES,) and true_image.dtype == np.int32
        assert true_image.sum() == info["npe"] >= 12
        assert np.isfinite(signal).all() and signal.min() > -0.2 * signal.max()     # the pulse of sim_telarray has a small undershoot
        ratio = signal.sum() / info["npe"]
        assert 20 < ratio < 32, ratio                     # 25.9 ADC per p.e. on average (the single-p.e. spectrum spreads a small event)


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_the_same_seed_gives_the_same_events(cls):
    a, b = quiet(cls, seed=[7, 1]), quiet(cls, seed=[7, 1])
    for _ in range(5):
        (sa, ia, _), (sb, ib, _) = a.event(), b.event()
        np.testing.assert_array_equal(sa, sb)
        np.testing.assert_array_equal(ia, ib)


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_t0_moves_the_whole_event_and_nothing_else(cls):
    a, b = quiet(cls, seed=11), quiet(cls, seed=11)
    for _ in range(5):
        sa, ia, info_a = a.event()
        t0 = float(np.median(info_a["time"])) + 10                # 10 samples later: the same event shifted by 10 samples
        sb, ib, info_b = b.event(t0=t0)
        assert np.median(info_b["time"]) == pytest.approx(t0)
        np.testing.assert_allclose(info_b["time"] - info_a["time"], 10, atol=1e-9)
        np.testing.assert_array_equal(info_a["pixel"], info_b["pixel"])
        np.testing.assert_array_equal(info_a["amplitude"], info_b["amplitude"])
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_allclose(sb[:, 10:], sa[:, :-10], atol=1e-3)
    _, _, info = b.event(t0=55.25)
    assert np.median(info["time"]) == pytest.approx(55.25)


def test_the_gamma_signal_starts_where_the_simulation_puts_it():
    """The p.e. of the gamma production start at samples 19.3-19.8: the peak of the camera sum is at sample 25 (12 + 13 in the training window)."""
    gen = GammaGenerator(seed=0)
    peaks = [int(np.argmax(gen.event()[0].sum(axis=0))) for _ in range(50)]
    assert 23 <= np.median(peaks) <= 27


def test_only_the_protons_and_the_muons_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GammaGenerator(seed=0)
        assert not [w for w in caught if issubclass(w.category, KnownGapsWarning)]
        ProtonGenerator(seed=0)
        MuonGenerator(seed=0)
    gaps = [w for w in caught if issubclass(w.category, KnownGapsWarning)]
    assert [("proton" in str(w.message), "muon" in str(w.message)) for w in gaps] == [(True, False), (False, True)]
    assert all(w.filename == __file__ for w in gaps)                  # it points at the caller


@pytest.mark.parametrize("law_cls", [ShowerLaw, ProtonLaw, MuonLaw])
def test_a_saved_law_draws_like_the_original(law_cls, tmp_path):
    gen_cls = {ShowerLaw: GammaGenerator, ProtonLaw: ProtonGenerator, MuonLaw: MuonGenerator}[law_cls]
    law = law_cls.load()
    law.save(tmp_path / "law.npz")
    a, b = quiet(gen_cls, law=law, seed=5), quiet(gen_cls, law=law_cls.load(tmp_path / "law.npz"), seed=5)
    for _ in range(3):
        np.testing.assert_array_equal(a.event()[0], b.event()[0])


def test_a_law_of_another_kind_is_refused(tmp_path):
    MuonLaw.load().save(tmp_path / "muon.npz")
    with pytest.raises((ValueError, KeyError)):
        ShowerLaw.load(tmp_path / "muon.npz")
    with pytest.raises((ValueError, KeyError)):
        ProtonLaw.load(tmp_path / "muon.npz")


def test_the_nsb_has_the_moments_of_the_simulation():
    """Simulated trigger-less NSB: signed patch sums mean 1.509, sd 14.317 (20 000 events); 100 events here."""
    gen = NsbGenerator(seed=1)
    x = np.stack([gen.event() for _ in range(100)]).astype(float)
    assert x.shape == (100, sst1m.N_PATCHES, 82)
    assert abs(x.mean() - 1.5) < 0.2 and abs(x.std() - 14.3) < 0.3


def test_the_nsb_is_reproducible_and_its_pattern_changes_only_when_asked():
    a = NsbGenerator(seed=4)
    ea = [a.event() for _ in range(3)]
    b = NsbGenerator(seed=4)                          # after a's events: numba's generator is global to the process, b reseeds it
    eb = [b.event() for _ in range(3)]
    for x, y in zip(ea, eb):
        np.testing.assert_array_equal(x, y)
    offset = a.offset.copy()
    a.event()
    np.testing.assert_array_equal(a.offset, offset)
    a.new_pattern()
    assert not np.array_equal(a.offset, offset)



def test_the_nsb_rate_sets_the_level_and_the_gain_of_the_real_camera():
    """Default: the sim_telarray configuration. With ``rate``: the NSB variance of a patch scales as rate x gain_at_rate(rate)^2."""
    from triggerkit.synthetic.nsb import FADC_AMPLITUDE, FADC_NOISE, RATE, gain_at_rate
    default = NsbGenerator(seed=1)
    assert default.rate == RATE and default.fadc_amplitude == FADC_AMPLITUDE
    high = NsbGenerator(seed=1, rate=0.6)
    assert high.rate == 0.6 and high.fadc_amplitude == pytest.approx(FADC_AMPLITUDE * 1.026 / (1 + 0.384 * 0.6))
    noise = 3 * (FADC_NOISE ** 2 + 1 / 12)                 # electronic noise and truncation of the 3 pixels of a patch

    def nsb_variance(gen):
        x = np.stack([gen.event() for _ in range(100)]).astype(float)
        return np.median(x.var(axis=(0, 2))) - noise
    expected = nsb_variance(default) * 0.6 / RATE * gain_at_rate(0.6) ** 2
    assert nsb_variance(high) == pytest.approx(expected, rel=0.05)
    with pytest.raises(ValueError):
        NsbGenerator(rate=0.0)


def test_the_real_nsb_gives_signed_patch_sums_and_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gen = RealNsbGenerator(300.0, seed=1)
    gaps = [w for w in caught if issubclass(w.category, KnownGapsWarning)]
    assert len(gaps) == 1 and "training" in str(gaps[0].message) and "caution" in str(gaps[0].message)
    assert gaps[0].filename == __file__                               # it points at the caller
    x = gen.event()
    assert x.shape == (sst1m.N_PATCHES, 82) and x.dtype == np.int16
    assert x.min() < 0                                                # signed: the baseline is subtracted, nothing is clipped


def test_the_real_nsb_is_reproducible_whatever_the_batch_and_the_threads():
    one = quiet(RealNsbGenerator, nsb_mhz=300.0, seed=4, n_samples=50)
    singles = np.stack([one.event() for _ in range(4)])
    np.testing.assert_array_equal(quiet(RealNsbGenerator, nsb_mhz=300.0, seed=4, n_samples=50).events(4), singles)
    np.testing.assert_array_equal(quiet(RealNsbGenerator, nsb_mhz=300.0, seed=4, n_samples=50, threads=2).events(4), singles)
    pixels = quiet(RealNsbGenerator, nsb_mhz=300.0, seed=4, n_samples=50).pixel_events(4)
    assert pixels.shape == (4, sst1m.N_PIXELS, 50) and pixels.dtype == np.int32
    sums = np.zeros(singles.shape, np.int64)
    np.add.at(sums, (slice(None), np.asarray(sst1m.patch_of_pixel())), pixels)
    np.testing.assert_array_equal(sums, singles)                      # the patches are the sums of these pixels
    adc, baseline = quiet(RealNsbGenerator, nsb_mhz=300.0, seed=4, n_samples=50).r0_events(4)
    assert adc.shape == (4, sst1m.N_PIXELS, 50) and adc.dtype == np.uint16 and baseline.shape == (4, sst1m.N_PIXELS)
    np.testing.assert_array_equal(adc.astype(np.int32) - (baseline // 16)[:, :, None], pixels)          # raw r0 minus the DigiCam baseline
    assert 150 < np.median(adc) < 230 and 150 * 16 < np.median(baseline) < 230 * 16                    # pedestal ~181 ADC + NSB level
    assert not np.array_equal(quiet(RealNsbGenerator, nsb_mhz=300.0, seed=5, n_samples=50).events(1), singles[:1])


def test_the_real_nsb_pattern_changes_only_when_asked():
    gen = quiet(RealNsbGenerator, nsb_mhz=300.0, seed=2, n_samples=50)
    assert len(gen.rate_patterns) >= 6 and gen.pattern_file in gen.pattern_files
    pedestal, rate = gen.pedestal.copy(), gen.pixel_rate.copy()
    gen.event()
    np.testing.assert_array_equal(gen.pedestal, pedestal)
    np.testing.assert_array_equal(gen.pixel_rate, rate)
    gen.new_pattern()
    assert not np.array_equal(gen.pedestal, pedestal)
    np.testing.assert_array_equal(gen.pixel_amplitude, gen.fadc_amplitude * gen.gain_map)          # the gain map never changes


def test_the_real_nsb_level_sets_the_rate_the_gain_and_the_variance():
    """Real pedestal events at 297 MHz (sst1mpipe): pixel variance 67.8 ADC^2 (4000 events); 60 events of one pattern here."""
    low, mid, high = (quiet(RealNsbGenerator, nsb_mhz=x, seed=1, n_samples=50) for x in (120.0, 296.7, 2000.0))
    assert low.rate < mid.rate < high.rate                            # more NSB: more p.e. ...
    assert low.fadc_amplitude > mid.fadc_amplitude > high.fadc_amplitude          # ... and a lower gain (voltage drop)
    assert mid.rate == pytest.approx(0.1205, rel=0.01) and mid.fadc_amplitude == pytest.approx(6.578, rel=0.005)
    x = mid.pixel_events(60).astype(float)
    assert np.median(x.var(axis=(0, 2))) == pytest.approx(67.8, rel=0.06)
    for outside in (50.0, 5000.0):                                    # no extrapolation of the table of levels
        with pytest.raises(ValueError):
            quiet(RealNsbGenerator, nsb_mhz=outside)


@pytest.mark.skipif(not DATASET, reason="TRIGGERKIT_TEST_DATASET (dataset_hdf5_v1) not set")
def test_measure_and_fit_on_real_files(tmp_path):
    gammas = sorted(glob.glob(os.path.join(DATASET, "gammas", "*.hdf5")))[:1]
    protons = sorted(glob.glob(os.path.join(DATASET, "protons", "*.hdf5")))[:1]
    muons = sorted(glob.glob(os.path.join(DATASET, "muons", "*.hdf5")))[:2]
    g = measure.measure_gammas(gammas)
    assert len(g["npe"]) > 1000 and g["kernel"].shape == (23,) and abs(g["kernel"].sum() - 25.9) < 1.5
    gamma_law = ShowerLaw.fit(Library(g))
    p = measure.measure_protons(protons)
    proton_law = ProtonLaw.fit(p, gamma_law.kernel)
    proton_law.size_closure(p, n_events=200, iterations=1)
    m = measure.measure_muons(muons, law=MuonLaw.load())
    assert np.isfinite(m["rho_geo"]).mean() > 0.9
    muon_law = MuonLaw.fit(m, gamma_law.kernel)
    assert 500 < muon_law.scale < 640 and 2e-4 < muon_law.eta < 3.5e-4
    for law, cls in ((gamma_law, GammaGenerator), (proton_law, ProtonGenerator), (muon_law, MuonGenerator)):
        law.save(tmp_path / "law.npz")
        signal, true_image, info = quiet(cls, law=type(law).load(tmp_path / "law.npz"), seed=0).event()
        assert true_image.sum() == info["npe"] >= 12


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_nsb_mhz_scales_the_signal_by_the_voltage_drop_and_nothing_else(cls):
    from triggerkit.camera.voltage_drop import charge_drop_at_rate
    plain, at_law, moon = (quiet(cls, seed=5) for _ in range(3))
    k = charge_drop_at_rate(22, 1000) / charge_drop_at_rate(22, 300)
    assert 0.85 < k < 0.92
    for _ in range(20):
        s, image, info = plain.event()
        s300, _, _ = at_law.event(nsb_mhz=300)
        s1000, image1000, info1000 = moon.event(nsb_mhz=1000)
        assert np.array_equal(s, s300)                            # the level of the laws: unchanged, bit for bit
        np.testing.assert_allclose(s1000, k * s, rtol=1e-5, atol=1e-6)
        assert s1000.dtype == np.float32 and np.array_equal(image, image1000)
        assert info.keys() == info1000.keys() and all(np.array_equal(info[key], info1000[key]) for key in info)


def test_nsb_mhz_out_of_the_voltage_drop_model_is_refused():
    with pytest.raises(ValueError, match="covers"):
        GammaGenerator(seed=1).event(nsb_mhz=50_000)


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_npe_min_gives_the_events_a_cut_on_npe_would_keep(cls):
    cut, direct = quiet(cls, seed=5), quiet(cls, seed=6)
    npe = np.array([direct.event(npe_min=40)[2]["npe"] for _ in range(400)])
    assert npe.min() >= 40
    kept = np.array([n for n in (cut.event()[2]["npe"] for _ in range(1500)) if n >= 40])
    a, b = (npe >= 80).mean(), (kept >= 80).mean()                # the share above twice the limit is the one of the cut
    assert abs(a - b) < 4.5 * np.sqrt(0.25 / len(npe) + 0.25 / len(kept)), (a, b)


@pytest.mark.parametrize("cls", [GammaGenerator, ProtonGenerator, MuonGenerator])
def test_npe_min_limits(cls):
    plain, low = quiet(cls, seed=5), quiet(cls, seed=5)
    for _ in range(10):                                           # a limit below the law changes nothing
        assert np.array_equal(plain.event()[0], low.event(npe_min=5)[0])
    signal, true_image, info = low.event(t0=30, nsb_mhz=1000, npe_min=99.5)          # with the other options, and rounded up
    assert true_image.sum() == info["npe"] >= 100 and np.median(info["time"]) == pytest.approx(30)
    for wrong in (10 ** 7, float("nan")):
        with pytest.raises(ValueError, match="npe_min"):
            low.event(npe_min=wrong)
