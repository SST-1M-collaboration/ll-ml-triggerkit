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
                                  ShowerLaw, measure)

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
