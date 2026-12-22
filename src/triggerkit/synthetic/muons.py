"""Synthetic muons for the SST-1M trigger: a statistical law of the muon population (no event list) and a physical ring, then the p.e. and the
electronics of the gammas.

.. warning::

   REALISTIC OVERALL, WITH A KNOWN GAP ON THE FAINT MUONS (law of 2026-12-08, checked against simulated muons never used by the fit). Validated: what
   the trigger sees (brightest patch7 in p.e. and in ADC, patches >= 1 and >= 3 p.e., brightest patch) agrees within a few % from 12 to > 200 p.e.,
   and a hex CNN trained to reject these muons rejects the SIMULATED test muons as well as the same network trained on simulated muons (AUC gamma vs
   muon 0.707 against 0.710, muons passing the cut at 1 % of the NSB 0.131 against 0.124); the network finds nothing that tells synthetic muons from
   simulated ones overall (AUC 0.704 on synthetic against 0.707 on simulated). Not reproduced:

   * the faint muons (12-30 p.e.) are less ring-like than the simulated ones: too many images on which no ring can be fitted at 20-50 p.e. (26 %
     against 16 % at 20-30 p.e.), and the network trained on them rejects simulated muons of 12-30 p.e. less well (AUC 0.33 / 0.44 against
     0.42 / 0.48);
   * a few too many very bright muons (> 500 p.e.: 17 in 15 000 against 3 in 12 633 simulated);
   * the events below the Cherenkov threshold (0.4 % of the production) are not modelled, nor a time gradient along the ring.

   A :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` repeats this when a :class:`MuonGenerator` is created.

Measured on the muon production (:func:`triggerkit.synthetic.measure.measure_muons`):

* the ring centre is the muon direction times the focal length: ``[cx, cy] = A [lon, lat]`` (A ~ [[0, 568], [566, 0]] cm/rad, residual 0.5 cm);
* the ring radius follows the Cherenkov angle at the energy the muon has near the telescope: ``radius = F theta_c(E - dE)``, ``cos theta_c =
  1 / ((1 + eta) beta)``, F = the focal scale of A (eta ~ 2.7e-4, dE ~ 0.5 GeV);
* the true impact of the files is the one of the INITIAL muon direction: multiple scattering moves the muons by about a metre below ~100 GeV, so the
  impact the image shows is taken from the image: rho (impact / mirror radius) of the azimuth fit (ctapipe RingGaussian model);
* below ~15 GeV the light is not the one of the chord model, so the light comes from the law, not from a light-yield formula;
* most muons pass outside the mirror (rho > 1) and give an ARC of their ring; 43 % of the images are arcs so short that a circle fit is meaningless
  (it fails, or gives a radius below 5 cm for a ring of 8-11 cm). So rho, the mean radius and the radial spread of the light are measured around the
  KNOWN circle (centre = camera map of the true direction, radius = Cherenkov radius of the true energy), with the share f_vis of the ring light that
  falls in the camera.

The law (:meth:`MuonLaw.fit`):

* population: n_pe (the true p.e. in the camera) from its quantile function; given n_pe, a Gaussian copula (24 nodes, 12-800 p.e.) of (log E, offset =
  the angle to the optical axis, ``hypot(lon, lat)``, rho, cos(phi0 - azimuth of the ring centre), mean radius of the light / Cherenkov radius, radial
  spread of the light, f_vis); the radial spread = the fitted width of a clean ring (>= 15 ring pixels), otherwise the rms around the known circle
  with the pixel size and the centring error removed; the azimuth of the offset and the sign of phi0 - azimuth are uniform;
* ring: eta, dE from a robust fit of the radius on clean rings;
* time: every p.e. starts at t_event + N(0, s_p), t_event = t_centre + N(0, s_e), fitted on the share of p.e. in the median sample and the share of
  events whose median sample is not the most common one.

A draw: the population numbers, the ring (centre, radius = ratio x Cherenkov radius, orientation phi0; position and orientation drawn again, up to 20
times, until the ring is at most VIS_MARGIN less visible than its f_vis; if none of the 20 is, a new muon is drawn), then p.e. along the whole ring
(azimuth from the chord density of rho, an isotropic Gaussian blur of the spread), the ones outside the camera dropped, until n_pe are in the camera;
events that cannot place N_MIN p.e. in the camera are drawn again. Then the electronics of :class:`~triggerkit.synthetic.gammas.ShowerGenerator`.

Fitted on: muon files 0-69 of ``dataset_hdf5_v1`` (sim_telarray primary id 2, 4 GeV - 1 TeV, viewcone 0-6 deg, impact <= 3 m, the events
that production wrote, all with >= 12 p.e.: whatever selected them is part of the law).
"""
import os
import warnings

import numpy as np
from scipy.optimize import least_squares

from triggerkit.synthetic.copula import ConditionalCopula
from triggerkit.synthetic.gammas import KnownGapsWarning, ShowerGenerator, ShowerLaw, _arrays, _check_npe_min

LAW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "muon_law.npz")
MUON_MASS = 0.105658                       # GeV
LEVELS = np.linspace(0, 1, 1001)
COPULA_NAMES = ("log_energy", "offset", "rho", "cos_delta", "radius_ratio", "spread", "f_vis")         # given n_pe
VIS_MARGIN = 0.1                           # a synthetic ring may be at most this much less visible than its drawn f_vis
N_MIN = 12
NODES = np.geomspace(12, 800, 24)          # n_pe nodes of the conditional copula (narrow: the population changes fast with the light)
MIN_ROWS = 300
RHO = np.r_[np.linspace(0, 0.95, 20), np.linspace(1.0, 5.0, 41)]          # the grid of the azimuth fit
_AZ = np.linspace(-np.pi, np.pi, 721)[:-1] + np.pi / 720
KNOWN_GAPS = ("synthetic muons: validated within a few % on what the trigger sees from 12 to > 200 p.e. and by a training test (a CNN trained on them "
              "rejects simulated muons as well as one trained on simulated muons); known gaps: the faint muons (12-30 p.e.) are less ring-like "
              "(rejected less well by a network trained on them), a few too many very bright muons (> 500 p.e.), no events below the Cherenkov "
              "threshold. See the docstring of triggerkit.synthetic.muons.")


def chord(a, rho):
    """The chord of the mirror (in mirror radii) seen at azimuth ``a`` from the ring centre, for an impact ``rho`` (in mirror radii): Vacanti et al."""
    a = np.angle(np.exp(1j * a))
    s = 1 - rho ** 2 * np.sin(a) ** 2
    if rho >= 1:
        return np.where((np.abs(a) < np.arcsin(1 / rho)) & (s > 0), 2 * np.sqrt(np.clip(s, 0, None)), 0.0)
    return np.sqrt(np.clip(s, 0, None)) + rho * np.cos(a)


def theta_c(energy_gev, eta, de=0.0):
    """The Cherenkov angle (rad) of a muon of ``energy_gev`` that lost ``de`` GeV, for a refractive index 1 + ``eta``."""
    energy_gev = np.maximum(np.asarray(energy_gev, float) - de, MUON_MASS * 1.0001)
    beta = np.sqrt(np.clip(1 - (MUON_MASS / np.asarray(energy_gev, float)) ** 2, 0, 1))
    return np.arccos(np.clip(1 / ((1 + eta) * np.maximum(beta, 1e-9)), -1, 1))


def _rho_cells():
    """Edges of the cell of each value of the rho grid (half way to the neighbours)."""
    mid = (RHO[1:] + RHO[:-1]) / 2
    return np.r_[RHO[0], mid], np.r_[mid, RHO[-1]]


class MuonLaw:
    """The law of the muons (see the module docstring): ``MuonLaw.fit(measures)``, ``law.save(path)``; ``MuonLaw.load()`` gives the law shipped
    with the package (``LAW_FILE``, fitted on 2026-12-08)."""

    @classmethod
    def fit(cls, measures, kernel=None, files=None, seed=0):
        """The law from the measurements of :func:`~triggerkit.synthetic.measure.measure_muons` made WITH a first law (the second pass: the numbers
        around the known circle). ``files``: the file indices used (default all); ``kernel``: the single-p.e. patch response (default: the one of the
        gamma law shipped with the package)."""
        rng = np.random.default_rng(seed)
        d = _arrays(measures)
        if files is not None:
            keep = np.isin(d["file_index"].astype(int), list(files))
            d = {k: (v[keep] if np.ndim(v) and len(v) == len(keep) else v) for k, v in d.items()}
        if "rho_geo" not in d:
            raise ValueError("the measurements of the second pass are needed: measure_muons(files, law=a first MuonLaw)")
        law = cls()
        law.kernel = ShowerLaw.load().kernel if kernel is None else kernel
        energy = d["energy"] * 1000
        fitted = np.isfinite(d["radius"])
        clean = fitted & (d["n_ring_pixels"] >= 15)
        # camera map from the clean rings near the centre
        sel = clean & (d["radius"] > 10) & (d["radius"] < 16) & (np.hypot(d["cx"], d["cy"]) < 40)
        x = np.c_[d["lon"], d["lat"], np.ones(len(energy))][sel]
        law.camera_map, *_ = np.linalg.lstsq(x, np.c_[d["cx"], d["cy"]][sel], rcond=None)        # (3, 2): [lon, lat, 1] -> [cx, cy]
        law.map_residual = float(np.median(np.abs(np.c_[d["cx"], d["cy"]][sel] - x @ law.camera_map)))
        # Cherenkov angle at the energy near the telescope, the focal scale of the camera map
        law.scale = float(np.sqrt(abs(np.linalg.det(law.camera_map[:2]))))
        sel = clean & (energy > 4)
        f = least_squares(lambda p: theta_c(energy[sel], p[0] * 1e-4, p[1]) * law.scale - d["radius"][sel], [2.6, 0.4], loss="soft_l1", f_scale=1.0)
        law.eta, law.de = float(f.x[0] * 1e-4), float(f.x[1])
        # population: the events with a ring (above the Cherenkov threshold) measured around the known circle
        ok = np.isfinite(d["rho_geo"]) & np.isfinite(d["f_vis"]) & (d["r_geo"] > 0)
        law.below_threshold = float(np.mean(~ok))
        r_phys = law.scale * theta_c(energy[ok], law.eta, law.de)
        lo, hi = _rho_cells()
        cell = np.searchsorted(RHO, d["rho_geo"][ok])
        rho = lo[cell] + rng.random(ok.sum()) * (hi[cell] - lo[cell])
        npe = d["npe"][ok] + rng.random(ok.sum())
        var_pix = 5 * float(d["pitch"]) ** 2 / 72
        both = ok & clean                                                  # the centring error of the known circle widens the spread around it
        law.centring = float(np.sqrt(max(np.median(d["r_geo_rms"][both] ** 2 - var_pix - d["width"][both] ** 2), 0.0)))
        spread = np.sqrt(np.maximum(d["r_geo_rms"][ok] ** 2 - var_pix - law.centring ** 2, 0.0025))
        use_fit = (clean & np.isfinite(d["width"]))[ok]                    # a clean fitted ring: its width (no centring error)
        spread[use_fit] = np.maximum(d["width"][ok][use_fit], 0.05)
        x = np.c_[np.log(energy[ok]), np.hypot(d["lon"], d["lat"])[ok], rho, np.cos(d["delta_geo"][ok]), d["r_geo"][ok] / r_phys, spread, d["f_vis"][ok]]
        law.npe_quantiles = np.quantile(npe, LEVELS)
        law.population = ConditionalCopula.fit(x, np.log(npe), min_rows=MIN_ROWS, seed=seed, nodes=NODES)
        # time: share of the p.e. in the median sample, share of events whose median sample is not the most common one
        t0, f_t0, npe = d["t0"], d["f_t0"], d["npe"]
        target = np.array([np.nanmean(f_t0), *[np.mean(t0[(npe >= a) & (npe < b)] != np.nanmedian(t0)) for a, b in ((12, 30), (30, 100), (100, 1e9))]])
        law.t_centre = float(np.nanmedian(t0)) + 0.5
        law.s_e, law.s_p = cls._fit_time(target, law.t_centre, rng)
        law.time_target = target
        return law

    @staticmethod
    def _fit_time(target, centre, rng, n_events=1000):
        """(s_e, s_p) whose draws give the measured share of p.e. in the median sample (50 p.e.) and share of events whose median sample is
        not floor(centre), at 20 / 55 / 160 p.e. (typical n_pe of the bins 12-30 / 30-100 / >100); grid search, common random numbers."""
        z_e = rng.normal(size=n_events)
        z_p = {n: rng.normal(size=(n_events, n)) for n in (50, 20, 55, 160)}

        def stats(s_e, s_p):
            out = []
            for k, n in enumerate((50, 20, 55, 160)):
                t = np.floor(centre + s_e * z_e[:, None] + s_p * z_p[n])
                med = np.sort(t, axis=1)[:, (n - 1) // 2]
                out.append(np.mean(t == med[:, None]) if k == 0 else np.mean(med != np.floor(centre)))
            return np.array(out)
        grid = [(np.sum((stats(a, b) - target) ** 2), a, b) for a in np.arange(0.0, 0.61, 0.03) for b in np.arange(0.03, 0.61, 0.03)]
        _, s_e, s_p = min(grid)
        return float(s_e), float(s_p)

    ARRAYS = ("camera_map", "scale", "eta", "de", "npe_quantiles", "t_centre", "s_e", "s_p", "kernel", "map_residual", "time_target",
              "below_threshold", "centring")

    def save(self, path):
        np.savez_compressed(path, levels=LEVELS, nodes=self.population.nodes, population_q=self.population.quantiles, population_c=self.population.corr,
                            **{k: getattr(self, k) for k in self.ARRAYS})

    @classmethod
    def load(cls, path=LAW_FILE):
        d = _arrays(path)
        if not np.array_equal(d["levels"], LEVELS) or d["population_q"].shape[1] != len(COPULA_NAMES):
            raise ValueError(f"{path!r} is not a muon law of this version (levels or copula numbers differ)")
        law = cls()
        law.population = ConditionalCopula(d["population_q"], d["population_c"], d["nodes"])
        for k in cls.ARRAYS:
            v = d[k]
            setattr(law, k, float(v) if v.ndim == 0 else v)
        return law

    def _share_below(self, npe):
        """The probability of an n_pe below ``npe``: where the quantile function reaches it (it has steps: no plain interpolation)."""
        q = self.npe_quantiles
        i = int(np.searchsorted(q, npe))
        return 0.0 if i == 0 else float(LEVELS[i - 1] + (LEVELS[i] - LEVELS[i - 1]) * (npe - q[i - 1]) / (q[i] - q[i - 1]))

    def sample_population(self, rng, npe_min=None):
        """dict of ``npe`` (n_pe, in the camera) and COPULA_NAMES (energy in GeV instead of its log) of one muon: n_pe from its quantile function, the
        others from the copula given n_pe. ``npe_min``: n_pe drawn in the part of its distribution at or above it."""
        u = rng.random()
        if npe_min is not None:
            npe_min = _check_npe_min(npe_min, self.npe_quantiles[-1])
            below = self._share_below(npe_min)
            u = below + (1.0 - below) * u
        npe = float(np.interp(u, LEVELS, self.npe_quantiles))
        if npe_min is not None:
            npe = max(npe, float(npe_min))                       # the rounding of u
        x = dict(zip(COPULA_NAMES, self.population.sample(npe, rng)[0]))
        x["energy"], x["npe"] = np.exp(x.pop("log_energy")), int(np.floor(npe))
        return x


class MuonGenerator(ShowerGenerator):
    """Synthetic muons from a :class:`MuonLaw` (default: the law shipped with the package). ``event()`` gives one muon. Read the known gaps in the
    module docstring: a :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` is emitted when the generator is created."""

    def __init__(self, law=None, seed=None, spe=True):
        warnings.warn(KNOWN_GAPS, KnownGapsWarning, stacklevel=2)
        super().__init__(MuonLaw.load() if law is None else law, seed, spe=spe)
        self._cdf_cache = {}

    def _azimuth(self, rho, m):
        key = round(rho, 3)
        if key not in self._cdf_cache:
            dens = chord(_AZ, key)
            self._cdf_cache[key] = np.r_[0, np.cumsum(dens)] / max(dens.sum(), 1e-12)
        edges = np.r_[_AZ - np.pi / 720, np.pi]
        return np.interp(self.rng.random(m), self._cdf_cache[key], edges)

    def event(self, t0=None, nsb_mhz=None, npe_min=None):
        """``(signal (432, 82) float32 ADC, true_image (432,) int32, info dict)`` of one synthetic muon. ``info``: ``npe`` (p.e. in the camera),
        ``energy`` (GeV), ``offset`` (rad), ``rho`` (impact / mirror radius), ``phi0`` (rad), the ring centre ``cx``, ``cy``, ``radius`` and ``spread``
        (cm), and every p.e. (``pixel``, ``time``, ``amplitude``).

        ``t0``: where the event is in the 82 samples. None (default): drawn by the law, as in the production (median start of the p.e. around
        sample 19.5, 5-95 % 19.0-19.9). A number: all the p.e. moved together so that the median of their start times is ``t0`` (samples, may be
        fractional), the delays between the p.e. kept as drawn; what falls outside 0-81 is cut.

        ``nsb_mhz``: the NSB of the sky the event is for, in MHz (sst1mpipe convention, the number given to ``RealNsbGenerator``): the signal is
        multiplied by :func:`~triggerkit.synthetic.gammas.voltage_drop_factor`. None (default): the signal as the law gives it, right for 300 MHz.
        ``true_image`` and ``info`` do not change.

        ``npe_min``: only events with at least this number of p.e. in the camera (``info["npe"] >= npe_min``), drawn directly from the part of the law
        above it: the same events as a cut on ``npe``, without the time lost on the rejected ones. None (default): the whole law (>= 12 p.e.).
        ``ValueError`` above the largest n_pe of the law. Keep it below ~270 p.e.: only 0.1 % of the simulated muons are above, and
        the law spreads them evenly up to its largest one (7762 p.e.), far too bright."""
        law, rng = self.law, self.rng
        while True:
            x = law.sample_population(rng, npe_min)
            radius = law.scale * float(theta_c(x["energy"], law.eta, law.de)) * max(x["radius_ratio"], 0.0)
            rho, spread = max(x["rho"], 0.0), max(x["spread"], 0.05)
            t_event = law.t_centre + law.s_e * rng.normal()
            for _ in range(20):                                       # the position and orientation, until the ring is about as visible as drawn
                alpha = rng.uniform(0, 2 * np.pi)
                cx, cy = np.array([x["offset"] * np.cos(alpha), x["offset"] * np.sin(alpha), 1.0]) @ law.camera_map
                delta = np.arccos(np.clip(x["cos_delta"], -1, 1)) * (1 if rng.random() < 0.5 else -1)
                phi0 = np.arctan2(cy, cx) + delta

                def ring(m, cx=cx, cy=cy, phi0=phi0):                # isotropic blur (optics): it also smears the ends of an arc in azimuth
                    phi = phi0 + self._azimuth(rho, m)
                    return (cx + radius * np.cos(phi) + spread * rng.normal(size=m), cy + radius * np.sin(phi) + spread * rng.normal(size=m),
                            t_event + law.s_p * rng.normal(size=m))
                tx, ty, _ = ring(400)
                if self._in_camera(tx, ty)[1].mean() >= min(x["f_vis"], 1.0) - VIS_MARGIN:
                    break
            else:
                continue
            self._drawn = []
            pixel, time = self._photons(ring, x["npe"])              # drawn on the whole ring, kept when in the camera, until n_pe are in it
            if len(pixel) < (N_MIN if npe_min is None else max(N_MIN, npe_min)):
                continue
            time = self._place(time, t0)
            amplitude = self._amp(len(pixel))
            signal, true_image = self.electronics(pixel, time, amplitude)
            return self._at_nsb(signal, nsb_mhz), true_image, dict(npe=len(pixel), energy=x["energy"], offset=x["offset"], rho=rho, phi0=phi0, cx=cx,
                                                               cy=cy, radius=radius, spread=spread, pixel=pixel, time=time, amplitude=amplitude)
