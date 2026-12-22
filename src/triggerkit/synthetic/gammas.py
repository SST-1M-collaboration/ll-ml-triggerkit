"""Synthetic gammas for the SST-1M trigger: photoelectrons drawn from a statistical law of the shower images (no event list, no CORSIKA, no
sim_telarray), turned into the noise-free FADC patch signal.

An event (:class:`GammaGenerator`):

1. n_pe and 7 numbers of the image drawn from the law (:class:`ShowerLaw`): the share of the p.e. in the CORE, the core's length / width /
   skewness, its start time t0, its time gradient along the major axis and its time spread;
2. a position (uniform over the camera) and an orientation (uniform), new for every event;
3. the p.e.: core = skewed ellipse (times t0 + gradient x u + N(0, spread)), HALO = the rest, from the pooled 2D distribution of the halo light in
   the frame of the core and the pooled distribution of its start time - t0, per n_pe bin; a p.e. that falls outside the camera is drawn again,
   so the event has exactly n_pe p.e. in the camera;
4. the electronics: each p.e. adds amplitude (single-p.e. spectrum of the production, mean 1) x P(sample - start time) to its PATCH, P = the
   pulse template of sim_telarray placed and scaled on the measured mean response of a patch to one p.e. (:func:`calibrate_pulse`).

The output is the signal ``(432, 82)`` in ADC BEFORE the FADC clip (the same thing as ``true_signal_r0_alpha`` of a converted simulation) and the
p.e. per patch (``true_image``). Added to the signed patch sums of a noise event (:class:`triggerkit.synthetic.nsb.NsbGenerator`), rounded and clipped
to [0, 255], it gives an ``r0alpha``. The signal has the voltage drop of the production, a 300 MHz sky: for another level
(:class:`triggerkit.synthetic.nsb_real.RealNsbGenerator`), ``event(nsb_mhz=...)`` scales it (:func:`voltage_drop_factor`).

The law (:meth:`ShowerLaw.fit` on the measurements of :func:`triggerkit.synthetic.measure.measure_gammas`):

* n_pe: shifted power law (Lomax) ``P(n_pe >= k) = ((k - c) / (12 - c))^-alpha``, cut at the largest measured n_pe;
* the 7 numbers given n_pe: a Gaussian copula, each number with its quantile function tabulated at NODES of n_pe and interpolated in log n_pe.
  The values that many events share exactly (ATOMS: the floors of width and time spread, a time gradient of 0, a core share of 1, ...) have their
  own probability given n_pe; the 4 binary atoms that come together (a point-like core has all of them) define 16 REGIMES, each with its own
  copula, mixed with ``P(regime | n_pe)``.

Validation (2026-12-07, against the simulated gammas of ``dataset_hdf5_v1``, test files never used by the fit): the hex CNN of the full camera
trained on an infinite stream of these gammas on synthetic NSB reaches, on the SIMULATED test set, 1.102 % efficiency at 50 kHz against 1.099 % for
the same network trained on the simulated gammas (mean of 4 seeds; test AUC 77.1 %); per n_pe bin 4.6 / 11.2 / 27.9 / 52.5 / 75.8 / 95.5 % against
4.5 / 11.3 / 28.1 / 52.7 / 75.3 / 94.3 % (12-16, 16-20, 20-30, 30-50, 50-100, 100-300 p.e.). One seed for the synthetic training; no known gap at that
level.

Fitted on: the gamma files of ``dataset_hdf5_v1`` (zenith 20 deg, ATM 53, 82 samples) that are not in the statistics test list. The law describes
the events that production wrote (>= 12 p.e. in the camera): whatever selected them is part of the law.

Not modelled: the per-pixel gain spread (1.6 %), the rounding of each pixel to an integer before the sum, any correlation between the halo and the
core axis. With ``nsb_mhz``, the voltage drop is one factor for the whole camera: the number of p.e. and the crosstalk do not change.
"""
import os
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from triggerkit.camera import sst1m, true_signal
from triggerkit.synthetic.copula import LEVELS, NODES

N_SAMPLES = 82
LAW_NSB_MHZ = 300.0         # the NSB the production of the laws was tuned for (NSBmed4, TEL2): its voltage drop is in the signal
SPE_FILE = os.path.join(true_signal.DATA, "SST-1M_Borel_SPE_TEL2_NSB300.0.dat")
PULSE_FILE = os.path.join(true_signal.DATA, "pulse_out_tel2.txt")
LAW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gamma_law.npz")
KERNEL_SPAN = 16            # samples of the pulse kept after the start of a p.e.
FINE = 64                   # points per sample of the tabulated pulse


class Pulse:
    """P(x): ADC a patch gets at ``x`` samples after the start time of a p.e. of amplitude 1. ``scale`` and ``shift`` come from :func:`calibrate_pulse`."""

    def __init__(self, scale, shift):
        self.scale, self.shift = float(scale), float(shift)
        t, a = np.loadtxt(PULSE_FILE, comments="#")[:, :2].T
        x = np.arange(0, KERNEL_SPAN * FINE + 1) / FINE
        self.table = self.scale * np.interp(4.0 * (x - self.shift), t, a, left=0.0, right=0.0)

    def __call__(self, x):
        i = np.clip(np.rint(np.asarray(x) * FINE).astype(int), 0, len(self.table) - 1)
        return np.where((x >= 0) & (x <= KERNEL_SPAN), self.table[i], 0.0)


def calibrate_pulse(kernel, first_lag=-2):
    """``(scale, shift, rms)``: the pulse template fitted on ``kernel[j]``, the mean signal of a patch at sample ``s + first_lag + j`` for one p.e. whose
    pulse starts in sample ``s`` (uniform phase inside the sample)."""
    t, a = np.loadtxt(PULSE_FILE, comments="#")[:, :2].T
    lags = first_lag + np.arange(len(kernel))
    phase = (np.arange(40) + 0.5) / 40
    best = None
    for shift in np.arange(-12.0, 12.0, 0.01):
        model = np.interp(4.0 * (lags[:, None] - phase[None, :] - shift), t, a, left=0.0, right=0.0).mean(axis=1)
        if not model.any():
            continue
        scale = (model * kernel).sum() / (model * model).sum()
        rms = np.sqrt(np.mean((scale * model - kernel) ** 2))
        if best is None or rms < best[2]:
            best = (scale, shift, rms)
    return best


def _arrays(source):
    """A dict of arrays from an ``.npz`` path or from a mapping (the output of a ``measure_*`` function)."""
    if isinstance(source, (str, os.PathLike)):
        with np.load(source) as d:
            return {k: d[k] for k in d.files}
    return dict(source)


class _HaloTables:
    """The pooled distributions of the halo (per n_pe bin) and the mean single-p.e. response of a patch, as :func:`~triggerkit.synthetic.measure.measure_gammas` measures them."""

    TABLE_KEYS = ("npe_bins", "halo_r", "r_bins", "halo_dt", "dt_bins", "halo_uv", "uv_bins", "kernel")

    def _load_tables(self, d):
        self.npe_bins = d["npe_bins"]
        self.halo_r = self._cdf(d["halo_r"], d["r_bins"])
        h = d["halo_uv"].reshape(len(d["halo_uv"]), -1)             # 2D distribution of the halo in the frame of the core (u along the major axis)
        self.halo_uv = (d["uv_bins"], np.cumsum(h, axis=1) / h.sum(axis=1, keepdims=True))
        self.halo_dt = self._cdf(d["halo_dt"], d["dt_bins"])
        self.kernel = d["kernel"]
        self._raw_tables = {k: d[k] for k in self.TABLE_KEYS if k in d}

    @staticmethod
    def _cdf(hist, edges):
        cdf = np.cumsum(hist, axis=1)
        return edges, np.c_[np.zeros(len(hist)), cdf / cdf[:, -1:]]

    def draw(self, cdf, npe_bin, n, rng):
        edges, c = cdf
        return np.interp(rng.random(n), c[npe_bin], edges)


class Library(_HaloTables):
    """The measured core + halo numbers of simulated gammas (:func:`~triggerkit.synthetic.measure.measure_gammas`, one row per event) and the pooled
    halo distributions: what :meth:`ShowerLaw.fit` is fitted on. ``source``: an ``.npz`` path or the dict the measurement returned."""

    NAMES = ("core_share", "length", "width", "skew", "t0", "grad", "sig_t")

    def __init__(self, source, npe_range=(12, np.inf)):
        d = _arrays(source)
        keep = (d["npe"] >= npe_range[0]) & (d["npe"] < npe_range[1]) & (d["n_core"] > 0)
        self.npe = d["npe"][keep].astype(int)
        self.core_share = np.clip(d["n_core"][keep] / d["npe"][keep], 0.0, 1.0)
        self.length, self.width = d["length"][keep], d["width"][keep]
        self.skew = np.clip(np.nan_to_num(d["skew"][keep]), -1.5, 1.5)
        t0 = d["t0"][keep]
        self.t0 = np.where(np.isfinite(t0), t0, np.nanmedian(t0))
        self.grad = np.nan_to_num(d["grad"][keep])
        sig = d["sig_t"][keep]
        sig = np.where(np.isfinite(sig), sig, np.nanmedian(sig))
        self.sig_t = np.clip(np.sqrt(np.clip(sig ** 2 - 1 / 12, 0, None)), 0.05, 2.0)       # the measured times are whole samples: remove that rounding (variance 1/12)
        self._load_tables(d)

    def __len__(self):
        return len(self.npe)

    def numbers(self):
        """The 7 numbers of every row, ``(n_rows, 7)``, in the order of ``NAMES``."""
        return np.c_[[getattr(self, name) for name in self.NAMES]].T


class ShowerLaw(_HaloTables):
    """The statistical law of the gamma images (see the module docstring): ``ShowerLaw.fit(Library(measures)).save(path)``, then
    ``ShowerLaw.load(path)``; ``ShowerLaw.load()`` gives the law shipped with the package (``LAW_FILE``, fitted on 2026-12-07).

    ATOMS: the values that many rows share exactly (any value held by >= ATOM_MIN of the rows). Each has its probability given n_pe, tabulated at the
    NODES and interpolated in log n_pe; the quantile function at a node is that of the other (continuous) values; a draw maps Phi(g_j) through the
    mixed distribution (atoms + continuous part).
    REGIMES: the 4 binary atoms core share = 1, width = floor, time gradient = 0, time spread = floor occur together far more often than a Gaussian
    copula makes them: the law is a mixture of the 16 regimes they define, ``P(regime | n_pe)`` tabulated at the NODES, and in each regime its own
    copula, fitted on the rows of that regime (window in log n_pe widened until it holds REGIME_ROWS rows of the regime, or all of them)."""

    NAMES = Library.NAMES
    NODES = NODES
    LEVELS = LEVELS
    MIN_ROWS = 800                     # rows of the window around a node (widened until it holds that many)
    REGIME_ROWS = 300                  # rows of a regime in the window of its copula
    ATOM_MIN, MAX_ATOMS = 0.005, 8     # a value held by at least this share of all the rows is an atom; at most this many atoms per number
    REGIME_ATOMS = (("core_share", "max"), ("width", "min"), ("grad", 0.0), ("sig_t", "min"))

    @staticmethod
    def _is(x, a):
        return np.abs(x - a) <= 1e-4 * max(1.0, abs(a))

    @staticmethod
    def _window(log_n, node, rows_min, mask=None):
        mask = np.ones(len(log_n), bool) if mask is None else mask
        half = 0.1
        while True:
            rows = mask & (np.abs(log_n - np.log(node)) < half)
            if rows.sum() >= rows_min or half > 6:
                return rows
            half *= 1.25

    @classmethod
    def _fit_tables(cls, xw, atom_values, rng):
        """Quantiles (7, L) of the continuous part, atom probabilities (7, A) and copula correlation (7, 7) of the rows ``xw``."""
        from scipy.special import ndtri
        quantiles = np.zeros((xw.shape[1], len(cls.LEVELS)))
        probs = np.zeros((xw.shape[1], cls.MAX_ATOMS))
        for j in range(xw.shape[1]):
            atom = np.zeros(len(xw), bool)
            for k, a in enumerate(atom_values[j]):
                if np.isfinite(a):
                    hit = cls._is(xw[:, j], a) & ~atom
                    probs[j, k] = hit.mean()
                    atom |= hit
            if (~atom).sum() >= 10:
                quantiles[j] = np.quantile(xw[~atom, j], cls.LEVELS)
            else:                                                           # (almost) only atoms: the quantiles of all the values, no atom
                probs[j] = 0.0
                quantiles[j] = np.quantile(xw[:, j], cls.LEVELS)
        scores = np.empty_like(xw)
        for j in range(xw.shape[1]):                                        # ties (the atoms) broken at random: the copula of a continuous latent
            order = np.lexsort((rng.random(len(xw)), xw[:, j]))
            r = np.empty(len(order))
            r[order] = np.arange(len(order))
            scores[:, j] = ndtri((r + 0.5) / len(order))
        c = np.corrcoef(scores.T) if len(xw) > 2 else np.eye(xw.shape[1])
        constant = ~np.isfinite(c).all(axis=0)
        c[constant, :], c[:, constant] = 0.0, 0.0
        c[np.arange(len(c)), np.arange(len(c))] = 1.0
        return quantiles, probs, c

    @classmethod
    def fit(cls, library, seed=0):
        """The law of a :class:`Library`. ``law.rows_used``: the rows of the window of each node."""
        from scipy.optimize import minimize
        rng = np.random.default_rng(seed)
        n = library.npe.astype(float)
        n_min = float(n.min())

        def nll(p):
            a, c = np.exp(p[0]), n_min - np.exp(p[1])
            return -np.sum(np.log(((n - c) / (n_min - c)) ** -a - ((n + 1 - c) / (n_min - c)) ** -a))
        best = minimize(nll, [0.0, 2.0], method="Nelder-Mead")
        x, log_n = library.numbers(), np.log(n)
        atom_values = np.full((len(cls.NAMES), cls.MAX_ATOMS), np.nan)
        for j in range(len(cls.NAMES)):
            v, c = np.unique(np.round(x[:, j], 4), return_counts=True)
            found = [float(np.median(x[cls._is(x[:, j], v[k]), j])) for k in np.argsort(c)[::-1][:cls.MAX_ATOMS] if c[k] / len(x) >= cls.ATOM_MIN]
            atom_values[j, :len(found)] = sorted(found)
        regime_atoms = []
        for name, which in cls.REGIME_ATOMS:
            a = atom_values[cls.NAMES.index(name)]
            a = a[np.isfinite(a)]
            regime_atoms.append(float(a.max() if which == "max" else a.min() if which == "min" else a[np.argmin(np.abs(a - which))]))
        regime = np.zeros(len(x), int)
        for bit, ((name, _), a) in enumerate(zip(cls.REGIME_ATOMS, regime_atoms)):
            regime |= cls._is(x[:, cls.NAMES.index(name)], a).astype(int) << bit
        n_regimes = 1 << len(cls.REGIME_ATOMS)
        quantiles = np.zeros((n_regimes, len(cls.NODES), len(cls.NAMES), len(cls.LEVELS)))
        atom_probs = np.zeros((n_regimes, len(cls.NODES), len(cls.NAMES), cls.MAX_ATOMS))
        corr = np.tile(np.eye(len(cls.NAMES)), (n_regimes, len(cls.NODES), 1, 1))
        regime_probs = np.zeros((len(cls.NODES), n_regimes))
        rows_used = []
        for i, node in enumerate(cls.NODES):
            rows = cls._window(log_n, node, cls.MIN_ROWS)
            regime_probs[i] = np.bincount(regime[rows], minlength=n_regimes) / rows.sum()
            rows_used.append(int(rows.sum()))
            for r in range(n_regimes):
                in_regime = regime == r
                if not in_regime.any():
                    continue
                w = cls._window(log_n, node, min(cls.REGIME_ROWS, int(in_regime.sum())), in_regime)
                quantiles[r, i], atom_probs[r, i], corr[r, i] = cls._fit_tables(x[w], atom_values, rng)
        law = cls.__new__(cls)
        law.alpha, law.shift, law.n_min, law.n_max = float(np.exp(best.x[0])), float(n_min - np.exp(best.x[1])), n_min, float(n.max())
        law.quantiles, law.atom_probs, law.corr, law.regime_probs = quantiles, atom_probs, corr, regime_probs
        law.atom_values, law.rows_used = atom_values, rows_used
        law._load_tables(library._raw_tables)
        return law

    def save(self, path):
        np.savez_compressed(path, alpha=self.alpha, shift=self.shift, n_min=self.n_min, n_max=self.n_max, nodes=self.NODES, levels=self.LEVELS,
                            quantiles=self.quantiles, corr=self.corr, atom_values=self.atom_values, atom_probs=self.atom_probs,
                            regime_probs=self.regime_probs, names=np.array(self.NAMES), **self._raw_tables)

    @classmethod
    def load(cls, path=LAW_FILE):
        d = _arrays(path)
        if not (tuple(d["names"]) == cls.NAMES and np.array_equal(d["nodes"], cls.NODES) and np.array_equal(d["levels"], cls.LEVELS)):
            raise ValueError(f"{path!r} is not a gamma law of this version (numbers, nodes or levels differ)")
        law = cls.__new__(cls)
        law.alpha, law.n_min, law.n_max, law.shift = float(d["alpha"]), float(d["n_min"]), float(d["n_max"]), float(d["shift"])
        law.atom_values, law.quantiles, law.atom_probs, law.corr, law.regime_probs = (d["atom_values"], d["quantiles"], d["atom_probs"], d["corr"],
                                                                                      d["regime_probs"])
        law._load_tables(d)
        return law

    def sample_npe(self, rng, npe_min=None):
        """n_pe of one event, at least ``npe_min`` if given (drawn in the tail of the power law above it)."""
        low = self.n_min if npe_min is None else max(_check_npe_min(npe_min, self.n_max), self.n_min)
        tail = ((low - self.shift) / (self.n_min - self.shift)) ** -self.alpha               # P(n_pe >= low): 1 without npe_min
        while True:
            n = int(np.floor(self.shift + (self.n_min - self.shift) * (tail * rng.random()) ** (-1.0 / self.alpha)))
            if n <= self.n_max:
                return max(n, int(low))

    def _inverse(self, u, atoms, probs, qc):
        """The value at probability ``u`` of the mixed distribution: atoms (values, probabilities) + continuous part (quantiles ``qc`` at LEVELS)."""
        keep = np.isfinite(atoms) & (probs > 0)
        atoms, probs = atoms[keep], probs[keep]
        if len(atoms) == 0:
            return float(np.interp(u, self.LEVELS, qc))
        pc = max(1.0 - probs.sum(), 0.0)
        below = lambda v: probs[atoms < v].sum()  # noqa: E731
        f = [pc * self.LEVELS[l] + below(qc[l]) for l in range(len(qc))]  # noqa: E741
        xs = list(qc)
        for a, p in zip(atoms, probs):
            lo = pc * float(np.interp(a, qc, self.LEVELS)) + below(a)
            f += [lo, lo + p]
            xs += [a, a]
        f, xs = np.array(f), np.array(xs)
        order = np.lexsort((xs, f))
        return float(np.interp(u, f[order], xs[order]))

    def sample_numbers(self, n, rng):
        """The 7 numbers given n_pe = ``n``, a dict keyed by ``NAMES``."""
        from scipy.special import ndtr
        pos = np.interp(np.log(n), np.log(self.NODES), np.arange(len(self.NODES)))
        i = min(int(pos), len(self.NODES) - 2)
        w = pos - i
        p_regime = np.clip((1 - w) * self.regime_probs[i] + w * self.regime_probs[i + 1], 0, None)
        r = int(rng.choice(len(p_regime), p=p_regime / p_regime.sum())) if len(p_regime) > 1 else 0
        q = (1 - w) * self.quantiles[r, i] + w * self.quantiles[r, i + 1]
        pa = (1 - w) * self.atom_probs[r, i] + w * self.atom_probs[r, i + 1]
        c = (1 - w) * self.corr[r, i] + w * self.corr[r, i + 1]
        chol = np.linalg.cholesky(c + 1e-9 * np.eye(len(c)))
        u = ndtr(chol @ rng.normal(size=len(self.NAMES)))
        values = [self._inverse(u[j], self.atom_values[j], pa[j], q[j]) for j in range(len(self.NAMES))]
        return dict(zip(self.NAMES, values))


class KnownGapsWarning(UserWarning):
    """Emitted once when a generator whose law has known gaps against the simulation is created (protons, muons); the text names the validated range
    and the gaps. Silence it with ``warnings.filterwarnings("ignore", category=KnownGapsWarning)``."""


@lru_cache(maxsize=1024)
def voltage_drop_factor(nsb_mhz):
    """What the signal of a synthetic shower is multiplied by for a sky of ``nsb_mhz`` (MHz per pixel, sst1mpipe convention): the charge drop of the
    SiPMs of telescope 22 at this NSB over the one already in the laws, at ``LAW_NSB_MHZ``
    (:func:`triggerkit.camera.voltage_drop.charge_drop_at_rate`). 1.035 at 100 MHz, 1 at 300, 0.889 at 1000, 0.754 at 2000. One factor for the whole
    camera (``RealNoise`` has one per pixel); the signal is scaled, its p.e. are not thinned. It holds for the laws shipped with the package and for
    any law fitted on a production tuned for 300 MHz. ``ValueError`` for an NSB the model does not cover."""
    from triggerkit.camera.voltage_drop import charge_drop_at_rate
    return charge_drop_at_rate(22, float(nsb_mhz)) / charge_drop_at_rate(22, LAW_NSB_MHZ)


def _check_npe_min(npe_min, largest):
    """``npe_min`` as a whole number of p.e.; refused above the ``largest`` n_pe of the law."""
    if not npe_min <= largest:
        raise ValueError(f"npe_min must be at most {int(largest)}, the largest n_pe of the law, got {npe_min!r}")
    return int(np.ceil(npe_min))


class ShowerGenerator:
    """What every synthetic shower shares: the camera, the pulse calibrated on ``law.kernel``, the single-p.e. spectrum, the drawing of p.e. inside
    the camera, the core ellipse and the electronics. ``seed``: anything ``numpy.random.default_rng`` takes; ``spe=False``: every p.e. has amplitude 1."""

    def __init__(self, law, seed, spe=True):
        self.law, self.rng, self.spe = law, np.random.default_rng(seed), spe
        self.pixels = sst1m.pixel_positions()
        self.tree = cKDTree(self.pixels)
        d, _ = self.tree.query(self.pixels, k=2)
        self.pitch = float(d[:, 1].min())
        self.patch_of_pixel = np.asarray(sst1m.patch_of_pixel())
        scale, shift, self.pulse_rms = calibrate_pulse(law.kernel)
        self.pulse = Pulse(scale, shift)
        x, c = true_signal.load_spe(SPE_FILE)
        self.spe_x, self.spe_c = x, c
        self.spe_mean = float(np.interp((np.arange(20000) + 0.5) / 20000, c, x).mean())

    def _in_camera(self, x, y):
        dist, pixel = self.tree.query(np.c_[x, y])
        return pixel, dist < 0.6 * self.pitch                 # 0.577 pitch is the corner of a hexagon

    def _core(self, n, p, cx, cy, psi):
        rng = self.rng
        g = p["skew"]
        if abs(g) > 0.1:
            shape = 4.0 / g ** 2
            u = np.sign(g) * (rng.gamma(shape, size=n) - shape) / np.sqrt(shape) * p["length"]
        else:
            u = rng.normal(size=n) * p["length"]
        v = rng.normal(size=n) * p["width"]
        t = p["t0"] + p["grad"] * u + rng.normal(size=n) * p["sig_t"]
        return cx + u * np.cos(psi) - v * np.sin(psi), cy + u * np.sin(psi) + v * np.cos(psi), t

    def _photons(self, draw, n, forbidden=None):
        """``n`` p.e. inside the camera from ``draw(m) -> x, y, t`` (those outside, or on a ``forbidden`` pixel, are drawn again, at most 20 times)."""
        pixel, time, xs, ys = np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0)
        for _ in range(20):
            if len(pixel) >= n:
                break
            x, y, t = draw(max(2 * (n - len(pixel)), 8))
            p, ok = self._in_camera(x, y)
            if forbidden is not None:
                ok &= ~forbidden[p]
            pixel, time, xs, ys = np.r_[pixel, p[ok]], np.r_[time, t[ok]], np.r_[xs, x[ok]], np.r_[ys, y[ok]]
        self._drawn.append((xs[:n], ys[:n]))
        return pixel[:n], time[:n]

    def _amp(self, m):
        """``m`` p.e. amplitudes from the single-p.e. spectrum of the production, mean 1 (all 1 if ``spe`` is False)."""
        return np.interp(self.rng.random(m), self.spe_c, self.spe_x) / self.spe_mean if self.spe else np.ones(m)

    @staticmethod
    def _place(time, t0):
        """The start times moved together so that their median is ``t0`` (samples), the delays between the p.e. kept; unchanged if ``t0`` is None."""
        return time if t0 is None else time + (float(t0) - np.median(time))

    @staticmethod
    def _at_nsb(signal, nsb_mhz):
        """``signal`` as float32, with the voltage drop of a sky of ``nsb_mhz`` (unchanged if None)."""
        return (signal if nsb_mhz is None else signal * voltage_drop_factor(nsb_mhz)).astype(np.float32)

    def electronics(self, pixel, time, amplitude=None):
        """``(signal (432, 82) float64 ADC, true_image (432,) int32)`` of p.e. on ``pixel`` (indices) starting at ``time`` (samples): each adds
        amplitude (single-p.e. spectrum, mean 1, drawn here unless given) x pulse to its patch."""
        patch = self.patch_of_pixel[pixel]
        if amplitude is None:
            amplitude = self._amp(len(pixel))
        signal = np.zeros((sst1m.N_PATCHES, N_SAMPLES), np.float64)
        first = np.floor(time).astype(int)
        for j in range(KERNEL_SPAN + 1):
            sample = first + j
            ok = (sample >= 0) & (sample < N_SAMPLES)
            np.add.at(signal, (patch[ok], sample[ok]), amplitude[ok] * self.pulse(sample[ok] - time[ok]))
        return signal, np.bincount(patch, minlength=sst1m.N_PATCHES).astype(np.int32)


class GammaGenerator(ShowerGenerator):
    """Synthetic gammas from a :class:`ShowerLaw` (default: the law shipped with the package). ``event()`` gives one gamma.

    Example, one ``r0alpha`` event on synthetic noise::

        gammas, nsb = GammaGenerator(seed=1), NsbGenerator(seed=2)
        signal, true_image, info = gammas.event()
        r0alpha = np.clip(np.rint(nsb.event() + signal), 0, 255).astype(np.uint8)
    """

    def __init__(self, law=None, seed=None, spe=True):
        super().__init__(ShowerLaw.load() if law is None else law, seed, spe=spe)

    def _halo(self, n, p, cx, cy, psi, npe_bin):
        law, rng = self.law, self.rng
        t = p["t0"] + law.draw(law.halo_dt, npe_bin, n, rng)
        edges, cdf = law.halo_uv
        nb = len(edges) - 1
        cell = np.minimum(np.searchsorted(cdf[npe_bin], rng.random(n)), nb * nb - 1)
        step = edges[1] - edges[0]
        u = edges[cell // nb] + rng.random(n) * step
        v = edges[cell % nb] + rng.random(n) * step
        if rng.random() < 0.5:                                  # the measurement fixes the sign of u by the skewness of the core; v has no preferred sign
            v = -v
        return cx + u * np.cos(psi) - v * np.sin(psi), cy + u * np.sin(psi) + v * np.cos(psi), t

    def event(self, t0=None, nsb_mhz=None, npe_min=None):
        """``(signal (432, 82) float32 ADC, true_image (432,) int32, info dict)`` of one synthetic gamma. ``info``: ``npe`` (p.e. in the camera), the
        centre ``cx``, ``cy`` (cm), the orientation ``psi`` (rad), ``n_core`` (p.e. of the core), every p.e. (drawn position ``x``, ``y``, ``pixel``,
        start ``time`` in samples, ``amplitude`` before the voltage drop; the core first, then the halo), the 7 numbers (``p_<name>``).

        ``t0``: where the event is in the 82 samples. None (default): drawn by the law, as in the production (median start of the p.e. around
        sample 19.5, 5-95 % 15.9-20.8). A number: all the p.e. moved together so that the median of their start times is ``t0`` (samples, may be
        fractional), the delays inside the shower kept as drawn; the pulse of a p.e. lasts ~16 samples and what falls outside 0-81 is cut.

        ``nsb_mhz``: the NSB of the sky the event is for, in MHz (sst1mpipe convention, the number given to ``RealNsbGenerator``): the signal is
        multiplied by :func:`~triggerkit.synthetic.gammas.voltage_drop_factor`. None (default): the signal as the law gives it, right for 300 MHz.
        ``true_image`` and ``info`` do not change.

        ``npe_min``: only events with at least this number of p.e. in the camera (``info["npe"] >= npe_min``), drawn directly from the part of the law
        above it: the same events as a cut on ``npe``, without the time lost on the rejected ones. None (default): the whole law (>= 12 p.e.).
        ``ValueError`` above the largest n_pe of the law."""
        law, rng = self.law, self.rng
        n = law.sample_npe(rng, npe_min)
        centre = self.pixels[rng.integers(len(self.pixels))] + rng.uniform(-0.5, 0.5, 2) * self.pitch
        psi = rng.uniform(0, 2 * np.pi)
        p = law.sample_numbers(n, rng)
        n_core = int(round(p["core_share"] * n))
        npe_bin = int(np.searchsorted(law.npe_bins, n, side="right") - 1)
        self._drawn = []                                        # the drawn positions (x, y) of the core, then of the halo
        pixel, time = self._photons(lambda m: self._core(m, p, centre[0], centre[1], psi), n_core)
        if n - len(pixel) > 0:
            p2, t2 = self._photons(lambda m: self._halo(m, p, centre[0], centre[1], psi, npe_bin), n - len(pixel))
            pixel, time = np.r_[pixel, p2], np.r_[time, t2]
        if npe_min is not None and len(pixel) < npe_min:         # some p.e. could not be placed in the camera: another event
            return self.event(t0, nsb_mhz, npe_min)
        time = self._place(time, t0)
        amplitude = self._amp(len(pixel))
        signal, true_image = self.electronics(pixel, time, amplitude)
        return self._at_nsb(signal, nsb_mhz), true_image, dict(npe=len(pixel), cx=centre[0], cy=centre[1], psi=psi, n_core=n_core,
                                                           x=np.concatenate([d[0] for d in self._drawn]), y=np.concatenate([d[1] for d in self._drawn]),
                                                           pixel=pixel, time=time, amplitude=amplitude, **{f"p_{name}": value for name, value in p.items()})
