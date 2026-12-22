"""Synthetic protons for the SST-1M trigger: a statistical law of proton images (no event list), then the p.e. and the electronics of the gammas.

.. warning::

   KNOWN GAPS (law of 2026-12-08, checked against simulated protons never used by the fit). Validated: what the trigger sees (n_pe, brightest
   patch7 in p.e. and in ADC, patches >= 1 and >= 3 p.e.) agrees within a few % from 12 to ~300 p.e., and a hex CNN trained to reject these
   protons rejects the SIMULATED test protons as well as the same network trained on simulated protons (AUC gamma vs proton 0.547 against 0.553,
   protons passing the cut at 1 % of the NSB 0.150 against 0.144). Not reproduced:

   * the bright events (> ~200-300 p.e.) are too spread: above 300 p.e. the brightest patch holds 55 p.e. against 95; a network trained on them
     separates big SYNTHETIC protons from gammas much better than simulated ones (AUC 0.84-0.91 against 0.70-0.72 above 200 p.e.): they carry a
     learnable artefact, and the network trained on them separates simulated protons of 50-200 p.e. a little less well (0.53 / 0.63 against
     0.57 / 0.68);
   * a few too many islands at 50-300 p.e. (2.92 against 2.76 at 100-300 p.e.: the main islands, lengthened by the size closure, sometimes split);
   * the time spread of the diffuse light over the whole camera is a little too wide (it is right in the brightest patch7, the one the trigger
     uses).

   A :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` repeats this when a :class:`ProtonGenerator` is created.

A proton image = a MAIN island + K - 1 SATELLITE islands + DIFFUSE light (:func:`triggerkit.synthetic.measure.measure_protons` measures them on
the simulated protons: islands = connected groups of pixels >= PIXEL_MIN p.e. holding >= ISLAND_MIN p.e.). The law (:meth:`ProtonLaw.fit`):

* n_pe: discrete power law ``P(n_pe >= k) = (k / 12)^-alpha``, cut at the largest measured n_pe;
* given n_pe, the event numbers (K, share of n_pe in the main island, length / width / skewness of the main island, its t0, time gradient and time
  spread, the median start time of the diffuse light - t0 and its rms): a Gaussian copula (:class:`~triggerkit.synthetic.copula.ConditionalCopula`);
  K is rounded to an integer; an event without diffuse light on a patch without island pixels takes the diffuse timing of an event of about the
  same n_pe;
* given n_pe, each satellite (share of n_pe in it, centroid ``u`` and ``abs(v)`` in the main frame, size, time offset): a copula of the same kind per rank
  group (2nd island, 3rd, 4th and further);
* the diffuse light: pooled 2D histogram of its position in the main frame per n_pe bin; its start times = t0 + the event's median diffuse time
  (copula) + a draw from the pooled histogram of (t - t0 - median) of its n_pe bin and of its distance to the main island (the diffuse light near
  the island arrives with it, the far light is more spread);
* the probability of an image WITHOUT any island (all its light diffuse) given n_pe; such an image takes its light from its own pooled histograms.

A draw: n_pe, the event numbers, K - 1 satellites (sorted by decreasing share, the sign of v at random); the diffuse share is the rest (the
satellites are scaled down if the islands would exceed 98 %); the p.e. counts are a multinomial draw of n_pe with those shares, each island raised
to ISLAND_MIN p.e. (taken from the diffuse light). Main island = the skewed ellipse of the gamma core, its p.e. drawn again (up to TRIES times)
until they form an island, then p.e. added (from the diffuse budget) until its island charge (pixels >= 1 p.e.) reaches its share; its length and
width are multiplied by a closure correction per n_pe node (:meth:`ProtonLaw.size_closure`: the synthetic main islands, measured like the simulated
ones, get the measured medians). Satellite = round Gaussian blob, its geometry drawn again (up to TRIES times) until it is at least SEPARATION pixel
pitches from the islands placed and forms an island by itself not touching them. Diffuse light never on an island pixel, and its p.e. on a pixel
that would join an island or form a new one are drawn again elsewhere. The main centre uniform over the camera, the orientation uniform; a p.e.
outside the camera is drawn again. Then the electronics of :class:`~triggerkit.synthetic.gammas.ShowerGenerator`.

Fitted on: the first 30 proton files of ``dataset_hdf5_v1`` (zenith 20 deg, ATM 53, 82 samples, the events with >= 12 p.e. that production
wrote: whatever selected them is part of the law).

Not modelled: correlations between satellites beyond their rank and the event's n_pe, the shape of a satellite (round), any structure of the
diffuse light beyond its pooled histograms.
"""
import os
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from triggerkit.synthetic.copula import LEVELS, NODES, ConditionalCopula, window
from triggerkit.synthetic.gammas import KnownGapsWarning, ShowerGenerator, ShowerLaw, _arrays, _check_npe_min

LAW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "proton_law.npz")
EVENT_NAMES = ("n_islands", "main_share", "length", "width", "skew", "t0", "grad", "sig_t", "diff_dt", "diff_rms")
SAT_NAMES = ("share", "u", "abs_v", "size", "dt")
RANK_GROUPS = ((1, 1), (2, 2), (3, 99))           # satellite rank (1 = the second island) of each group
SEPARATION = 1.5                                  # pixel pitches between the centre of a satellite and the island pixels already placed
PIXEL_MIN, ISLAND_MIN = 1.0, 3.0                  # the island rules of the measurement
TRIES = 20
KNOWN_GAPS = ("synthetic protons: validated within a few % on what the trigger sees from 12 to ~300 p.e. and by a training test (a CNN trained on them "
              "rejects simulated protons as well as one trained on simulated protons); known gaps: events above ~200-300 p.e. too spread (a network "
              "can tell them from simulated ones), slightly too many islands at 50-300 p.e., diffuse time spread a little too wide. See the docstring "
              "of triggerkit.synthetic.protons.")


class ProtonLaw:
    """The law of the proton images (see the module docstring): ``ProtonLaw.fit(measures)``, ``law.size_closure(measures)``, ``law.save(path)``;
    ``ProtonLaw.load()`` gives the law shipped with the package (``LAW_FILE``, fitted on 2026-12-08)."""

    @classmethod
    def fit(cls, measures, kernel=None):
        """The law from the measurements of :func:`~triggerkit.synthetic.measure.measure_protons` (an ``.npz`` path or its dict). ``kernel``: the mean
        single-p.e. patch response (default: the one of the gamma law shipped with the package; the electronics are the same)."""
        from scipy.optimize import minimize_scalar
        d = _arrays(measures)
        kernel = ShowerLaw.load().kernel if kernel is None else kernel
        n_all = d["npe"].astype(float)
        none = d["n_islands"] == 0
        ok = np.isfinite(d["t0"]) & np.isfinite(d["sig_t"]) & ~none
        n = d["npe"][ok].astype(float)
        n_min = float(n_all.min())
        law = cls()
        nll = lambda a: -np.sum(np.log((n_all / n_min) ** -a - ((n_all + 1) / n_min) ** -a))  # noqa: E731
        law.alpha, law.n_min, law.n_max = float(minimize_scalar(nll, bounds=(0.2, 4.0), method="bounded").x), n_min, float(n_all.max())
        law.p_none = np.array([none[window(np.log(n_all), node)].mean() for node in NODES])
        x = np.c_[[d[k][ok] for k in EVENT_NAMES]].T
        missing = ~np.isfinite(x[:, -2:]).all(axis=1)                      # no diffuse light on a patch without island pixels: diffuse timing of
        if missing.any():                                                  # an event of about the same n_pe
            rng = np.random.default_rng(0)
            have = np.flatnonzero(~missing)
            order = have[np.argsort(n[have])]
            idx = np.searchsorted(n[order], n[missing]).clip(0, len(order) - 1)
            x[np.flatnonzero(missing)[:, None], [x.shape[1] - 2, x.shape[1] - 1]] = x[order[np.clip(idx + rng.integers(-50, 51, len(idx)), 0, len(order) - 1)]][:, -2:]
        law.event = ConditionalCopula.fit(x, np.log(n))
        event_index = np.flatnonzero(ok)                                   # the rows kept, to find the n_pe of each satellite
        keep = np.isin(d["sat_event"].astype(int), event_index) & np.isfinite(d["sat_dt"])
        sat_n = d["npe"][d["sat_event"][keep].astype(int)].astype(float)
        sat_share = d["sat_ratio"][keep] * d["main_share"][d["sat_event"][keep].astype(int)]          # charge of the satellite / all the charge
        sat = np.c_[sat_share, d["sat_u"][keep], np.abs(d["sat_v"][keep]), d["sat_size"][keep], d["sat_dt"][keep]]
        rank = d["sat_rank"][keep]
        law.satellites = [ConditionalCopula.fit(sat[(rank >= lo) & (rank <= hi)], np.log(sat_n[(rank >= lo) & (rank <= hi)])) for lo, hi in RANK_GROUPS]
        law.npe_bins = d["npe_bins"]
        law.diffuse_uv = d["diffuse_uv"], d["uv_bins"]
        law.diffuse_dt = d["diffuse_dt"], d["dt_bins"]
        law.diffuse0_uv, law.diffuse0_dt = d["diffuse0_uv"], d["diffuse0_dt"]
        law.diffuse_z = d["diffuse_z"], d["z_bins"]
        law.diffuse_r_dt = d["diffuse_r_dt"], d["r_bins"], d["rdt_bins"]
        law.kernel = kernel
        law.size_corr = np.ones((len(NODES), 2))
        return law

    def size_closure(self, measures, n_events=3000, iterations=2, seed=0):
        """Correct the length and width of the main island per n_pe node so that the synthetic main islands, MEASURED like the simulated ones
        (brightest group of pixels >= PIXEL_MIN, moments, pixel size removed), have the measured medians: the threshold of the measurement trims
        the edges of the generated ellipse (without this, 15-35 % too short). Updates ``size_corr``; returns per node ``(node, length real, width
        real, length synthetic, width synthetic)``, synthetic before the last correction."""
        from triggerkit.synthetic.measure import moments
        d = _arrays(measures)
        keep = d["n_islands"] > 0
        n_real, real = d["npe"][keep].astype(float), np.c_[d["length"][keep], d["width"][keep]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", KnownGapsWarning)
            gen = ProtonGenerator(self, seed=seed)
        var_pix = 5 * gen.pitch ** 2 / 72
        report = []
        for _ in range(iterations):
            gen.law = self
            rows = []
            while len(rows) < n_events:
                _, _, p = gen.event()
                if p["n_islands"] == 0:
                    continue
                q = np.bincount(p["pixel"], p["amplitude"], minlength=len(gen.pixels))
                lit = np.flatnonzero(q >= PIXEL_MIN)
                if not len(lit):
                    continue
                lab = gen._components(lit)
                charge = np.bincount(lab, q[lit])
                if charge.max() < ISLAND_MIN:
                    continue
                m = lit[lab == np.argmax(charge)]
                _, _, lam, _ = moments(gen.pixels[m, 0], gen.pixels[m, 1], q[m], var_pix)
                rows.append((p["npe"], np.sqrt(max(lam[1] - var_pix, 0.1 * var_pix)), np.sqrt(max(lam[0] - var_pix, 0.1 * var_pix))))
            syn = np.array(rows, float)
            report = []
            for i, node in enumerate(NODES):
                a = window(np.log(n_real), node, 800)
                b = window(np.log(syn[:, 0]), node, 200)
                ratio = np.median(real[a], axis=0) / np.maximum(np.median(syn[b, 1:], axis=0), 1e-3)
                self.size_corr[i] *= np.clip(ratio, 0.5, 2.0)
                report.append((node, *np.median(real[a], axis=0), *np.median(syn[b, 1:], axis=0)))
        return report

    def save(self, path):
        arrays = dict(alpha=self.alpha, n_min=self.n_min, n_max=self.n_max, npe_bins=self.npe_bins, diffuse_uv=self.diffuse_uv[0], uv_bins=self.diffuse_uv[1],
                      diffuse_dt=self.diffuse_dt[0], dt_bins=self.diffuse_dt[1], kernel=self.kernel, event_q=self.event.quantiles, event_c=self.event.corr,
                      nodes=NODES, levels=LEVELS, p_none=self.p_none, diffuse0_uv=self.diffuse0_uv, diffuse0_dt=self.diffuse0_dt,
                      diffuse_z=self.diffuse_z[0], z_bins=self.diffuse_z[1], diffuse_r_dt=self.diffuse_r_dt[0], r_bins=self.diffuse_r_dt[1],
                      rdt_bins=self.diffuse_r_dt[2], size_corr=self.size_corr)
        for g, c in enumerate(self.satellites):
            arrays[f"sat{g}_q"], arrays[f"sat{g}_c"] = c.quantiles, c.corr
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path=LAW_FILE):
        d = _arrays(path)
        if not (np.array_equal(d["nodes"], NODES) and np.array_equal(d["levels"], LEVELS) and "size_corr" in d):
            raise ValueError(f"{path!r} is not a proton law of this version (nodes, levels or size closure differ)")
        law = cls()
        law.alpha, law.n_min, law.n_max = float(d["alpha"]), float(d["n_min"]), float(d["n_max"])
        law.event = ConditionalCopula(d["event_q"], d["event_c"])
        law.satellites = [ConditionalCopula(d[f"sat{g}_q"], d[f"sat{g}_c"]) for g in range(len(RANK_GROUPS))]
        law.npe_bins, law.kernel = d["npe_bins"], d["kernel"]
        law.diffuse_uv = d["diffuse_uv"], d["uv_bins"]
        law.diffuse_dt = d["diffuse_dt"], d["dt_bins"]
        law.p_none, law.diffuse0_uv, law.diffuse0_dt = d["p_none"], d["diffuse0_uv"], d["diffuse0_dt"]
        law.diffuse_z = d["diffuse_z"], d["z_bins"]
        law.diffuse_r_dt = d["diffuse_r_dt"], d["r_bins"], d["rdt_bins"]
        law.size_corr = d["size_corr"]
        return law

    def sample_npe(self, rng, npe_min=None):
        """n_pe of one event, at least ``npe_min`` if given (drawn in the tail of the power law above it)."""
        low = self.n_min if npe_min is None else max(_check_npe_min(npe_min, self.n_max), self.n_min)
        tail = (low / self.n_min) ** -self.alpha                                             # P(n_pe >= low): 1 without npe_min
        while True:
            n = int(np.floor(self.n_min * (tail * rng.random()) ** (-1.0 / self.alpha)))
            if n <= self.n_max:
                return max(n, int(low))


class ProtonGenerator(ShowerGenerator):
    """Synthetic protons from a :class:`ProtonLaw` (default: the law shipped with the package). ``event()`` gives one proton. Read the known gaps
    in the module docstring: a :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` is emitted when the generator is created."""

    def __init__(self, law=None, seed=None, spe=True):
        warnings.warn(KNOWN_GAPS, KnownGapsWarning, stacklevel=2)
        super().__init__(ProtonLaw.load() if law is None else law, seed, spe=spe)
        law = self.law
        hist, edges = law.diffuse_uv
        h = hist.reshape(len(hist), -1)
        self.diffuse_cdf = np.cumsum(h, axis=1) / np.maximum(h.sum(axis=1, keepdims=True), 1e-12)
        h0 = law.diffuse0_uv.reshape(len(law.diffuse0_uv), -1)
        self.diffuse0_cdf = np.cumsum(h0, axis=1) / np.maximum(h0.sum(axis=1, keepdims=True), 1e-12)
        self.dt0_cdf = np.c_[np.zeros(len(law.diffuse0_dt)), np.cumsum(law.diffuse0_dt, axis=1) / np.maximum(law.diffuse0_dt.sum(axis=1, keepdims=True), 1e-12)]
        h, self.r_bins, self.rdt_bins = law.diffuse_r_dt
        self.rdt_cdf = np.concatenate([np.zeros(h.shape[:2] + (1,)), np.cumsum(h, axis=2) / np.maximum(h.sum(axis=2, keepdims=True), 1e-12)], axis=2)
        d2 = ((self.pixels[:, None, :] - self.pixels[None, :, :]) ** 2).sum(-1)
        self.adjacency = d2 < (1.2 * self.pitch) ** 2

    def _components(self, lit):
        """Labels of the connected groups of the ``lit`` pixels (indices)."""
        _, lab = connected_components(csr_matrix(self.adjacency[np.ix_(lit, lit)]), directed=False)
        return lab

    def _satellite_ok(self, pixel, amp, placed_lit):
        """The p.e. form an island by themselves (a group of pixels >= PIXEL_MIN holding >= ISLAND_MIN) none of whose lit pixels is on or next to a
        lit pixel of the islands already placed (otherwise the measurement would merge them)."""
        q = np.bincount(pixel, amp, minlength=len(self.pixels))
        lit = np.flatnonzero(q >= PIXEL_MIN)
        if len(lit) == 0 or not (np.bincount(self._components(lit), q[lit]) >= ISLAND_MIN).any():
            return False
        return not (placed_lit.any() and self.adjacency[np.ix_(lit, np.flatnonzero(placed_lit))].any())

    def _island_charge(self, pixel, amp):
        """The charge of the brightest island (group of pixels >= PIXEL_MIN) of these p.e. alone: what the measurement calls the island."""
        q = np.bincount(pixel, amp, minlength=len(self.pixels))
        lit = np.flatnonzero(q >= PIXEL_MIN)
        return float(np.bincount(self._components(lit), q[lit]).max()) if len(lit) else 0.0

    def _top_up(self, draw, part, target, budget):
        """Add p.e. of ``draw`` (taken from the diffuse ``budget``) until the island charge of ``part`` reaches ``target`` (at most 3 rounds): the
        measured share of an island is the charge of its pixels >= PIXEL_MIN, the light of its fainter pixels counts as diffuse."""
        pixel, time, amp = part
        for _ in range(3):
            take = min(int(round(target - self._island_charge(pixel, amp))), budget)
            if take <= 0:
                break
            p2, t2 = self._photons(draw, take)
            pixel, time, amp = np.r_[pixel, p2], np.r_[time, t2], np.r_[amp, self._amp(len(p2))]
            budget -= len(p2)
        return (pixel, time, amp), budget

    def _diffuse(self, draw, n, q_isl, occupied):
        """n diffuse p.e. from ``draw``, never on an island pixel; then, as in the measurement (where the diffuse light is by definition outside
        the islands), the diffuse p.e. of a pixel that would join an island or make a new one are drawn again elsewhere (at most 10 rounds)."""
        pixel, time = self._photons(draw, n, forbidden=occupied)
        amp = self._amp(len(pixel))
        banned = occupied.copy()
        island_lit = q_isl >= PIXEL_MIN
        for _ in range(10):
            q = q_isl + np.bincount(pixel, amp, minlength=len(self.pixels))
            lit = np.flatnonzero(q >= PIXEL_MIN)
            if len(lit) == 0:
                break
            lab = self._components(lit)
            touches = np.bincount(lab, island_lit[lit]) > 0
            charge = np.bincount(lab, q[lit])
            bad_group = touches | (charge >= ISLAND_MIN)
            bad = lit[bad_group[lab] & ~island_lit[lit]]
            move = np.isin(pixel, bad)
            if not move.any():
                break
            banned[bad] = True
            p2, t2 = self._photons(draw, int(move.sum()), forbidden=banned)
            keep = ~move
            pixel, time, amp = np.r_[pixel[keep], p2], np.r_[time[keep], t2], np.r_[amp[keep], self._amp(len(p2))]
        return pixel, time, amp

    def _finish(self, parts, info, t0, nsb_mhz, npe_min):
        pixel = np.concatenate([p for p, _, _ in parts])
        if npe_min is not None and len(pixel) < npe_min:         # some p.e. could not be placed in the camera: another event
            return self.event(t0, nsb_mhz, npe_min)
        time = self._place(np.concatenate([t for _, t, _ in parts]), t0)
        amplitude = np.concatenate([a for _, _, a in parts])
        signal, true_image = self.electronics(pixel, time, amplitude)
        info.update(npe=len(pixel), pixel=pixel, time=time, amplitude=amplitude)
        return self._at_nsb(signal, nsb_mhz), true_image, info

    def _no_island(self, n, t_main, t0, nsb_mhz, npe_min):
        """An image without any island: its n p.e. from the pooled histograms of such images, around a centre uniform over the camera."""
        law, rng = self.law, self.rng
        npe_bin = int(np.searchsorted(law.npe_bins, n, side="right") - 1)
        centre = self.pixels[rng.integers(len(self.pixels))] + rng.uniform(-0.5, 0.5, 2) * self.pitch
        psi = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(psi), np.sin(psi)
        edges = law.diffuse_uv[1]
        nb, step = len(edges) - 1, edges[1] - edges[0]

        def draw(m):
            cell = np.minimum(np.searchsorted(self.diffuse0_cdf[npe_bin], rng.random(m)), nb * nb - 1)
            u = edges[cell // nb] + rng.random(m) * step
            v = edges[cell % nb] + rng.random(m) * step
            return centre[0] + u * c - v * s, centre[1] + u * s + v * c, t_main + np.interp(rng.random(m), self.dt0_cdf[npe_bin], law.diffuse_dt[1])
        self._drawn = []
        none = np.zeros(len(self.pixels), bool)
        part = self._diffuse(draw, n, np.zeros(len(self.pixels)), none)
        return self._finish([part], dict(n_islands=0, diffuse=len(part[0]), main=0, sat_counts=[]), t0, nsb_mhz, npe_min)

    def event(self, t0=None, nsb_mhz=None, npe_min=None):
        """``(signal (432, 82) float32 ADC, true_image (432,) int32, info dict)`` of one synthetic proton. ``info``: ``npe`` (p.e. in the camera),
        ``n_islands`` (islands drawn), the p.e. of the main island (``main``), of each satellite (``sat_counts``) and of the diffuse light
        (``diffuse``), and every p.e. (``pixel``, ``time``, ``amplitude``; the islands first, then the diffuse light).

        ``t0``: where the event is in the 82 samples. None (default): drawn by the law, as in the production (median start of the p.e. around
        sample 19.0, 5-95 % 15.7-21.7). A number: all the p.e. moved together so that the median of their start times is ``t0`` (samples, may be
        fractional), the delays inside the shower kept as drawn; what falls outside 0-81 is cut.

        ``nsb_mhz``: the NSB of the sky the event is for, in MHz (sst1mpipe convention, the number given to ``RealNsbGenerator``): the signal is
        multiplied by :func:`~triggerkit.synthetic.gammas.voltage_drop_factor`. None (default): the signal as the law gives it, right for 300 MHz.
        ``true_image`` and ``info`` do not change.

        ``npe_min``: only events with at least this number of p.e. in the camera (``info["npe"] >= npe_min``), drawn directly from the part of the law
        above it: the same events as a cut on ``npe``, without the time lost on the rejected ones. None (default): the whole law (>= 12 p.e.).
        ``ValueError`` above the largest n_pe of the law. The protons above ~200-300 p.e. are too spread (module docstring): a high ``npe_min``
        keeps mostly those."""
        law, rng = self.law, self.rng
        n = law.sample_npe(rng, npe_min)
        e = dict(zip(EVENT_NAMES, law.event.sample(n, rng)[0]))
        if rng.random() < np.interp(np.log(n), np.log(NODES), law.p_none):
            return self._no_island(n, e["t0"], t0, nsb_mhz, npe_min)
        k = max(int(round(e["n_islands"])), 1)
        sats = []
        for rank in range(1, k):
            g = next(i for i, (lo, hi) in enumerate(RANK_GROUPS) if lo <= rank <= hi)
            sats.append(dict(zip(SAT_NAMES, law.satellites[g].sample(n, rng)[0]), group=g))
        sats.sort(key=lambda s: -s["share"])
        main = float(np.clip(e["main_share"], 0.0, 0.98))
        shares = np.array([max(s["share"], 0.0) for s in sats])
        if main + shares.sum() > 0.98:
            shares *= max(0.98 - main, 0.0) / shares.sum()
        diffuse = 1.0 - main - shares.sum()
        counts = rng.multinomial(n, np.r_[diffuse, main, shares])
        for j in range(1, len(counts)):                                   # every island holds at least ISLAND_MIN p.e. (taken from the diffuse light)
            extra = min(max(int(ISLAND_MIN) - counts[j], 0), counts[0])
            counts[j] += extra
            counts[0] -= extra
        centre = self.pixels[rng.integers(len(self.pixels))] + rng.uniform(-0.5, 0.5, 2) * self.pitch
        psi = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(psi), np.sin(psi)
        to_camera = lambda u, v: (centre[0] + u * c - v * s, centre[1] + u * s + v * c)  # noqa: E731
        npe_bin = int(np.searchsorted(law.npe_bins, n, side="right") - 1)
        self._drawn = []
        corr = [np.interp(np.log(n), np.log(NODES), law.size_corr[:, j]) for j in range(2)]
        p = dict(length=max(e["length"] * corr[0], 0.05), width=max(e["width"] * corr[1], 0.05), skew=float(np.clip(e["skew"], 0, 1.5)), t0=e["t0"], grad=e["grad"],
                 sig_t=max(e["sig_t"], 0.0))
        nothing = np.zeros(len(self.pixels), bool)
        for _ in range(TRIES):                                        # the main island is an island, as in the measurement
            pixel, time = self._photons(lambda m: self._core(m, p, centre[0], centre[1], psi), counts[1])
            amp = self._amp(len(pixel))
            if self._satellite_ok(pixel, amp, nothing):
                break
        core = lambda m: self._core(m, p, centre[0], centre[1], psi)  # noqa: E731
        main_part, budget = self._top_up(core, (pixel, time, amp), counts[1], int(counts[0]))
        parts = [main_part]
        q_isl = np.bincount(main_part[0], main_part[2], minlength=len(self.pixels)).astype(float)
        for sat, count in zip(sats, counts[2:]):
            last = None
            for attempt in range(TRIES):                              # a satellite is a separate island, as in the measurement
                v0 = sat["abs_v"] * (1 if rng.random() < 0.5 else -1)
                placed = self.pixels[np.concatenate([pp for pp, _, _ in parts])]
                far = len(placed) == 0 or np.hypot(*(placed - np.array(to_camera(sat["u"], v0))).T).min() >= SEPARATION * self.pitch
                if far or attempt == TRIES - 1:
                    size = max(sat["size"], 0.05)

                    def blob(m, sat=sat, v0=v0, size=size):
                        x, y = to_camera(sat["u"] + rng.normal(size=m) * size, v0 + rng.normal(size=m) * size)
                        return x, y, p["t0"] + sat["dt"] + rng.normal(size=m) * p["sig_t"]
                    pp, tt = self._photons(blob, count)
                    last = (pp, tt, self._amp(len(pp)))
                    if far and self._satellite_ok(last[0], last[2], q_isl >= PIXEL_MIN):
                        break
                new = dict(zip(SAT_NAMES, law.satellites[sat["group"]].sample(n, rng)[0]))
                sat.update(u=new["u"], abs_v=new["abs_v"], size=new["size"], dt=new["dt"])           # its share stays (the counts are drawn)
            last, budget = self._top_up(blob, last, count, budget)   # after TRIES failures the last draw is kept anyway
            parts.append(last)
            q_isl += np.bincount(last[0], last[2], minlength=len(self.pixels))
        edges = law.diffuse_uv[1]
        nb, step = len(edges) - 1, edges[1] - edges[0]
        flip = 1 if rng.random() < 0.5 else -1
        d_dt = e["diff_dt"]

        def diffuse_draw(m):
            cell = np.minimum(np.searchsorted(self.diffuse_cdf[npe_bin], rng.random(m)), nb * nb - 1)
            u = edges[cell // nb] + rng.random(m) * step
            v = flip * (edges[cell % nb] + rng.random(m) * step)
            x, y = to_camera(u, v)
            r_bin = np.clip(np.searchsorted(self.r_bins, np.hypot(u, v) / self.pitch, side="right") - 1, 0, len(self.r_bins) - 2)
            dt = np.empty(m)
            for k in np.unique(r_bin):                                # start time - t0 - diff_dt from the histogram of its distance to the island
                sel = r_bin == k
                dt[sel] = np.interp(rng.random(sel.sum()), self.rdt_cdf[npe_bin, k], self.rdt_bins)
            return x, y, p["t0"] + d_dt + dt + rng.random(m)          # + U(0, 1): the measured start samples are whole samples
        occupied = np.zeros(len(self.pixels), bool)                  # the island pixels: no diffuse p.e. there
        occupied[np.concatenate([pp for pp, _, _ in parts])] = True
        dpart = self._diffuse(diffuse_draw, budget, q_isl, occupied)
        return self._finish(parts + [dpart], dict(n_islands=k, diffuse=len(dpart[0]), main=len(parts[0][0]), sat_counts=[len(x[0]) for x in parts[1:]]),
                            t0, nsb_mhz, npe_min)
