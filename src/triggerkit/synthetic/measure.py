"""The measurements the synthetic laws are fitted on, from the noise-free truth of converted simulations (``triggerkit-convert --true-signal``).

Each function reads shower files (``simulation/event/telescope/true_signal/tel_001``: ``true_signal_r0``, ``true_signal_r0_alpha``, ``pe_count``)
and returns a dict of arrays, the input of the matching fit (save it with ``np.savez(path, **measures)`` to keep it):

* :func:`measure_gammas` -> :class:`~triggerkit.synthetic.gammas.Library` -> :meth:`ShowerLaw.fit <triggerkit.synthetic.gammas.ShowerLaw.fit>`;
* :func:`measure_protons` -> :meth:`ProtonLaw.fit <triggerkit.synthetic.protons.ProtonLaw.fit>`, then :meth:`~triggerkit.synthetic.protons.ProtonLaw.size_closure`;
* :func:`measure_muons` twice: without a law, :meth:`MuonLaw.fit <triggerkit.synthetic.muons.MuonLaw.fit>` cannot run yet (it needs the numbers around
  the known circle), so a first law is fitted on a first pass made with the shipped law (or any law with the camera map and Cherenkov angle of the
  production), then the second pass is made with that law and the final law fitted on it.

The pixel charge in p.e. is the time integral of ``true_signal_r0`` divided by ``ADC_INTEGRAL_PER_PE`` (the integral of one p.e. in a pixel, measured on
the gamma production), clipped at 0. Choose the files: never the files of the test set the laws will be judged on.

Example, refitting the three laws (the files of the 2026-12 laws: gammas not in the statistics test list, protons 0-29, muons 0-69)::

    gamma_law = ShowerLaw.fit(Library(measure_gammas(gamma_files)))
    proton_measures = measure_protons(proton_files)
    proton_law = ProtonLaw.fit(proton_measures, gamma_law.kernel)
    proton_law.size_closure(proton_measures)
    first = MuonLaw.load()                                                   # camera map and Cherenkov angle of the production
    muon_law = MuonLaw.fit(measure_muons(muon_files, law=first), gamma_law.kernel)
"""
import h5py
import hdf5plugin  # noqa: F401  (the compression filters of the converted files)
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from triggerkit.camera import sst1m
from triggerkit.synthetic.muons import RHO, chord, theta_c
from triggerkit.synthetic.protons import ISLAND_MIN, PIXEL_MIN

ADC_INTEGRAL_PER_PE = 25.88                 # ADC, time integral of the true signal of one p.e. in a pixel (median over the gamma production)
TRUE_SIGNAL = "simulation/event/telescope/true_signal/tel_001"
IMAGES = "simulation/event/telescope/images/tel_001"
NPE_BINS = np.array([12, 16, 20, 30, 50, 100, 300, 1e9])
UV_BINS = np.linspace(-100, 100, 201)       # cm, light in the frame of the core / main island
DT_BINS = np.linspace(-20, 40, 241)         # samples
# gammas
CUT = 6.0                                   # Mahalanobis d^2 of the core region
IN_CUT = 1 - np.exp(-CUT / 2)               # fraction of a 2D Gaussian inside
VAR_IN_CUT = 1 - (CUT / 2) * np.exp(-CUT / 2) / IN_CUT   # variance of the truncated Gaussian / true variance
R_BINS_CM = np.linspace(0, 100, 201)        # cm
# protons
MAX_ISLANDS = 9
Z_BINS = np.linspace(-8, 8, 161)
R_BINS = np.array([0, 2, 4, 8, 16, 1e3])    # pixel pitches
RDT_BINS = np.linspace(-20, 20, 161)        # samples
TIME_CUT = 3.0
# muons
OFF_BINS = np.linspace(-60, 60, 241)        # cm, r - radius of the charge outside the ring
PHI0 = np.radians(np.arange(0, 360, 5))
RING_NAMES = ("cx", "cy", "radius", "width", "rho", "phi0", "phi_mean", "res", "ring_share", "t0", "sig_t", "f_t0", "n_ring_pixels")
GEO_NAMES = ("r_geo", "r_geo_rms", "rho_geo", "phi0_geo", "delta_geo", "f_vis")
_RING_AZ = np.linspace(-np.pi, np.pi, 361)[:-1]
_GRID = np.linspace(-np.pi, np.pi, 3601)[:-1]
_NORM = np.array([chord(_GRID, r).mean() * 2 * np.pi for r in RHO])


def _camera():
    pos = sst1m.pixel_positions()
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    pitch = float(np.sqrt(np.partition(d2, 1, axis=1)[:, 1].min()))
    return pos, d2, pitch, 5 * pitch ** 2 / 72                       # var_pix: variance of a uniform distribution over a hexagon of this pitch, per axis


def weighted_median(x, w):
    o = np.argsort(x)
    return float(x[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])


def moments(x, y, w, var_pix):
    """``(cx, cy, eigenvalues, eigenvectors)`` of the weighted second moments of the points (``var_pix`` unused: kept for the call sites)."""
    cx, cy = np.average(x, weights=w), np.average(y, weights=w)
    dx, dy = x - cx, y - cy
    cov = np.array([[np.average(dx * dx, weights=w), np.average(dx * dy, weights=w)], [0.0, np.average(dy * dy, weights=w)]])
    cov[1, 0] = cov[0, 1]
    lam, vec = np.linalg.eigh(cov)
    return cx, cy, lam, vec


def measure_gammas(files):
    """Core + halo description of the gammas of ``files``, the rows of a :class:`~triggerkit.synthetic.gammas.Library`.

    Per event: core = robust ellipse (seed at the pixel with the largest charge in its 7-pixel neighbourhood, then 4 iterations of the moments of the
    pixels within Mahalanobis d^2 < CUT of the current ellipse): n_core (charge inside / fraction of a Gaussian inside the cut, in p.e. of
    ``true_image``), cx, cy, length, width (corrected for the cut and the pixel size), psi, ``abs(skew)`` along the major axis; time from ``pe_count`` on the
    core patches: t = t0 + grad x u (u oriented towards the tail of the core), sig_t = rms of the residuals. Pooled per n_pe bin: the halo (charge
    outside the cut) distance to the core centre (halo_r), position in the frame of the core (halo_uv), start time - t0 (halo_dt). Also the mean
    response of a patch to one p.e. starting in sample s (``true_signal_r0_alpha`` at s - 2 .. s + 20, from patches with a single p.e.): ``kernel``."""
    pos, d2, pitch, var_pix = _camera()
    px, py = pos.T
    qx, qy = sst1m.patch_positions().T
    neigh = (d2 < (1.2 * pitch) ** 2).astype(np.float32)             # the pixel and its (up to) 6 neighbours
    rows = []
    halo_r = np.zeros((len(NPE_BINS) - 1, len(R_BINS_CM) - 1))
    halo_dt = np.zeros((len(NPE_BINS) - 1, len(DT_BINS) - 1))
    halo_uv = np.zeros((len(NPE_BINS) - 1, len(UV_BINS) - 1, len(UV_BINS) - 1))
    core_dt = np.zeros((len(NPE_BINS) - 1, len(DT_BINS) - 1))
    kernel, kernel_n = np.zeros(23), 0
    for path in files:
        with h5py.File(path, "r") as f:
            ts = f[TRUE_SIGNAL]
            timg = f[IMAGES]["true_image"][:]
            for i0 in range(0, len(timg), 400):
                charge = np.clip(ts["true_signal_r0"][i0:i0 + 400].astype(np.float32).sum(axis=2) / ADC_INTEGRAL_PER_PE, 0, None)   # (b, 1296)
                pc = ts["pe_count"][i0:i0 + 400].astype(np.float32)                                                                # (b, 432, T)
                alpha = ts["true_signal_r0_alpha"][i0:i0 + 400].astype(np.float32)
                n_samples = pc.shape[2]
                for k in range(len(charge)):
                    w, n = charge[k], float(timg[i0 + k].sum())
                    if w.sum() <= 0:
                        continue
                    b = np.searchsorted(NPE_BINS, n, side="right") - 1
                    seed = int(np.argmax(neigh @ w))
                    cx, cy = px[seed], py[seed]
                    cov = np.eye(2) * (1.2 * pitch) ** 2
                    for _ in range(4):
                        inv = np.linalg.inv(cov)
                        dx, dy = px - cx, py - cy
                        m2 = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
                        inside = m2 < CUT
                        ww = w * inside
                        s = ww.sum()
                        if s <= 0:
                            break
                        cx, cy = (ww * px).sum() / s, (ww * py).sum() / s
                        dx, dy = px - cx, py - cy
                        sxx, syy, sxy = (ww * dx * dx).sum() / s, (ww * dy * dy).sum() / s, (ww * dx * dy).sum() / s
                        cov = np.array([[sxx, sxy], [sxy, syy]]) / VAR_IN_CUT
                        cov += np.eye(2) * max(0.0, (0.45 * pitch) ** 2 - np.linalg.eigvalsh(cov)[0])        # never thinner than a pixel
                    ev, evec = np.linalg.eigh(cov)
                    psi = np.arctan2(evec[1, 1], evec[0, 1])
                    u = (px - cx) * np.cos(psi) + (py - cy) * np.sin(psi)
                    length = np.sqrt(max(ev[1] - var_pix, (0.15 * pitch) ** 2))
                    width = np.sqrt(max(ev[0] - var_pix, (0.15 * pitch) ** 2))
                    skew = (ww * u ** 3).sum() / max(s, 1e-9) / max(ev[1] * VAR_IN_CUT, 1e-9) ** 1.5
                    scale = n / max(w.sum(), 1e-9)                                                           # charge -> p.e. of true_image
                    n_core = min(s * scale / IN_CUT, n)
                    out = ~inside
                    halo_r[b] += np.histogram(np.hypot(px - cx, py - cy)[out], bins=R_BINS_CM, weights=w[out] * scale)[0]
                    flip = -1.0 if skew < 0 else 1.0                                                         # u grows towards the tail of the core
                    vv = -(px - cx) * np.sin(psi) + (py - cy) * np.cos(psi)
                    halo_uv[b] += np.histogram2d(flip * u[out], vv[out], bins=(UV_BINS, UV_BINS), weights=w[out] * scale)[0]
                    cnt = pc[k].sum(axis=1)
                    dxq, dyq = qx - cx, qy - cy
                    m2q = inv[0, 0] * dxq * dxq + 2 * inv[0, 1] * dxq * dyq + inv[1, 1] * dyq * dyq
                    core_p = (m2q < CUT) & (cnt > 0)
                    uq = dxq * np.cos(psi) + dyq * np.sin(psi)
                    start = np.arange(n_samples) + 0.5
                    if core_p.sum() >= 1:
                        tm = (pc[k][core_p] * start).sum(axis=1) / cnt[core_p]
                        W = cnt[core_p]
                        if core_p.sum() >= 3 and np.ptp(uq[core_p]) > pitch:
                            A = np.c_[np.ones(core_p.sum()), uq[core_p]] * np.sqrt(W)[:, None]
                            t0, grad = np.linalg.lstsq(A, tm * np.sqrt(W), rcond=None)[0]
                        else:
                            t0, grad = (tm * W).sum() / W.sum(), 0.0
                        res = start[None, :] - (t0 + grad * uq[core_p])[:, None]
                        sig_t = np.sqrt((pc[k][core_p] * res ** 2).sum() / pc[k][core_p].sum())
                        core_dt[b] += np.histogram(res.ravel(), bins=DT_BINS, weights=pc[k][core_p].ravel())[0]
                        halo_p = (m2q >= CUT) & (cnt > 0)
                        if halo_p.any():
                            halo_dt[b] += np.histogram(np.broadcast_to(start - t0, pc[k][halo_p].shape).ravel(), bins=DT_BINS, weights=pc[k][halo_p].ravel())[0]
                    else:
                        t0, grad, sig_t = np.nan, 0.0, np.nan
                    rows.append((n, n_core, cx, cy, length, width, psi, abs(skew), t0, flip * grad, sig_t))
                    single = np.argwhere(cnt == 1)[:, 0]                                                     # one-p.e. response on the sample grid
                    for p in single[:20]:
                        s0 = int(np.argmax(pc[k][p]))
                        if 2 <= s0 < n_samples - 21:
                            kernel += alpha[k, p, s0 - 2:s0 + 21]
                            kernel_n += 1
    names = "npe n_core cx cy length width psi skew t0 grad sig_t".split()
    a = np.array(rows, float).reshape(-1, len(names))
    return dict(**{k: a[:, i] for i, k in enumerate(names)}, halo_r=halo_r, halo_dt=halo_dt, halo_uv=halo_uv, uv_bins=UV_BINS, core_dt=core_dt,
                npe_bins=NPE_BINS, r_bins=R_BINS_CM, dt_bins=DT_BINS, kernel=kernel / max(kernel_n, 1), kernel_n=kernel_n, pitch=pitch)


def measure_protons(files):
    """Island description of the protons of ``files`` (events with >= 12 p.e.), the input of :meth:`~triggerkit.synthetic.protons.ProtonLaw.fit`.

    Islands = connected groups of neighbouring pixels with >= PIXEL_MIN p.e. holding >= ISLAND_MIN p.e., sorted by charge, at most MAX_ISLANDS.
    Main island: charge share, ellipse from the charge moments (pixel size removed): length, width, skewness (the axis oriented so that it is >= 0:
    the frame u, v); time from ``pe_count`` on its patches, t = t0 + grad x u refitted without the p.e. more than TIME_CUT samples from the first fit,
    sig_t = rms of the kept residuals (whole-sample rounding removed). Each satellite (``sat_*``): charge / main charge, centroid (u, v), size (rms
    radius, pixel size removed), time offset. Diffuse light (every p.e. outside the islands): its share, pooled histograms per n_pe bin of its position
    (diffuse_uv) and start time - t0 (diffuse_dt), per event the weighted median (diff_dt) and rms (diff_rms) of its start times on the patches
    without island pixels, pooled standardised times (diffuse_z) and t - t0 - diff_dt per distance to the main island (diffuse_r_dt). An event
    without any island has n_islands = 0 and NaN island numbers; its light goes to diffuse0_uv / diffuse0_dt (frame of the whole image, times -
    the weighted median start time)."""
    pos, d2, pitch, var_pix = _camera()
    px, py = pos.T
    qx, qy = sst1m.patch_positions().T
    patch_of_pixel = np.asarray(sst1m.patch_of_pixel())
    adjacency = d2 < (1.2 * pitch) ** 2
    floor = 0.1 * var_pix
    ev, sat = [], []
    diffuse_uv = np.zeros((len(NPE_BINS) - 1, len(UV_BINS) - 1, len(UV_BINS) - 1))
    diffuse_dt = np.zeros((len(NPE_BINS) - 1, len(DT_BINS) - 1))
    diffuse0_uv, diffuse0_dt = np.zeros_like(diffuse_uv), np.zeros_like(diffuse_dt)
    diffuse_z = np.zeros((len(NPE_BINS) - 1, len(Z_BINS) - 1))
    diffuse_r_dt = np.zeros((len(NPE_BINS) - 1, len(R_BINS) - 1, len(RDT_BINS) - 1))
    for path in files:
        with h5py.File(path, "r") as f:
            ts = f[TRUE_SIGNAL]
            npe_all = f[IMAGES]["true_image_sum"][:]
            for i0 in range(0, len(npe_all), 500):
                sig, pcs = ts["true_signal_r0"][i0:i0 + 500], ts["pe_count"][i0:i0 + 500]
                for s, pc, npe in zip(sig, pcs, npe_all[i0:i0 + 500]):
                    if npe < 12:
                        continue
                    q = np.clip(s.astype(np.float32).sum(axis=1) / ADC_INTEGRAL_PER_PE, 0, None)
                    total = q.sum()
                    lit = np.flatnonzero(q >= PIXEL_MIN)
                    if len(lit) == 0 or total <= 0:
                        continue
                    _, lab = connected_components(csr_matrix(adjacency[np.ix_(lit, lit)]), directed=False)
                    charge = np.bincount(lab, q[lit])
                    order = [c for c in np.argsort(charge)[::-1] if charge[c] >= ISLAND_MIN][:MAX_ISLANDS]
                    if not order:                                                  # no island: all the light is diffuse
                        b = int(np.searchsorted(NPE_BINS, npe, side="right") - 1)
                        on = np.flatnonzero(q > 0)
                        cx, cy, lam, vec = moments(px[on], py[on], q[on], var_pix)
                        major = vec[:, 1]
                        u0 = (px[on] - cx) * major[0] + (py[on] - cy) * major[1]
                        v0 = -(px[on] - cx) * major[1] + (py[on] - cy) * major[0]
                        diffuse0_uv[b] += np.histogram2d(u0, v0, [UV_BINS, UV_BINS], weights=q[on])[0]
                        pp, tt = np.nonzero(pc)
                        if len(pp):
                            wt = pc[pp, tt].astype(float)
                            o = np.argsort(tt)
                            tmed = tt[o][np.searchsorted(np.cumsum(wt[o]), wt.sum() / 2)]
                            diffuse0_dt[b] += np.histogram(tt - tmed, DT_BINS, weights=wt)[0]
                        ev.append((npe, 0, 1.0, 0.0) + (np.nan,) * 8)
                        continue
                    members = [lit[lab == c] for c in order]
                    m = members[0]
                    cx, cy, lam, vec = moments(px[m], py[m], q[m], var_pix)
                    major = vec[:, 1]
                    u = (px - cx) * major[0] + (py - cy) * major[1]
                    skew = np.average(u[m] ** 3, weights=q[m]) / max(np.average(u[m] ** 2, weights=q[m]), 1e-9) ** 1.5
                    if skew < 0:                                                  # orient the major axis by the skewness
                        major, skew = -major, -skew
                    to_u = lambda x, y: (x - cx) * major[0] + (y - cy) * major[1]  # noqa: E731
                    to_v = lambda x, y: -(x - cx) * major[1] + (y - cy) * major[0]  # noqa: E731
                    u, v, pu = to_u(px, py), to_v(px, py), to_u(qx, qy)
                    length = np.sqrt(max(lam[1] - var_pix, floor))
                    width = np.sqrt(max(lam[0] - var_pix, floor))
                    patches = np.unique(patch_of_pixel[m])
                    pp, tt = np.nonzero(pc[patches])
                    wt = pc[patches][pp, tt].astype(float)
                    keep = np.ones(len(wt), bool)
                    t0, grad, sig_t = np.nan, 0.0, np.nan
                    for _ in range(2):                                    # fit, then refit without the p.e. far from the first fit
                        if not keep.any():
                            break
                        uu, ttk, wk = pu[patches][pp][keep], tt[keep], wt[keep]
                        if len(np.unique(uu)) >= 2:
                            a = np.c_[np.ones(len(wk)), uu] * np.sqrt(wk)[:, None]
                            (t0, grad), *_ = np.linalg.lstsq(a, ttk * np.sqrt(wk), rcond=None)
                        else:
                            t0, grad = np.average(ttk, weights=wk), 0.0
                        res_all = tt - (t0 + grad * pu[patches][pp])
                        keep = np.abs(res_all) <= TIME_CUT
                    if keep.any() and np.isfinite(t0):
                        sig_t = np.sqrt(max(np.average(res_all[keep] ** 2, weights=wt[keep]) - 1 / 12, 0.0))
                    in_island = np.zeros(len(q), bool)
                    for i, mm in enumerate(members):
                        in_island[mm] = True
                        if i == 0:
                            continue
                        scx, scy, slam, _ = moments(px[mm], py[mm], q[mm], var_pix)
                        su, sv = to_u(scx, scy), to_v(scx, scy)
                        sp = np.unique(patch_of_pixel[mm])
                        spp, stt = np.nonzero(pc[sp])
                        sdt = np.average(stt, weights=pc[sp][spp, stt]) - t0 if len(spp) and np.isfinite(t0) else np.nan
                        sat.append((len(ev), i, q[mm].sum() / q[m].sum(), su, sv, np.sqrt(max(slam.sum() / 2 - var_pix, floor)), sdt))
                    b = int(np.searchsorted(NPE_BINS, npe, side="right") - 1)
                    diff = (~in_island) & (q > 0)
                    diffuse_uv[b] += np.histogram2d(u[diff], v[diff], [UV_BINS, UV_BINS], weights=q[diff])[0]
                    dpatch = np.setdiff1d(np.arange(len(qx)), patch_of_pixel[in_island])
                    dp, dtt = np.nonzero(pc[dpatch])
                    diff_dt = diff_rms = np.nan
                    if len(dp) and np.isfinite(t0):
                        dw = pc[dpatch][dp, dtt].astype(float)
                        diffuse_dt[b] += np.histogram(dtt - t0, DT_BINS, weights=dw)[0]
                        diff_dt = weighted_median(dtt - t0, dw)
                        diff_rms = float(np.sqrt(np.average((dtt - t0 - np.average(dtt - t0, weights=dw)) ** 2, weights=dw)))
                        diffuse_z[b] += np.histogram((dtt - t0 - diff_dt) / max(diff_rms, 0.29), Z_BINS, weights=dw)[0]
                        mcx, mcy = np.average(px[m], weights=q[m]), np.average(py[m], weights=q[m])
                        dist = np.hypot(qx[dpatch][dp] - mcx, qy[dpatch][dp] - mcy) / pitch
                        diffuse_r_dt[b] += np.histogram2d(dist, dtt - t0 - diff_dt, [R_BINS, RDT_BINS], weights=dw)[0]
                    ev.append((npe, len(members), q[~in_island].sum() / total, q[m].sum() / total, length, width, skew, t0, grad, sig_t, diff_dt, diff_rms))
    names = ["npe", "n_islands", "diffuse_share", "main_share", "length", "width", "skew", "t0", "grad", "sig_t", "diff_dt", "diff_rms"]
    snames = ["event", "rank", "ratio", "u", "v", "size", "dt"]
    ev, sat = np.array(ev, float).reshape(-1, len(names)), np.array(sat, float).reshape(-1, len(snames))
    return dict(**{n: ev[:, i] for i, n in enumerate(names)}, **{f"sat_{n}": sat[:, i] for i, n in enumerate(snames)}, diffuse_uv=diffuse_uv,
                diffuse_dt=diffuse_dt, diffuse0_uv=diffuse0_uv, diffuse0_dt=diffuse0_dt, diffuse_z=diffuse_z, z_bins=Z_BINS, diffuse_r_dt=diffuse_r_dt,
                r_bins=R_BINS, rdt_bins=RDT_BINS, uv_bins=UV_BINS, dt_bins=DT_BINS, npe_bins=NPE_BINS, pitch=pitch)


def _basis(alt, az):
    """Unit vectors (pointing, e_az, e_alt) of directions (alt, az) in the ctapipe ground frame (x north, y west, z up)."""
    ca, sa, cz, sz = np.cos(alt), np.sin(alt), np.cos(az), np.sin(az)
    p = np.stack([ca * cz, -ca * sz, sa], -1)
    e_az = np.stack([-sz, -cz, np.zeros_like(sz)], -1)
    e_alt = np.stack([-sa * cz, sa * sz, ca], -1)
    return p, e_az, e_alt


def _kasa(x, y, w):
    a = np.c_[x, y, np.ones_like(x)] * np.sqrt(w)[:, None]
    b = -(x ** 2 + y ** 2) * np.sqrt(w)
    (p, q, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -p / 2, -q / 2
    return cx, cy, np.sqrt(max(cx ** 2 + cy ** 2 - c, 1e-6))


def _timing(pc):
    starts = np.nonzero(pc)                                               # (patch, sample) where p.e. pulses start
    if not len(starts[0]):
        return np.nan, np.nan, np.nan
    weights = pc[starts].astype(float)
    t = starts[1].astype(float)
    order = np.argsort(t)
    cum = np.cumsum(weights[order])
    t0 = float(t[order][np.searchsorted(cum, cum[-1] / 2)])
    sig_t = float(np.sqrt(max(np.average((t - np.average(t, weights=weights)) ** 2, weights=weights) - 1 / 12, 0.0)))
    return t0, sig_t, float(weights[t == t0].sum() / weights.sum())


def azimuth_fit(phi, w):
    """(rho, phi0) of the RingGaussian azimuth model (density of phi ~ chord(phi - phi0, rho)), maximum likelihood on the grid RHO x PHI0."""
    a = phi[None, :] - PHI0[:, None]
    like = np.array([np.log(chord(a, rho) / norm + 1e-3) @ w for rho, norm in zip(RHO, _NORM)])
    i, j = np.unravel_index(like.argmax(), like.shape)
    return RHO[i], PHI0[j]


def _ring(q, pc, px, py, pitch, var_pix):
    """The ring numbers of one event (dict of RING_NAMES, NaN when there is too little light to fit), radial offsets and charges outside the ring."""
    out = dict.fromkeys(RING_NAMES, np.nan)
    out["t0"], out["sig_t"], out["f_t0"] = _timing(pc)
    lit = q > 0.05
    if lit.sum() < 4:
        return out, np.zeros(0), np.zeros(0)
    x, y, w = px[lit], py[lit], q[lit]
    cx, cy, radius = _kasa(x, y, w)
    cut = 2.0 * pitch
    for _ in range(4):
        r = np.hypot(x - cx, y - cy)
        ring = np.abs(r - radius) < cut
        if ring.sum() < 4:
            return out, np.zeros(0), np.zeros(0)
        cx, cy, radius = _kasa(x[ring], y[ring], w[ring])
        width = np.sqrt(max(np.average((r[ring] - radius) ** 2, weights=w[ring]), 1e-6))
        cut = max(2.0 * pitch, 3 * width)
    fit = least_squares(lambda p: np.sqrt(w[ring]) * (np.hypot(x[ring] - p[0], y[ring] - p[1]) - p[2]), [cx, cy, radius])
    cx, cy, radius = fit.x
    r = np.hypot(x - cx, y - cy)
    ring = np.abs(r - radius) < cut
    off = r - radius
    width = np.sqrt(max(np.average(off[ring] ** 2, weights=w[ring]) - var_pix, 0.0))
    phi = np.arctan2(y[ring] - cy, x[ring] - cx)
    z = np.average(np.exp(1j * phi), weights=w[ring])
    rho, phi0 = azimuth_fit(phi, w[ring])
    out.update(cx=cx, cy=cy, radius=radius, width=width, rho=rho, phi0=phi0, phi_mean=float(np.angle(z)), res=float(np.abs(z)),
               ring_share=w[ring].sum() / w.sum(), n_ring_pixels=int(ring.sum()))
    return out, off[~ring], w[~ring]


def _geo(q, px, py, centre, radius, tree, pitch):
    """The numbers of GEO_NAMES around the known circle (centre, radius)."""
    out = dict.fromkeys(GEO_NAMES, np.nan)
    lit = q > 0.05
    if radius <= 0 or lit.sum() == 0:
        return out
    dx, dy, w = px[lit] - centre[0], py[lit] - centre[1], q[lit]
    r = np.hypot(dx, dy)
    out["r_geo"] = float(np.average(r, weights=w))
    out["r_geo_rms"] = float(np.sqrt(np.average((r - out["r_geo"]) ** 2, weights=w)))
    rho, phi0 = azimuth_fit(np.arctan2(dy, dx), w)
    dens = chord(_RING_AZ - phi0, rho)
    dist, _ = tree.query(np.c_[centre[0] + radius * np.cos(_RING_AZ), centre[1] + radius * np.sin(_RING_AZ)])
    out.update(rho_geo=rho, phi0_geo=phi0, delta_geo=float(np.angle(np.exp(1j * (phi0 - np.arctan2(centre[1], centre[0]))))),
               f_vis=float(dens[dist < 0.6 * pitch].sum() / max(dens.sum(), 1e-12)))
    return out


def measure_muons(files, law=None):
    """Ring description of the muons of ``files`` (one row per event), the input of :meth:`~triggerkit.synthetic.muons.MuonLaw.fit`.

    Truth: file_index (position in ``files``), event_id, energy (TeV), impact, n_pe; the muon direction as offsets (lon, lat, rad, gnomonic) from the
    pointing in the basis (e_az, e_alt) of the pointing; the impact vector perpendicular to the muon in the basis of the muon direction (imp_a, imp_b,
    m). Ring (RING_NAMES): weighted algebraic circle fit (Kasa), 4 iterations on the pixels within the ring cut, a weighted geometric fit; width =
    rms of r - radius on the ring pixels (pixel size removed); phi_mean, res = angle and length of the weighted mean of exp(i phi); rho, phi0 = the
    azimuth fit (:func:`azimuth_fit`); time from ``pe_count``: t0 = weighted median start sample, sig_t, f_t0 = share of the p.e. starting in t0.
    With ``law`` (a :class:`~triggerkit.synthetic.muons.MuonLaw`: its camera map and Cherenkov angle), around the KNOWN circle (centre = camera map of
    the true direction, radius = Cherenkov radius of the true energy): GEO_NAMES = mean and rms distance of the light from the centre, the azimuth
    fit around it, delta_geo = phi0_geo - azimuth of the ring centre, f_vis = the share of the ring light (chord density of rho_geo) inside the camera.
    Also: the pooled histogram of the offsets of the light outside the ring (off_hist, off_bins) and the pixel pitch."""
    pos, d2, pitch, var_pix = _camera()
    px, py = pos.T
    tree = cKDTree(pos)
    rows, off_hist = [], np.zeros(len(OFF_BINS) - 1)
    for k, path in enumerate(files):
        with h5py.File(path, "r") as f:
            ts = f[TRUE_SIGNAL]
            npe = {int(e["event_id"]): int(e["true_image_sum"]) for e in f[IMAGES][:]}
            shower = {int(e["event_id"]): e for e in f["simulation/event/subarray/shower"][:]}
            impact = {int(e["event_id"]): e["true_impact_distance"] for e in f["simulation/event/telescope/impact/tel_001"][:]}
            point = f["configuration/telescope/pointing/tel_001"][0]
            tel = f["configuration/instrument/subarray/layout"][0]
            sig, pcs, ids = ts["true_signal_r0"][:], ts["pe_count"][:], ts["event_id"][:]
        p0, ea0, el0 = _basis(point["telescope_pointing_altitude"], point["telescope_pointing_azimuth"])
        tel_pos = np.array([tel["pos_x"], tel["pos_y"], tel["pos_z"]], float)
        for s, pc, eid in zip(sig, pcs, ids):
            e = shower[int(eid)]
            d, ea, el = _basis(np.radians(e["true_alt"]), np.radians(e["true_az"]))          # the shower table is in deg, the pointing in rad
            wv = np.array([e["true_core_x"], e["true_core_y"], 0.0]) - tel_pos
            wp = wv - (wv @ d) * d
            q = np.clip(s.astype(np.float32).sum(axis=1) / ADC_INTEGRAL_PER_PE, 0, None)
            m, off, w = _ring(q, pc, px, py, pitch, var_pix)
            m.update(file_index=k, event_id=int(eid), npe=npe[int(eid)], energy=float(e["true_energy"]), impact=float(impact.get(int(eid), np.nan)),
                     lon=float(d @ ea0 / (d @ p0)), lat=float(d @ el0 / (d @ p0)), imp_a=float(wp @ ea), imp_b=float(wp @ el))
            if law is not None:
                centre = np.array([m["lon"], m["lat"], 1.0]) @ law.camera_map
                radius = law.scale * float(theta_c(m["energy"] * 1000, law.eta, law.de))
                m.update(_geo(q, px, py, centre, radius, tree, pitch))
            rows.append(m)
            off_hist += np.histogram(off, OFF_BINS, weights=w)[0]
    names = list(rows[0]) if rows else []
    return dict(**{n: np.array([r[n] for r in rows], float) for n in names}, off_hist=off_hist, off_bins=OFF_BINS, pitch=pitch)
