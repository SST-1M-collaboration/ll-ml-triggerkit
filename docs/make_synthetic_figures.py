"""The images of docs/synthetic.rst: showers of sim_telarray next to synthetic ones, without noise (img/synthetic_{gammas,protons,muons}.png).

    python docs/make_synthetic_figures.py DATASET_HDF5_V1 GAMMA_TEST_LIST

``DATASET_HDF5_V1``: the folder with ``gammas/``, ``protons/`` and ``muons/`` (converted with ``--true-signal``). ``GAMMA_TEST_LIST``: the text file of
the gamma files of the statistics. The simulated events come from files the laws were NOT fitted on: the gammas of that list, the protons from
file 100 and the muons from file 70. In each range of n_pe the events are the first ones met in a random order (fixed seed), not chosen by eye.

A hexagon is one pixel, its colour the charge in p.e.: simulated = time integral of ``true_signal_r0`` / ADC_INTEGRAL_PER_PE (clipped at 0),
synthetic = sum of the amplitudes of the p.e. of the pixel. No noise, no interpolation; pixels below 0.5 p.e. are left in grey.
"""
import glob
import os
import sys
import warnings

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

from triggerkit.camera import sst1m
from triggerkit.synthetic import GammaGenerator, KnownGapsWarning, MuonGenerator, ProtonGenerator
from triggerkit.synthetic.measure import ADC_INTEGRAL_PER_PE, IMAGES, TRUE_SIGNAL

SEED, PER_BIN, FLOOR = 2026, 2, 0.5
BINS = {"gammas": ((20, 30), (50, 70), (100, 150), (300, 500)), "protons": ((20, 30), (50, 70), (100, 150), (300, 500)),
        "muons": ((20, 30), (50, 70), (100, 150), (200, 300))}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")


def simulated(files, bins, rng):
    """``PER_BIN`` images (charge per pixel, n_pe) per range of n_pe, one event at most per range and per file."""
    found = {b: [] for b in bins}
    for path in rng.permutation(files):
        with h5py.File(path, "r") as f:
            npe = {int(e): int(n) for e, n in zip(f[IMAGES]["event_id"], f[IMAGES]["true_image_sum"])}
            table = f[TRUE_SIGNAL]
            n = np.array([npe[int(e)] for e in table["event_id"]])
            for (lo, hi), kept in found.items():
                rows = np.flatnonzero((n >= lo) & (n < hi))
                if len(kept) < PER_BIN and len(rows):
                    row = int(rng.choice(rows))
                    charge = table[row]["true_signal_r0"].astype(float).sum(axis=1) / ADC_INTEGRAL_PER_PE
                    kept.append((np.clip(charge, 0, None), int(n[row])))
        if all(len(k) == PER_BIN for k in found.values()):
            return found
    raise RuntimeError("not enough simulated events in these files")


def synthetic(generator, bins):
    found = {b: [] for b in bins}
    while not all(len(k) == PER_BIN for k in found.values()):
        info = generator.event()[2]
        for (lo, hi), kept in found.items():
            if lo <= info["npe"] < hi and len(kept) < PER_BIN:
                kept.append((np.bincount(info["pixel"], info["amplitude"], minlength=1296), info["npe"]))
    return found


def figure(kind, sim, syn, path):
    pos = np.asarray(sst1m.pixel_positions(), float)
    d = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1))
    near = np.where(d > 0, d, np.inf)
    pitch = near.min()
    j = int(np.argmin(np.abs(near[0] - pitch)))
    angle = np.arctan2(*(pos[j] - pos[0])[::-1]) + np.pi / 6                     # corners are half way between the directions of the neighbours
    corner = angle + np.arange(6) * np.pi / 3
    hexagons = pos[:, None, :] + pitch / np.sqrt(3) * np.c_[np.cos(corner), np.sin(corner)][None]
    bins = list(sim)
    fig, axes = plt.subplots(2 * PER_BIN, len(bins), figsize=(10.4, 11.0), facecolor="white",
                             gridspec_kw=dict(left=0.075, right=0.99, top=0.925, bottom=0.085, wspace=0.02, hspace=0.12))
    for c, b in enumerate(bins):
        vmax = max(q.max() for q, _ in sim[b] + syn[b])
        norm = LogNorm(FLOOR, vmax)
        for r, (q, n) in enumerate(sim[b] + syn[b]):
            ax = axes[r, c]
            lit = q >= FLOOR
            ax.add_collection(PolyCollection(hexagons[~lit], facecolors="#eeeeec", edgecolors="white", linewidths=0.15))
            drawn = PolyCollection(hexagons[lit], array=q[lit], cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#b7d3f6", "#2a78d6", "#0d366b"]),
                                   norm=norm, edgecolors="none")
            ax.add_collection(drawn)
            lim = np.abs(pos).max() + pitch
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
            ax.axis("off")
            ax.text(0.98, 0.0, f"{n} p.e.", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#52514e")
        axes[0, c].set_title(f"{b[0]} to {b[1]} p.e.", fontsize=11, color="#0b0b0b", pad=6)
        box = axes[-1, c].get_position()
        bar = fig.colorbar(drawn, cax=fig.add_axes([box.x0 + 0.15 * box.width, 0.05, 0.7 * box.width, 0.010]), orientation="horizontal")
        ticks = [t for t in ((0.5, 1, 2, 5, 10, 20) if vmax < 50 else (0.5, 2, 10, 50, 200)) if t <= vmax]
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        bar.ax.minorticks_off()
        bar.ax.tick_params(labelsize=8, length=2, colors="#52514e")
        bar.outline.set_visible(False)
    for first, text in ((0, "Simulated (sim_telarray)"), (PER_BIN, "Synthetic (triggerkit)")):
        top, bottom = axes[first, 0].get_position().y1, axes[first + PER_BIN - 1, 0].get_position().y0
        fig.text(0.035, (top + bottom) / 2, text, rotation=90, ha="center", va="center", fontsize=12, color="#0b0b0b")
    y = (axes[PER_BIN - 1, 0].get_position().y0 + axes[PER_BIN, 0].get_position().y1) / 2
    fig.add_artist(plt.Line2D([0.02, 0.99], [y, y], color="#c3c2b7", linewidth=0.8))
    fig.text(0.53, 0.012, "charge per pixel (p.e.), no noise; grey: below 0.5 p.e.", ha="center", fontsize=9, color="#52514e")
    fig.text(0.075, 0.972, f"{kind.capitalize()}: events drawn at random in each range of n_pe", fontsize=13, color="#0b0b0b")
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    root, gamma_list = sys.argv[1:3]
    warnings.simplefilter("ignore", KnownGapsWarning)
    names = [os.path.basename(line.strip()) for line in open(gamma_list) if line.strip() and not line.startswith("#")]
    files = {"gammas": [os.path.join(root, "gammas", n) for n in names], "protons": sorted(glob.glob(f"{root}/protons/*.hdf5"))[100:],
             "muons": sorted(glob.glob(f"{root}/muons/*.hdf5"))[70:]}
    for kind, generator in (("gammas", GammaGenerator), ("protons", ProtonGenerator), ("muons", MuonGenerator)):
        sim = simulated(files[kind], BINS[kind], np.random.default_rng(SEED))
        syn = synthetic(generator(seed=SEED), BINS[kind])
        figure(kind, sim, syn, os.path.join(OUT, f"synthetic_{kind}.png"))
        print(kind, "simulated", {b: [n for _, n in v] for b, v in sim.items()}, "synthetic", {b: [n for _, n in v] for b, v in syn.items()})
