"""Make the figures of ``docs/boards.rst``: how the camera is split between the 3 FPGA boards, the network that reads them, and how a shower is counted on each board.

    python docs/make_board_figures.py GAMMA_FILE.hdf5

The images are written to ``docs/img/``. ``GAMMA_FILE.hdf5`` is a simulation converted with ``triggerkit-convert`` (the third figure reads the true image of its events:
the photoelectrons of every patch). The first two figures use the camera tables only. Needs matplotlib, h5py, ctapipe and the package.

Nothing is interpolated: every hexagon is one patch (or one cell of a board grid), filled with its own value.
"""
import os
import sys

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filters of the converted files)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, RegularPolygon
from scipy.spatial import cKDTree

from triggerkit.camera import sst1m
from triggerkit.models.boards import CameraBoardSplitter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
N_LOW, N_HIGH = 50.0, 200.0                                   # the n_pe window of examples/train_hexcnn_boards_npe.py
COLOUR = {"B1X": "#257de0", "B2X": "#f47230", "B3X": "#00b894"}       # categorical slots 1-3 of the reference palette (they pass the colour-blind check for all pairs)
INK, GREY, LIGHT = "#191919", "#666666", "#ececec"
GAP = 0.94                                                    # a hexagon fills 94 % of its cell: a thin gap between neighbours
DPI = 130


def camera_hexagons():
    """``(centres, radius, orientation)``: the patches of the camera as hexagons that touch their neighbours (the spacing is the nearest-neighbour distance)."""
    centres = sst1m.patch_positions()
    distance, index = cKDTree(centres).query(centres, k=2)
    pitch = float(np.median(distance[:, 1]))
    vector = centres[index[:, 1]] - centres
    angle = float(np.median(np.mod(np.arctan2(vector[:, 1], vector[:, 0]), np.pi / 3)))     # a pointy-top hexagon has its neighbours at 0 mod 60 degrees
    return centres, GAP * pitch / np.sqrt(3), angle


def draw(ax, centres, radius, orientation, face, edge="white", hatch=None, alpha=1.0, lw=0.4):
    shapes = [RegularPolygon(c, 6, radius=radius, orientation=orientation) for c in centres]
    collection = PatchCollection(shapes, facecolors=face, edgecolors=edge, linewidths=lw, alpha=alpha)
    if hatch:
        collection.set_hatch(hatch)
    ax.add_collection(collection)
    return collection


def tint(colour, amount):
    """``colour`` mixed with white (``amount`` of white)."""
    rgb = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(rgb + (1 - rgb) * amount)


def frame(ax, centres, margin):
    ax.set_xlim(centres[:, 0].min() - margin, centres[:, 0].max() + margin)
    ax.set_ylim(centres[:, 1].min() - margin, centres[:, 1].max() + margin)
    ax.set_aspect("equal")
    ax.axis("off")


def camera_figure():
    centres, radius, orientation = camera_hexagons()
    own = sst1m.board_own_mask()                                                # (3, 432)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.1))
    margin = 3 * radius

    ax = axes[0]
    owner = own.argmax(axis=0)
    draw(ax, centres, radius, orientation, [COLOUR[sst1m.BOARDS[k]] for k in owner])
    for k, board in enumerate(sst1m.BOARDS):
        x, y = centres[own[k]].mean(axis=0)
        ax.text(x, y, board, ha="center", va="center", fontsize=13, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9))
    frame(ax, centres, margin)
    ax.set_title("The camera: each patch belongs to one board\n(432 patches = 3 x 144)", fontsize=11, color=INK)

    for k, board in enumerate(sst1m.BOARDS):
        ax = axes[k + 1]
        ids, is_overlap = sst1m.board_patches(board)
        seen = np.zeros(len(centres), dtype=bool)
        seen[ids] = True
        draw(ax, centres[~seen], radius, orientation, LIGHT)
        draw(ax, centres[ids[~is_overlap]], radius, orientation, COLOUR[board])
        draw(ax, centres[ids[is_overlap]], radius, orientation, tint(COLOUR[board], 0.7), edge=COLOUR[board], hatch="////", lw=0.3)
        frame(ax, centres, margin)
        ax.set_title(f"{board} receives {len(ids)} patches:\n{int((~is_overlap).sum())} of its own + {int(is_overlap.sum())} overlap", fontsize=11, color=INK)
        assert own[k][ids[~is_overlap]].all() and int(own[k].sum()) == int((~is_overlap).sum())

    handles = [Patch(facecolor=GREY, label="own patch: the board decides on it"),
               Patch(facecolor="white", edgecolor=GREY, hatch="////", label="overlap patch: only received from the neighbouring board"),
               Patch(facecolor=LIGHT, label="not seen by this board")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.03)
    path = os.path.join(OUT, "boards_camera.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def grid_xy(row, col):
    """Centre of a cell of a board grid, in units of the vertical cell spacing. The odd columns sit half a cell lower (the rule of the hexagonal convolutions: ``col % 2``)."""
    return np.stack([col * np.sqrt(3) / 2, row + 0.5 * (col % 2)], axis=-1)


def grid_figure():
    splitter = CameraBoardSplitter()
    H, W = splitter.H, splitter.W
    cells = {tuple(sorted(zip(f.local_row.tolist(), f.local_col.tolist()))) for f in splitter.boards.values()}
    assert len(cells) == 1, "the three boards must occupy the same cells"
    rows, cols = np.mgrid[0:H, 0:W]
    every = grid_xy(rows.ravel(), cols.ravel())
    radius, orientation = GAP / np.sqrt(3), np.pi / 6                           # flat-top hexagons, one unit between the centres of two cells of a column

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.2))
    for ax, board in zip(axes, sst1m.BOARDS):
        f = splitter.boards[board]
        occupied = np.zeros((H, W), dtype=bool)
        occupied[f.local_row, f.local_col] = True
        draw(ax, every[~occupied.ravel()], radius, orientation, "none", edge="#cccccc", lw=0.5)
        xy = grid_xy(f.local_row, f.local_col)
        draw(ax, xy[~f.is_overlap], radius, orientation, COLOUR[board])
        draw(ax, xy[f.is_overlap], radius, orientation, tint(COLOUR[board], 0.7), edge=COLOUR[board], hatch="////", lw=0.3)
        ax.set_xlim(-1, (W - 1) * np.sqrt(3) / 2 + 1)
        ax.set_ylim(H + 0.5, -1)                                                 # row 0 at the top, as in an image
        ax.set_aspect("equal")
        ax.set_xticks([c * np.sqrt(3) / 2 for c in range(0, W, 2)], [str(c) for c in range(0, W, 2)], fontsize=8, color=GREY)
        ax.set_yticks(range(0, H, 3), [str(r) for r in range(0, H, 3)], fontsize=8, color=GREY)
        ax.tick_params(length=2, color=GREY)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("column", fontsize=9, color=GREY)
        ax.set_title(f"{board}", fontsize=13, fontweight="bold", color=INK)
    axes[0].set_ylabel("row", fontsize=9, color=GREY)
    handles = [Patch(facecolor=GREY, label="own patch"), Patch(facecolor="white", edgecolor=GREY, hatch="////", label="overlap patch"),
               Patch(facecolor="white", edgecolor="#cccccc", label="cell with no patch")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"The three boards on one {H} x {W} grid: the same cells, so one CNN with shared weights reads them all", fontsize=11, color=INK, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.12, wspace=0.12)
    path = os.path.join(OUT, "boards_grid.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def read_true_images(gamma_file):
    with h5py.File(gamma_file, "r") as f:
        table = f["simulation/event/telescope/images/tel_001"]
        return table["event_id"][()], table["true_image"][()].astype(np.float64)


def pick_events(event_ids, true_image):
    """Three events of the file, in file order, that show the three cases of the weighting. Returns ``[(title, row)]``."""
    per_board = true_image @ sst1m.board_own_mask().T.astype(np.float64)       # (N, 3): what ``TriggerDataset.board_n_pe`` computes
    inside = (per_board >= N_LOW) & (per_board <= N_HIGH)
    wanted = [
        ("One board in the window", inside.sum(axis=1) == 1, lambda s: (s.max() < 400) and (np.sort(s)[1] >= 15)),
        ("Two boards in the window", inside.sum(axis=1) == 2, lambda s: s.max() < 400),
        ("No board in the window", inside.sum(axis=1) == 0, lambda s: (s.sum() >= 40) and (s.max() < 400)),
    ]
    chosen = []
    for title, rule, extra in wanted:
        rows = [i for i in np.flatnonzero(rule) if extra(per_board[i])]
        if not rows:
            sys.exit(f"no event of the file matches '{title}': give a larger file")
        chosen.append((title, int(rows[0])))
        print(f"{title}: event {int(event_ids[rows[0]])}, p.e. per board {np.round(per_board[rows[0]], 1).tolist()}")
    return chosen, per_board


def npe_figure(gamma_file):
    event_ids, true_image = read_true_images(gamma_file)
    chosen, per_board = pick_events(event_ids, true_image)
    centres, radius, orientation = camera_hexagons()
    own = sst1m.board_own_mask()
    owner = own.argmax(axis=0)
    cmap = plt.get_cmap("Blues")

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4), gridspec_kw=dict(height_ratios=[1.25, 1]))
    for column, (title, row) in enumerate(chosen):
        image = true_image[row]
        ax = axes[0, column]
        norm = matplotlib.colors.Normalize(0, max(image.max(), 1))
        draw(ax, centres, radius, orientation, [cmap(norm(v)) for v in image], edge=[COLOUR[sst1m.BOARDS[k]] for k in owner], lw=0.7)
        frame(ax, centres, 3 * radius)
        ax.set_title(f"{title}\n(event {int(event_ids[row])}, {image.sum():.0f} p.e. in all)", fontsize=11, color=INK)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, label="p.e. in the patch")

        ax = axes[1, column]
        n_pe = per_board[row]
        ax.axhspan(N_LOW, N_HIGH, color=LIGHT, zorder=0)
        ax.legend(handles=[Patch(facecolor=LIGHT, label=f"window {N_LOW:g}-{N_HIGH:g} p.e.")], loc="upper left", frameon=False, fontsize=9)
        bars = ax.bar(range(3), np.maximum(n_pe, 0.5), color=[COLOUR[b] for b in sst1m.BOARDS], width=0.62, zorder=2)
        for k, bar in enumerate(bars):
            target = N_LOW <= n_pe[k] <= N_HIGH
            ax.text(k, max(n_pe[k], 0.5) * 1.12, f"{n_pe[k]:.0f} p.e.\n" + ("target, weight 1" if target else "weight 0"),
                    ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 1200)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(range(3), sst1m.BOARDS, fontsize=11, fontweight="bold", color=INK)
        ax.set_ylabel("p.e. on the patches the board owns", fontsize=9, color=GREY)
        ax.tick_params(axis="y", labelsize=8, colors=GREY)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Three gamma showers counted board by board: a board only teaches the model when its own patches hold a number of p.e. in the window", fontsize=11, color=INK, y=0.995)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.07, wspace=0.22, hspace=0.35)
    path = os.path.join(OUT, "boards_npe_window.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def network_figure():
    """The network of ``examples/train_hexcnn_boards_npe.py`` (the float one; the quantized one has the same layers). Shapes without the batch axis; the parameters are those of ``make_model``."""
    fig, ax = plt.subplots(figsize=(9.0, 11.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 128)
    ax.axis("off")
    cx, w = 22, 56                                              # the column of the boxes

    def box(y, h, lines, face="white", edge=INK, x=cx, width=w):
        """``lines``: the first one is the name (bold), the others the detail (grey). ``y`` is the top of the box."""
        ax.add_patch(plt.Rectangle((x, y - h), width, h, facecolor=face, edgecolor=edge, linewidth=1.1))
        n = len(lines)
        for i, line in enumerate(lines):
            ax.text(x + width / 2, y - h * (i + 1) / (n + 1), line, ha="center", va="center", fontsize=9.5 if i == 0 else 8.2,
                    color=INK if i == 0 else GREY, fontweight="bold" if i == 0 else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0))

    mid = cx + w / 2
    ax.text(50, 127, "4 809 parameters (float model). Shapes are per board, without the batch axis.", ha="center", va="center", fontsize=8.5, color=GREY)
    # -- the wiring: the camera onto three grids, the boards folded into the batch axis
    box(123, 8, ["waveform", "432 patches x 16 samples"], face=LIGHT)
    arrow(mid, 115, mid, 111)
    box(111, 8, ["ScatterToBoards", "the 3 boards on the same 19 x 14 grid"], face=LIGHT)
    for k, board in enumerate(("B1X", "B2X", "B3X")):
        x = cx + 4 + k * 18
        ax.add_patch(plt.Rectangle((x, 96), 14, 5, facecolor=tint(COLOUR[board], 0.3), edgecolor=COLOUR[board], linewidth=1.2))
        ax.text(x + 7, 98.5, board, ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
        arrow(x + 7, 103, x + 7, 101)
        ax.plot([x + 7, x + 7], [103, 103], color=INK)
    ax.text(cx + w + 2, 98.5, "(3B, 16, 19, 14, 1)\nthe boards are folded\ninto the batch axis", ha="left", va="center", fontsize=8, color=GREY)
    # -- the core of ONE board, the same weights for the three
    layers = [["temporal_0", "convolution along time, kernel 5, stride 2, 8 channels, ReLU", "(8, 19, 14, 8)    48 parameters"],
              ["temporal_1", "convolution along time, kernel 3, 8 channels, ReLU", "(8, 19, 14, 8)    200 parameters"],
              ["time_mean", "mean over time", "(19, 14, 8)"],
              ["spatial_shared", "hexagonal convolution, 1 ring, 16 channels, ReLU", "(19, 14, 16)    912 parameters"],
              ["spatial_trigger", "hexagonal convolution, 1 ring, stride 2, 32 channels, ReLU", "(9, 7, 32)    3 616 parameters"],
              ["global_mean", "mean over the cells", "(32)"]]
    h, gap, y = 10, 3.2, 90
    frame_top = y + 3
    for k, lines in enumerate(layers):
        box(y, h, lines)
        if k < len(layers) - 1:
            arrow(mid, y - h, mid, y - h - gap)
        y -= h + gap
    frame_bottom = y + gap - 2
    ax.add_patch(plt.Rectangle((cx - 4, frame_bottom), w + 8, frame_top - frame_bottom, facecolor="none", edgecolor=GREY, linewidth=1.0, linestyle="--"))
    ax.text(cx - 6.5, (frame_top + frame_bottom) / 2, "ONE network, the same weights for the three boards", rotation=90, ha="center", va="center", fontsize=8.5, color=GREY)
    arrow(mid, frame_bottom, mid, frame_bottom - 3)
    # -- back to the event axis and the decision
    y = frame_bottom - 3
    box(y, 8, ["UnfoldBoards", "(3, 32): the boards are an axis again"], face=LIGHT)
    arrow(mid, y - 8, mid, y - 11)
    y -= 11
    box(y, 8, ["dense_out: Dense(1)", "(3, 1)    33 parameters, the same for the three boards"])
    y -= 8
    left, right = cx - 6, cx + w - 22
    box(y - 7, 9, ["board_logits  (3)", "the loss is here, one per board"], face=tint(COLOUR["B1X"], 0.6), edge=COLOUR["B1X"], x=left, width=28)
    box(y - 7, 9, ["trigger  (1)", "BoardMax: fires if ANY board does"], face=LIGHT, x=right, width=28)
    arrow(mid - 8, y, left + 14, y - 7)
    arrow(mid + 8, y, right + 14, y - 7)
    ax.set_ylim(y - 18, 129)
    fig.tight_layout()
    path = os.path.join(OUT, "boards_network.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    for path in (camera_figure(), grid_figure(), network_figure(), npe_figure(sys.argv[1])):
        print("written", path)


if __name__ == "__main__":
    main()
