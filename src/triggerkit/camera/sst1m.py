"""SST-1M (DigiCam) camera tables of triggerkit, from sst1mpipe.

The tables of the camera come from sst1mpipe (``sst1mpipe.instrument.camera.DigiCam``, built by sst1m-cts from the official camera_config.cfg that sst1mpipe ships):
the pixels of each patch (``patch_matrix``) and the patch7 cluster of each patch (``cluster_7_matrix``). This module gives them in the form the trigger stages of
triggerkit (TensorFlow) use, and adds what sst1mpipe does not have:

* pixel_positions():   (1296, 2) pixel positions, CSV units (cm, camera rotated by 90 deg), read from sst1mpipe's camera_config.cfg
* patch_of_pixel():    (1296,) patch of each pixel                    (sst1mpipe ``patch_matrix``)
* patch_triplets():    (432, 3) pixels of each patch, increasing id     (sst1mpipe ``patch_matrix``)
* patch7_clusters():   patches of the patch7 cluster of each patch, itself first (sst1mpipe ``cluster_7_matrix``)
* patch_positions():   (432, 2) position of each patch = its first pixel
* tdscan_neighbors(e): TDSCAN neighbourhood of radius e, one slot per hexagon cell (the TensorFlow TDSCAN, any radius)
* board_patches(b):    patches seen by trigger board b (own + overlap), see BOARDS
* digicam():           sst1mpipe's ``DigiCam`` (its sparse matrices are the numpy FADC and patch7: ``patch_matrix.dot``, ``cluster_7_matrix.dot``)
* tdscan_emulator():   sst1mpipe's ``TriggerTDSCANEmulator`` of the deployed TDSCAN (floating point, its defaults: the edges 16, 24 ... 128, eps_t 2 and the
                       10 power-of-2 weights of the FPGA), the numpy TDSCAN
"""
import csv
from functools import lru_cache
from importlib.resources import files

import numpy as np

N_PIXELS = 1296
N_PATCHES = 432

# The three FPGA trigger boards; each one gets a third of the patches (its own)
# plus the patches of the neighbouring boards it needs for its patch7 clusters.
BOARDS = ("B1X", "B2X", "B3X")

# Columns of camera_config.cfg (see its header).
_PIXEL_SW_ID, _X_PIXEL, _Y_PIXEL = 8, 9, 10

SCORE_UNIT = 128             # TDSCAN register units per score unit: the FPGA threshold register is score * 128 (the deployed weights are multiples of 1/128)


@lru_cache(maxsize=None)
def digicam():
    """sst1mpipe's ``DigiCam`` (``sst1mpipe.instrument.camera``): ``patch_matrix`` (432, 1296) and ``cluster_7_matrix`` (432, 432), sparse, patch_sw_id order."""
    from sst1mpipe.instrument.camera import DigiCam
    return DigiCam


@lru_cache(maxsize=None)
def tdscan_emulator():
    """sst1mpipe's ``TriggerTDSCANEmulator`` with its defaults (floating point): the deployed TDSCAN. ``.scores(traces)`` (432, T) gives the score, ``score_quantizer``
    of ``sst1mpipe.trigger.emulator`` the 4-bit codes, ``.weights`` the (5, 2) [centre, neighbours] weights of the taps t-2 ... t+2. The score times
    :data:`SCORE_UNIT` is the register value of the FPGA. Not its fixed-point mode with ``sst1mpipe_trigger_emulator_data.json``: those formats (SQ5.2) are a
    variant of the quantization sweep, not the deployed firmware (UQ4.0 / SQ1.7 / SQ8.7 / SQ11.7, the same numbers as floating point)."""
    from sst1mpipe.constants import SUBARRAY_DESCRIPTION
    from sst1mpipe.trigger import TriggerTDSCANEmulator
    return TriggerTDSCANEmulator(SUBARRAY_DESCRIPTION)


@lru_cache(maxsize=None)
def _camera_config():
    """sst1mpipe's camera_config.cfg, rows sorted by pixel_sw_id."""
    from sst1mpipe.resources import CAMERA_CONFIG_FILE
    with CAMERA_CONFIG_FILE.open() as f:
        rows = np.array([line.split() for line in f if line.strip() and not line.startswith("#")], dtype=float)
    rows = rows[np.argsort(rows[:, _PIXEL_SW_ID])]
    if not np.array_equal(rows[:, _PIXEL_SW_ID], np.arange(N_PIXELS)):
        raise ValueError("camera_config.cfg must list each of the 1296 pixels once")
    return rows


def pixel_positions():
    """(1296, 2) pixel positions. camera_config.cfg gives (x, y) in mm; the
    historical CSVs (and every geometry built from them) use (-y, -x) in cm."""
    rows = _camera_config()
    return np.round(np.c_[-rows[:, _Y_PIXEL], -rows[:, _X_PIXEL]] / 10, 3)  # CSV precision: 0.01 mm


@lru_cache(maxsize=None)
def patch_triplets():
    """(432, 3) pixel ids of each patch, in increasing order: the rows of sst1mpipe's ``patch_matrix``. Cached and read-only: shared by every caller (copy it to change it)."""
    matrix = digicam().patch_matrix.tocsr()
    triplets = np.array([np.sort(matrix.indices[matrix.indptr[p]:matrix.indptr[p + 1]]) for p in range(N_PATCHES)], dtype=np.int64)
    if triplets.shape != (N_PATCHES, 3):
        raise ValueError(f"sst1mpipe's patch_matrix must give 3 pixels per patch, got {triplets.shape}")
    triplets.flags.writeable = False
    return triplets


@lru_cache(maxsize=None)
def patch_of_pixel():
    """(1296,) the patch (0..431) each pixel belongs to (sst1mpipe's ``patch_matrix``). Cached and read-only: shared by every caller (copy it to change it)."""
    table = np.empty(N_PIXELS, dtype=np.int64)
    table[patch_triplets()] = np.arange(N_PATCHES)[:, None]
    table.flags.writeable = False
    return table


def patch7_clusters():
    """List of 432 lists: the patch7 cluster of each patch (sst1mpipe's ``cluster_7_matrix``), the patch itself first, then its neighbours by increasing id
    (fewer than 7 at the edge)."""
    matrix = digicam().cluster_7_matrix.tocsr()
    clusters = []
    for p in range(N_PATCHES):
        members = sorted(int(q) for q in matrix.indices[matrix.indptr[p]:matrix.indptr[p + 1]] if q != p)
        clusters.append([p] + members)
    return clusters


def patch_positions():
    """(432, 2) position of each patch, taken as the position of its first pixel."""
    return pixel_positions()[patch_triplets()[:, 0]]


def _patch_hex_coordinates():
    """Integer coordinates (u, v) of the patches on their hexagonal grid.

    Patches sit on rows of constant y; along a row they are 2 steps of u apart
    and consecutive rows are shifted by 1 step (u and v have the same parity).
    v grows with decreasing y, u with increasing x.
    """
    x, y = patch_positions().T
    row_y = np.unique(np.round(y, 3))
    row_step = np.diff(row_y).min()
    v = np.round((row_y.max() - y) / row_step).astype(int)
    half_step = min(np.diff(np.sort(x[v == row])).min() for row in np.unique(v) if np.sum(v == row) > 1) / 2
    u = np.round((x - x.min()) / half_step).astype(int)
    if np.any((u - v) % 2):
        raise ValueError("Patch positions are not on a hexagonal grid")
    return u, v


def tdscan_neighbors(eps_xy):
    """TDSCAN neighbour table (432, n_slots) for a hexagon of radius eps_xy.

    Slot s always holds the same offset from the patch: the cells of the
    hexagon row by row (top to bottom), left to right in each row; the patch
    itself is the middle slot. -1 where the cell is outside the camera.
    """
    u, v = _patch_hex_coordinates()
    patch_at = {(ui, vi): patch for patch, (ui, vi) in enumerate(zip(u, v))}
    offsets = [
        (du, dv)
        for dv in range(-eps_xy, eps_xy + 1)
        for du in range(-2 * eps_xy, 2 * eps_xy + 1)
        if (du + dv) % 2 == 0 and abs(dv) + abs(du) <= 2 * eps_xy
    ]
    return np.array([[patch_at.get((u[p] + du, v[p] + dv), -1) for du, dv in offsets] for p in range(N_PATCHES)])


@lru_cache(maxsize=None)
def board_patches(board):
    """(patch_ids, is_overlap) of a trigger board, both sorted by increasing patch id.

    ``is_overlap`` is True for the patches the board only receives from its neighbours;
    the others (144 per board) are its own. Read from CTA_SST1M_board_pixels_<board>.csv
    (generated from camera_config.cfg by camera-mapping/main.py).
    """
    if board not in BOARDS:
        raise ValueError(f"unknown board {board!r}, expected one of {BOARDS}")
    with files("triggerkit.camera").joinpath(f"CTA_SST1M_board_pixels_{board}.csv").open() as f:
        rows = sorted((int(r["patch_sw_id"]), bool(int(r["is_overlap"]))) for r in csv.DictReader(f))
    patch_ids = np.array([patch for patch, _ in rows], dtype=np.int64)
    is_overlap = np.array([overlap for _, overlap in rows], dtype=bool)
    patch_ids.flags.writeable = is_overlap.flags.writeable = False      # cached: shared by every caller
    return patch_ids, is_overlap


def board_own_mask():
    """(len(BOARDS), 432) bool: True where the patch belongs to the board (not overlap)."""
    mask = np.zeros((len(BOARDS), N_PATCHES), dtype=bool)
    for k, board in enumerate(BOARDS):
        patch_ids, is_overlap = board_patches(board)
        mask[k, patch_ids[~is_overlap]] = True
    return mask
