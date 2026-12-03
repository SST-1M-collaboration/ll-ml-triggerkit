"""The trigger stages that follow the FADC, in plain numpy, BEFORE any threshold: patch7 sums (``beta``) and TDSCAN scores (``gamma``) of the 432 patch traces
(``alpha``, the FADC output). Shared by the viewer and by ``triggerkit-convert --stages``.

* ``alpha``  (432, T): the FADC output, what the trigger sees (``triggerkit.camera.fadc``, or the traces recorded by the FPGA on real data).
* ``beta``   (432, T): patch7, the sum of the traces of the 7 patches of the cluster of each patch (fewer at the edge of the camera), not clipped, so up to 7 x 255 = 1785.
  Compared with a threshold (e.g. 460 on real data, 222 / 198 in the simulations) the trigger fires; the old ``DigitalSum`` stage with ``threshold_flower=None`` gave the same.
* ``gamma``  (432, T): the score of the DEPLOYED TDSCAN: ``score_quantizer`` (code = number of edges 16, 24 ... 128 the sample reaches, 0..15), then the codes of the patch and of
  its (up to 6) neighbours weighted over the taps t-2..t+2 with the ring weights (power of 2: the deployed ones, ``stats_tdscan.RING_WEIGHTS``, the HLS core, sst1mpipe's emulator).
  The score is an integer multiple of 1/128: ``score * 128`` are the register units of the FPGA thresholds (e.g. 2050 on the real data of 2026-10-26, 8.109374 * 128 for 50 kHz
  in the simulations). NOT the old digital-sum -> TDSCAN hybrid of the first conversion scripts: the deployed TDSCAN reads ``alpha`` directly.

Checked: the same scores as the TensorFlow chain of ``tdscan_chain.build_chain`` (identical on 325 simulated events) and the same decisions as the FPGA on 11 982 + 11 982 recorded
real events (a validation made in the research repository, not shipped here). The window is whatever ``T`` is given: the taps are zero-padded at both ends, as in the viewer.
:func:`tdscan` also takes the other settings of the TensorFlow ``TDSCAN`` layer (``edges``, ``eps_xy``, ``eps_t``, ``share_neighbors``, the weights), with the same results
(``tests/test_trigger_numpy.py`` compares them with the layer).
"""
from functools import lru_cache

import numpy as np

from triggerkit.camera import sst1m

EDGES = np.arange(16, 129, 8.0)
RING_WEIGHTS = np.floor(128 * np.array([0.5, -0.0078125, -0.5, -0.03125, -0.5, -0.125, 0.5, 0.0625, 0.5, 0.25])) / 128   # (centre, neighbours) for t-2 ... t+2
SCORE_UNIT = 128                                                                                                          # register units per score unit


@lru_cache(maxsize=None)
def _cluster_index():
    """``(index (432, 7), mask (432, 7))``: the patches of each patch7 cluster, the patch itself first, padded with 0 where the cluster is smaller (mask False)."""
    clusters = sst1m.patch7_clusters()
    index = np.zeros((sst1m.N_PATCHES, 7), dtype=int)
    mask = np.zeros((sst1m.N_PATCHES, 7), dtype=bool)
    for patch, cluster in enumerate(clusters):
        index[patch, :len(cluster)] = cluster
        mask[patch, :len(cluster)] = True
    return index, mask


def patch7_sums(alpha):
    """``beta``: (..., 432, T) sum of the traces of the cluster of each patch, int64, not clipped."""
    alpha = np.asarray(alpha)
    index, mask = _cluster_index()
    total = np.zeros(alpha.shape, dtype=np.int64)
    for slot in range(index.shape[1]):                                          # one cluster slot at a time: a (B, 432, 7, T) array of a whole file would need tens of GB
        total += alpha[..., index[:, slot], :].astype(np.int64) * mask[:, slot, None]
    return total


@lru_cache(maxsize=None)
def _neighbourhood(eps_xy):
    """``(index (432, K), valid (432, K), ring (K,))``: the K slots of the hexagon of radius ``eps_xy`` around each patch, in the order of the TensorFlow
    ``TDSCAN`` layer (row by row, the patch in the middle slot), -1 / False where the cell is outside the camera, and the ring (hex distance) of each slot."""
    if eps_xy == 0:
        index = np.arange(sst1m.N_PATCHES)[:, None]
    else:
        index = sst1m.tdscan_neighbors(eps_xy)
    ring = []                                                                   # the slot -> ring map of TDSCAN.generate_list_kernel_eps_xy
    for y in range(-eps_xy, eps_xy + 1):
        for x in range(max(-eps_xy, -y - eps_xy), min(eps_xy, -y + eps_xy) + 1):
            ring.append((abs(x) + abs(y) + abs(x + y)) // 2)
    ring = np.array(ring)
    if index.shape[1] != len(ring):
        raise ValueError(f"eps_xy={eps_xy}: {index.shape[1]} neighbour slots but {len(ring)} kernel slots")
    return np.where(index < 0, 0, index), index >= 0, ring


def tdscan(alpha, edges=EDGES, weights=RING_WEIGHTS, *, eps_xy=1, eps_t=2, share_neighbors=True):
    """``(code, score)``: the ``score_quantizer`` codes (..., 432, T) int and the TDSCAN score (..., 432, T) float64, before any threshold.

    The defaults are the deployed TDSCAN. The other settings are those of the TensorFlow ``TDSCAN`` layer (``tdscan_chain.build_chain``), with the same results:

    * ``edges``: the edges of the ``score_quantizer``; the code of a sample is the number of edges it reaches (``searchsorted(..., side="right")``). ``None``: no
      quantizer, the code is the sample itself (kept as it is: integers stay integers, floats stay floats, as the layer reads them).
    * ``eps_xy``: the radius of the hexagon around the patch (1: the patch and its 6 neighbours; 2: 19 cells; 0: the patch alone). Cells outside the camera count 0.
    * ``eps_t``: the taps t - eps_t ... t + eps_t; samples outside the window count 0.
    * ``weights`` with ``share_neighbors=True``: one weight per ring (hex distance 0 = the patch, 1, ..., eps_xy) and per tap, ``(2 * eps_t + 1, eps_xy + 1)``, or flat in
      that order: (ring 0, ring 1, ...) for t - eps_t, then for the next tap, ... (the deployed 10 weights: (centre, neighbours) for t-2 ... t+2). With
      ``share_neighbors=False``: one weight per slot of the hexagon and per tap, ``(2 * eps_t + 1, K)`` (K = 7 for eps_xy=1, 19 for eps_xy=2), the slots in the order of
      ``sst1m.tdscan_neighbors`` and of ``TDSCAN.kernel`` (row by row, the patch in the middle).
    """
    alpha = np.asarray(alpha)
    eps_xy, eps_t = int(eps_xy), int(eps_t)
    if eps_xy < 0 or eps_t < 0:
        raise ValueError(f"eps_xy and eps_t must be >= 0, got {eps_xy} and {eps_t}")
    index, valid, ring = _neighbourhood(eps_xy)
    n_taps = 2 * eps_t + 1
    n_cols = eps_xy + 1 if share_neighbors else len(ring)
    weights = np.asarray(weights, dtype=float)
    if weights.size != n_taps * n_cols:
        what = f"(2 * eps_t + 1, eps_xy + 1) = ({n_taps}, {n_cols}): one weight per ring and per tap" if share_neighbors else \
            f"(2 * eps_t + 1, K) = ({n_taps}, {n_cols}): one weight per slot of the hexagon and per tap"
        raise ValueError(f"{weights.size} weights given, the TDSCAN with eps_xy={eps_xy}, eps_t={eps_t}, share_neighbors={share_neighbors} needs {what}")
    weights = weights.reshape(n_taps, n_cols)
    if edges is None:
        code = alpha.astype(np.float64) if alpha.dtype.kind == "f" else alpha.astype(np.int64)     # a float trace is not truncated
    else:
        code = np.searchsorted(np.asarray(edges, dtype=float), alpha, side="right")
    accumulator = np.float64 if code.dtype.kind == "f" else np.int64

    groups = [ring == r for r in range(eps_xy + 1)] if share_neighbors else [np.arange(len(ring)) == k for k in range(len(ring))]
    n_t = alpha.shape[-1]
    score = np.zeros(alpha.shape, dtype=float)
    identity = np.arange(sst1m.N_PATCHES)
    for column, slots in enumerate(groups):                                     # the summed codes of a ring (or of one slot), then its taps
        if not weights[:, column].any():
            continue
        summed = None
        for slot in np.flatnonzero(slots):
            if np.array_equal(index[:, slot], identity):                        # the patch itself: no copy
                part = code
            elif valid[:, slot].all():
                part = code[..., index[:, slot], :]
            else:
                part = code[..., index[:, slot], :] * valid[:, slot, None]      # cells outside the camera count 0
            summed = part.astype(accumulator) if summed is None else summed + part
        for tap in range(n_taps):
            shift = tap - eps_t                                                 # the score at t uses the codes at t + shift
            lo, hi = max(0, -shift), min(n_t, n_t - shift)
            if hi > lo and weights[tap, column] != 0:
                score[..., lo:hi] += weights[tap, column] * summed[..., lo + shift:hi + shift]
    return code, score


def tdscan_register(alpha, edges=EDGES, weights=RING_WEIGHTS, **settings):
    """``gamma``: the TDSCAN score in register units, (..., 432, T) int16 (``score * 128`` rounded: exact for weights in multiples of 1/128, as the deployed ones).
    ``settings``: ``eps_xy``, ``eps_t``, ``share_neighbors`` of :func:`tdscan`."""
    register = np.rint(tdscan(alpha, edges, weights, **settings)[1] * SCORE_UNIT)
    if register.size and np.abs(register).max() > np.iinfo(np.int16).max:
        raise OverflowError(f"the TDSCAN score in register units reaches {np.abs(register).max():.0f}, more than an int16 holds (the deployed weights stay within about +-6500): these weights cannot be written in the 16-bit register")
    return register.astype(np.int16)
