#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plots and reports from statistics files (format ``stats_v2``, written by ``compute_statistics``; see :mod:`triggerkit.Statistics.stats_file`).

A chain is named by a *config*: a list of ``(stage name, parameters)``, one per stage, for instance
``[("digital_sum", {"threshold_flower": 2229, "mode": "patch7"})]``. :class:`StatPlotter` reads the statistics files of one or several folders and finds, for a
config, the file whose stored chain has the same stages with the SAME parameters: every parameter the file stores must be in the config with the same value
(only ``id``, ``ring_weights`` and ``kernel_weights`` may be left out). In a report, a config that names no file is listed as skipped (the reference config must name one). A ``"uuid"``
parameter in a config pins one run instead (:meth:`StatPlotter.pinned_uuid`).

The files store no threshold and no rate. A plot reads a chain at the threshold you choose, with one of two arguments (not both):

* ``target_rate_hz``: the threshold that gives this NSB rate, found from the NSB scores of the file;
* ``score_threshold``: this threshold.

With neither, a chain is read at the threshold it was described with (the one of its stored chain). A chain that stored no score cannot be read at another
threshold: the decisions stored in the file are used, with a warning.

Two ways to draw:

* the report, :meth:`StatPlotter.generateReport`: every figure, a Markdown file, and optionally a PDF and an HTML page (see the documentation page "Reports");
* one figure: ``init_plot(...)``, ``add_plot(config)`` for every chain, then ``showPlot(plot_type=...)``.

numpy, h5py and matplotlib only (no TensorFlow).
"""

from __future__ import annotations

import os
import json
import warnings
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib import colors

from triggerkit.Statistics.H5StatsWriter import GATED_OUT_SCORE, PARTICLE_CODES
from triggerkit.Statistics.stats_file import StatsFile
from triggerkit.Statistics.folds import read_folds_group, auc_standard_error, fold_aucs  # noqa: F401

#: name of the score column of a fold view (the "metric" the plots ask for to get the pre-threshold scores)
PRE_THRESHOLD_SCORE_DATASET = "score"
from triggerkit.Statistics.metrics import (  # noqa: F401  (wilson is re-exported: callers import it from here)
    count_fired,
    fires,
    normalize_comparison,
    pick_threshold_from_scores,
    roc_auc_mann_whitney,
    roc_curve,
    trigger_rate_curve,
    wilson,
)

try:
    import h5py
except Exception:  # pragma: no cover
    h5py = None


ConfigType = List[Tuple[str, Dict[str, Any]]]

#: Sentinel for "no fold override given" (as opposed to an explicit fold=None,
#: which means "aggregate every fold"). Distinguishes an unset per-plot/per-config
#: override from a deliberate request to read the unfiltered file.
_FOLD_UNSET = object()


# Effective-area generation setup of the current SST-1M production (the defaults below are the energy range, the slope and the area; the number thrown is NOT a default any more: it is
# read from /sources (StatsFile.simulated) or given with effective_area_expected_N):
#   NSHOW = 3000
#   CSCAT reuse count = 20
#   ESLOPE = -2.0  -> dN/dE ~ E^-2
#   ERANGE = 200 GeV -> 800000 GeV
#   A_GEN = 2705489.3277890724 m^2
EA_DEFAULT_EMIN_TEV = 0.2
EA_DEFAULT_EMAX_TEV = 800.0
EA_DEFAULT_SLOPE = 2.0
EA_DEFAULT_A_GEN_M2 = 2_705_489.3277890724


def _as_str(x: Any) -> str:
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except Exception:
            return str(x)
    return str(x)


def compute_efficiency_wilson(xaxis_list, trigger_list,binning):
    """
    Compute the efficiency per bin of ``xaxis_list`` with Wilson interval errors (68 %, the default of ``wilson``).

    Parameters
    ----------
    xaxis_list : array-like
        X axis to slice on.
    trigger_list : array-like (bool)
        Trigger flag per event (True = triggered).
    binning : np.ndarray
        Bin edges; the bin centres are their geometric means (logarithmic bins).

    Returns
    -------
    dict with ``bin_centers``, ``binning``, ``efficiency``, ``err_low`` and ``err_high`` (one value per bin; NaN for an empty bin).
    """

    # --- bins ---
    bin_centers = np.sqrt(binning[:-1] * binning[1:])

    efficiency = []
    err_low = []
    err_high = []

    # --- loop over bins ---
    for i in range(len(binning) - 1):
        mask = (xaxis_list >= binning[i]) & (xaxis_list < binning[i+1])

        n = np.sum(mask)
        k = np.sum(trigger_list[mask])

        eff, low, high = wilson(k,n)

        efficiency.append(eff)
        err_low.append(low)
        err_high.append(high)

    efficiency = np.array(efficiency)
    err_low = np.array(err_low)
    err_high = np.array(err_high)
    #clip negative uncertainty - edge cases
    err_low = np.clip(err_low, 0, None)
    err_high = np.clip(err_high, 0, None)

    return {
        "bin_centers": bin_centers,
        "binning": binning,
        "efficiency": efficiency,
        "err_low": err_low,
        "err_high": err_high
    }


def compute_ratio_with_errors(model_base, model):
    """
    Compute the ratio of efficiencies ``model`` / ``model_base`` with error propagation.

    Parameters
    ----------
    model_base, model : dict
        Must contain:
        - "bin_centers"
        - "efficiency"
        - "err_low"
        - "err_high"

    Returns
    -------
    dict with same structure
    """

    eff1 = np.asarray(model_base["efficiency"])
    eff2 = np.asarray(model["efficiency"])

    err1_low = np.asarray(model_base["err_low"])
    err1_high = np.asarray(model_base["err_high"])

    err2_low = np.asarray(model["err_low"])
    err2_high = np.asarray(model["err_high"])

    ratio = np.full_like(eff1, np.nan, dtype=float)
    err_low = np.full_like(eff1, np.nan, dtype=float)
    err_high = np.full_like(eff1, np.nan, dtype=float)

    # --- compute ratio + propagated errors ---
    for i in range(len(eff1)):
        if eff1[i] > 0 and eff2[i] == 0:
            # a measured zero of the compared model is a ratio of 0, not a missing point; its upper error is the one of eff2 alone
            ratio[i], err_low[i], err_high[i] = 0.0, 0.0, err2_high[i] / eff1[i]
        elif eff2[i] > 0 and eff1[i] > 0:
            r = eff2[i] / eff1[i]

            # relative errors
            rel_low = np.sqrt(
                (err1_high[i] / eff1[i])**2 +
                (err2_low[i] / eff2[i])**2
            )

            #print(err1_high[i], eff1[i], err1_high[i] / eff1[i], err2_low[i],eff2[i],err2_low[i] / eff2[i])

            rel_high = np.sqrt(
                (err1_low[i] / eff1[i])**2 +
                (err2_high[i] / eff2[i])**2
            )

            ratio[i] = r
            err_low[i] = r * rel_low
            err_high[i] = r * rel_high
            #print(r, rel_low, rel_high, r * rel_low, r * rel_high)

    return {
        "bin_centers": model_base["bin_centers"],
        "efficiency": ratio,
        "binning": model_base["binning"],
        "err_low": err_low,
        "err_high": err_high
    }


class StatPlotter:
    """The statistics files of one or several folders, and the plots that compare the chains they hold (see the module docstring).

    Parameters
    ----------
    base_reference_config : config
        The chain every ratio is taken against, and whose events give the default ranges of the plots. ``ValueError`` when no file of the folders holds it.
    stat_folder : str or list of str
        Folder(s) of the statistics files (``*.h5``, ``*.hdf5``). A file that cannot be read is skipped with a message.
    allow_h5 : bool
        ``False`` reads no file (the reference config is then not found).
    float_atol, float_rtol : float
        Tolerances used to compare the numbers of a config with those stored in a file.
    fold : str or None
        The fold every plot reads (a file holds several: rotations, NSB conditions, ...). ``None``: all the folds together.
        ``add_plot(..., fold=...)`` overrides it for one curve.
    style : "report" or "paper"
        ``"paper"``: figures for a publication (no title, white background, one-column size, fonts embedded in the PDF).
    """

    def __init__(
        self,
        base_reference_config: ConfigType = [("digital_sum", {"threshold_flower": 2229, "mode": "patch7"})],
        stat_folder: Union[str, List[str]] = "output_gamma",
        allow_h5: bool = True,
        float_atol: float = 1e-6,
        float_rtol: float = 1e-5,
        fold: Optional[str] = None,
        style: str = "report",
    ):
        # Accept either a single folder string or a list of folders.
        folders = [stat_folder] if isinstance(stat_folder, str) else list(stat_folder)
        self.stat_folder = folders[0]  # kept for backwards-compat (e.g. report output dir)
        self.base_reference_config = base_reference_config

        # Optional cross-validation fold selection. A stats file may hold several
        # folds (a `fold` column in /events + a /folds table). fold=None reads
        # every event = the aggregate over all folds (default, unchanged). Setting
        # fold="rot120_rolled" restricts every event read to that single fold, so
        # the same plots can be drawn per fold to inspect leakage in detail.
        self._fold_filter = fold
        # The constructor's fold is the RESET point for any per-plot/per-config
        # override made below (see _apply_fold_override): an entry that doesn't
        # ask for a specific fold falls back to this, not to "aggregate everything".
        self._default_fold = fold

        # style="report" (default): the report look (large fonts, titles, tinted
        # background). style="paper": figures for a publication -- no titles
        # (the caption replaces them), white background, one-column size,
        # smaller fonts and lines, fonts embedded in PDF output. Only the saved
        # single-plot files change; the section titles of the PDF report stay.
        if style not in ("report", "paper"):
            raise ValueError(f"style must be 'report' or 'paper', got {style!r}")
        self.style = style
        self.float_atol = float_atol
        self.float_rtol = float_rtol
        self.wilson_level = 0.68

        self.all_results: List[Tuple[str, Dict[str, Any]]] = []
        # needed before the first get_results() (base config lookup below)
        self._warned_messages: set[str] = set()

        if allow_h5:
            for folder in folders:
                for fn in sorted(os.listdir(folder)):
                    if fn.endswith(".h5") or fn.endswith(".hdf5"):
                        path = os.path.join(folder, fn)
                        try:
                            self.all_results.append((fn, self._load_h5_meta(path)))
                        except (OSError, BlockingIOError, RuntimeError, ValueError, KeyError) as exc:      # KeyError: a file without a column the plots need (n_pe)
                            # Skip files that are unreadable (e.g. being written by a
                            # concurrent job, truncated, or corrupt) instead of failing
                            # the whole session.
                            print(f"Skipping unreadable stats file '{fn}': {exc}")

        # Resolve base config
        self.base_config_result = self.get_results(base_reference_config)
        if self.base_config_result is None:
            raise ValueError("Base reference configuration not found in the provided stat folder.")

        # plot state
        self.metrics = "n_pe"
        self.x_range = None
        self.nbins = 50
        self.mode = "efficiency"
        self.target_rate_hz = None
        self.score_threshold = None
        self._distinct_plot_palette = [
            "#2E91E5",
            "#E15F99",
            "#1CA71C",
            "#FB0D0D",
            "#DA16FF",
            "#B68100",
            "#750D86",
            "#00A08B",
            "#FC0080",
            "#6C7C32",
            "#778AAE",
            "#862A16",
        ]

        self._roc_auc_cache: Dict[Any, float] = {}
        self._score_threshold_cache: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
        self._score_rate_cache: Dict[Tuple[str, float, str], float] = {}
        # (path, fold) -> stored NSB rate; the file is immutable once written
        self._fold_rate_cache: Dict[Tuple[str, str], Optional[float]] = {}
        # (path, fold, binning) -> n_pe histogram of the gamma events (sanity check)
        self._npe_hist_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._queued_plot_colors: Dict[str, str] = {}
        self._active_plot_colors: Dict[str, str] = {}
        self._active_plot_linestyles: Dict[str, str] = {}
        # Shade-by-fold overlay mode (see _get_config_plot_color /
        # _get_fold_plot_linestyle): off by default so every existing
        # single-condition report keeps its plain config colors unchanged.
        # generateReport turns this on only while rendering the dedicated
        # "all conditions overlaid" plot alongside the per-condition pages.
        self._shade_by_fold_active: bool = False
        self._active_plot_shade_idx: Dict[str, int] = {}
        # the event type the efficiency-vs-n_pe / energy plots are about (set per section by generateReport)
        self._report_kind: str = "gamma"

        # base trigger-rate cache
        if isinstance(self.base_config_result.get("trigger_rate"), tuple):
            self.base_ref_trigger_rate = self.base_config_result["trigger_rate"][0]
            self.base_ref_trigger_rate_std = self.base_config_result["trigger_rate"][1]
        else:
            self.base_ref_trigger_rate = self.base_config_result.get("trigger_rate", 0.0)
            self.base_ref_trigger_rate_std = -1.0

        # ----------------------------
        # Generic plotting API (queue-based)
        #
        # Motivation:
        #   Let users write one plotting script with:
        #     - init_plot(...)  (store plot options)
        #     - add_plot(...)   (queue configs)
        #     - showPlot(plot_type=...)  (render the chosen plot)
        #   so they don't have to switch between addPlotAbsolute/addPlotRatio/addPlotEffectiveArea.
        #
        # Notes:
        #   - The legacy initPlotXXX/addPlotXXX API is still available.
        #   - If you call showPlot() without plot_type, it behaves like before (just saves/shows the current figure).
        self._plot_init_kwargs: Dict[str, Any] = {}
        self._queued_plots: List[Dict[str, Any]] = []

    def _normalize_metric_name(self, metric: str) -> str:
        metric_name = _as_str(metric).strip()
        aliases = {
            "npe": "n_pe",
            "n_pe": "n_pe",
            "energy": "energy",
            "tenergy": "energy",
        }
        return aliases.get(metric_name.lower(), metric_name)

    def _config_color_key(self, config: ConfigType) -> str:
        try:
            return json.dumps(config, sort_keys=True, default=str)
        except Exception:
            return repr(config)

    def _color_for_palette_index(self, index: int) -> str:
        if index < len(self._distinct_plot_palette):
            return self._distinct_plot_palette[index]
        hue = (float(index) * 0.618033988749895) % 1.0
        rgb = colors.hsv_to_rgb((hue, 0.68, 0.88))
        return colors.to_hex(rgb)

    def _get_config_plot_color(self, config: ConfigType) -> str:
        config_key = self._config_color_key(config)
        queued_color = self._queued_plot_colors.get(config_key)
        if queued_color is not None:
            self._active_plot_colors.setdefault(config_key, queued_color)
            base = queued_color
        elif config_key in self._active_plot_colors:
            base = self._active_plot_colors[config_key]
        else:
            base = self._active_plot_colors[config_key] = self._color_for_palette_index(len(self._active_plot_colors))
        if self._shade_by_fold_active:
            return self._apply_fold_shade(base)
        return base

    # Tint/shade cycle for the "all conditions overlaid" plot: first
    # condition seen is blended toward white (lighter), second toward black
    # (darker), extending outward for a 3rd/4th condition. Positive = blend
    # fraction toward white, negative = blend fraction (as abs value) toward
    # black.
    _distinct_plot_shade_deltas = [0.35, -0.22, 0.6, -0.42, 0.15, -0.6]

    def _apply_fold_shade(self, base_hex: str) -> str:
        fold_key = "__all__" if self._fold_filter is None else str(self._fold_filter)
        if fold_key not in self._active_plot_shade_idx:
            self._active_plot_shade_idx[fold_key] = len(self._active_plot_shade_idx)
        idx = self._active_plot_shade_idx[fold_key]
        delta = self._distinct_plot_shade_deltas[idx % len(self._distinct_plot_shade_deltas)]
        r, g, b = colors.to_rgb(base_hex)
        if delta >= 0:
            r, g, b = (r + (1.0 - r) * delta, g + (1.0 - g) * delta, b + (1.0 - b) * delta)
        else:
            f = -delta
            r, g, b = (r * (1.0 - f), g * (1.0 - f), b * (1.0 - f))
        return colors.to_hex((r, g, b))

    # Color already separates curves by trigger CONFIG (same chain -> same
    # color across every fold/condition it's plotted under, see
    # _get_config_plot_color above). That leaves same-chain, different-fold
    # curves (e.g. PATCH7 under "low" vs "medium") drawn in an identical
    # color -- indistinguishable except by reading the legend text. Linestyle
    # fills that second axis: keyed on the currently active fold
    # (self._fold_filter, set by _apply_fold_override right before each
    # curve is drawn), auto-assigned in order of first appearance and reset
    # per combined plot alongside the color state (_reset_custom_legend_state)
    # -- so it stays automatic as more conditions or configs are added later,
    # with no per-plot hardcoding needed.
    _distinct_plot_linestyle_cycle = ["-", "--", ":", "-.",
                                       (0, (3, 1, 1, 1)), (0, (1, 1))]

    def _linestyle_for_palette_index(self, index: int) -> Any:
        return self._distinct_plot_linestyle_cycle[index % len(self._distinct_plot_linestyle_cycle)]

    def _get_fold_plot_linestyle(self) -> Any:
        if self._shade_by_fold_active:
            # Shade already encodes the condition axis in this mode (see
            # _apply_fold_shade) -- stacking dashes on top would double-encode
            # the same distinction and add visual noise for no extra clarity.
            return "-"
        fold_key = "__all__" if self._fold_filter is None else str(self._fold_filter)
        if fold_key not in self._active_plot_linestyles:
            self._active_plot_linestyles[fold_key] = self._linestyle_for_palette_index(
                len(self._active_plot_linestyles))
        return self._active_plot_linestyles[fold_key]

    def _metric_xlabel(self, metric: str) -> str:
        metric_name = self._normalize_metric_name(metric)
        if metric_name == "n_pe":
            return "Number of Photoelectrons (n_pe)"
        if metric_name == "energy":
            return "Energy (TeV)"
        return metric_name

    # ----------------------------
    # Loading / matching configs
    # ----------------------------

    def _stats(self, path: str) -> StatsFile:
        """The ``StatsFile`` of a path, read once."""
        cache = self.__dict__.setdefault("_stats_files", {})
        if path not in cache:
            cache[path] = StatsFile(path)
        return cache[path]

    def _load_h5_meta(self, h5_path: str) -> Dict[str, Any]:
        """What the plots need to know about a file. Cheap: the file stores no threshold and no rate, so nothing here depends on one."""
        sf = self._stats(h5_path)
        meta: Dict[str, Any] = {"_format": "h5", "_path": h5_path, "uuid": sf.uuid, "created_utc": sf.created_utc,
                                "description": sf.description.get("text", "")}
        meta["camera_name"] = sf.camera_name
        meta["format"] = _as_str(sf.attrs.get("format", "stats_v2"))
        chain = sf.trigger_chain
        meta["trigger_chain"] = [(str(stage), dict(params)) for stage, params in chain]
        meta["has_pre_threshold_score"] = sf.has_score
        meta["_layout"] = "events"

        # What describes the first fold (the reference one): its event counts and the n_pe range of its gammas
        first = sf.fold_names[0] if sf.fold_names else None
        meta["window_sec"] = sf.nsb_window_sec(first) if first is not None else sf.window_sec
        meta.update(num_events_gamma=0, num_events_nsb=0, num_events_proton=0, num_events_muon=0, nsb_trig=-1, trigger_rate=None)
        if first is not None:
            read = sf.read_counts(first)
            meta["num_events_gamma"], meta["num_events_nsb"] = read.get("gamma", 0), read.get("nsb", 0)
            meta["num_events_proton"], meta["num_events_muon"] = read.get("proton", 0), read.get("muon", 0)
            if not sf.has_score:                   # a decision, not a score: what fired is all there is
                meta["nsb_trig"] = sf.counts(first).get("nsb", {}).get("triggered", -1)
            view = sf.fold(first, columns=["particle", "n_pe"], decide=False)
            npe = view["n_pe"][(view["particle"] == PARTICLE_CODES["gamma"]) & np.isfinite(view["n_pe"])]
            if npe.size:
                meta["gamma_n_pe_min"], meta["gamma_n_pe_max"] = float(npe.min()), float(npe.max())
        # the threshold the chain was DESCRIBED with: the reference of the plots, whatever threshold they then ask for
        meta["reference_threshold"] = sf.reference_threshold if sf.reference_threshold is not None else self._extract_threshold_from_chain(chain)
        meta["threshold_comparison"] = self._normalize_threshold_comparison(sf.comparison)
        return meta

    def _nsb_window_sec(self, result: Dict[str, Any]) -> float:
        """The time one NSB event of the selected fold stands for (its condition's: a NSB made by a trigger is one event per 1 / rate)."""
        if not self._is_h5(result):
            return float(result.get("window_sec", 75e-9))
        sf = self._stats(result["_path"])
        fold = self._fold_filter if self._fold_filter is not None else (sf.fold_names[0] if sf.fold_names else None)
        return sf.nsb_window_sec(fold) if fold is not None else sf.window_sec

    def _extract_threshold_from_chain(self, chain: ConfigType) -> Optional[float]:
        last_threshold = None
        for stage, raw_params in chain:
            if str(stage).lower() != "threshold":
                continue
            params = self._as_mapping(raw_params) or {}
            if "threshold" not in params:
                continue
            try:
                last_threshold = float(params["threshold"])
            except Exception:
                continue
        return last_threshold

    @staticmethod
    def _normalize_threshold_comparison(comparison: Optional[str]) -> str:
        return normalize_comparison(comparison)

    def _extract_threshold_comparison_from_chain(self, chain: ConfigType) -> str:
        comparison = "gt"
        for stage, raw_params in chain:
            if str(stage).lower() != "threshold":
                continue
            params = self._as_mapping(raw_params) or {}
            comparison = self._normalize_threshold_comparison(params.get("comparison", comparison))
        return comparison

    @classmethod
    def _score_trigger_mask(
        cls,
        scores: np.ndarray,
        threshold: float,
        comparison: Optional[str] = "gt",
    ) -> np.ndarray:
        # a NaN or gated-out event never fires, whatever the threshold (-inf too): the rule of StatsFile and of the threshold candidates
        return fires(np.asarray(scores, dtype=np.float32), float(threshold), cls._normalize_threshold_comparison(comparison))

    def _warn_once(self, key: str, message: str) -> None:
        if key in self._warned_messages:
            return
        self._warned_messages.add(key)
        print(message)

    # Descriptive keys describe a run rather than distinguish it. They are
    # ignored during matching unless a reference config explicitly pins them
    # (e.g. to disambiguate two variants that differ only by their weights).
    _IGNORED_MATCH_KEYS = ("id", "ring_weights", "kernel_weights")
    # Weight arrays get a shape-insensitive, looser comparison (see _weights_equal).
    _WEIGHT_MATCH_KEYS = ("ring_weights", "kernel_weights")
    # Absolute tolerance for pinned weight matching. Generous enough to accept
    # the rounded weights printed in the "Trigger chain info" log (4 decimals),
    # tight enough to still tell genuinely different weight sets apart.
    _weight_match_atol = 1e-3

    def _value_equal(self, a: Any, b: Any) -> bool:
        # numeric tolerance
        if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
            return bool(np.isclose(float(a), float(b), atol=self.float_atol, rtol=self.float_rtol))
        # list/array tolerance (e.g. score_quantizer edges, tdscan ring weights)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            try:
                aa = np.asarray(a, dtype=float)
                bb = np.asarray(b, dtype=float)
            except (TypeError, ValueError):
                return a == b
            if aa.shape != bb.shape:
                return False
            return bool(np.allclose(aa, bb, atol=self.float_atol, rtol=self.float_rtol))
        return a == b

    def _weights_equal(self, a: Any, b: Any) -> bool:
        """Compare pinned tdscan weights shape-insensitively.

        Stored weights keep their full ``(L, R, 1, Cin, Cout)`` shape, while a
        config usually pins the squeezed/rounded form printed in the log. Both
        flatten to the same element order, so we compare the flattened arrays
        with a tolerance that tolerates the printed rounding.
        """
        try:
            aa = np.asarray(a, dtype=float).ravel()
            bb = np.asarray(b, dtype=float).ravel()
        except (TypeError, ValueError):
            return a == b
        if aa.shape != bb.shape:
            return False
        return bool(np.allclose(aa, bb, atol=self._weight_match_atol, rtol=0.0))

    def _match_chain(self, chain: ConfigType, ref: ConfigType) -> bool:
        if len(chain) != len(ref):
            return False
        for (st, p), (rst, rp) in zip(chain, ref):
            if str(st).lower() != str(rst).lower():
                return False
            p = dict(p)
            rp = dict(rp)
            # Drop descriptive keys from the stored chain unless the reference
            # pins them, so an under-specified ref can't accidentally match a
            # more specific chain (e.g. a float config matching a quantized one).
            for k in self._IGNORED_MATCH_KEYS:
                if k not in rp:
                    p.pop(k, None)
            if set(p.keys()) != set(rp.keys()):
                return False
            for k, v in rp.items():
                if k in self._WEIGHT_MATCH_KEYS:
                    ok = self._weights_equal(p[k], v)
                else:
                    ok = self._value_equal(p[k], v)
                if not ok:
                    return False
        return True

    @staticmethod
    def pinned_uuid(config: ConfigType) -> Optional[str]:
        """The run a config is pinned to: a ``"uuid"`` parameter in any of its stages (a prefix of at least 8 characters is enough), else ``None``.

        Chains do not tell runs apart (the CNNs of one study all end in the same threshold stage); the UUID of a stats file does. A pinned config
        is looked up by it alone, the other parameters are only there for the legend.
        """
        for _stage, params in config:
            if isinstance(params, dict) and params.get("uuid"):
                return str(params["uuid"])
        return None

    def get_results(self, to_find_config: ConfigType) -> Optional[Dict[str, Any]]:
        """What is known about the statistics file of a config (a dict: its path, chain, event counts, ...), or ``None`` when no file holds that chain.

        A config pinned by a ``"uuid"`` is looked up by it alone (at least 8 characters; ``ValueError`` when several files match). Otherwise the first file whose
        chain matches is used, with a warning when other files match too.
        """
        result_config = None
        matching_files: List[str] = []
        pinned = self.pinned_uuid(to_find_config)
        if pinned is not None:
            if len(pinned) < 8:
                raise ValueError(f"uuid {pinned!r}: give at least 8 characters.")
            for filename, result in self.all_results:
                if str(result.get("uuid", "")).startswith(pinned):
                    matching_files.append(filename)
                    if result_config is None:
                        result_config = dict(result)
                        result_config["trigger_chain"] = [(str(s), dict(p)) for s, p in result["trigger_chain"]]
                        result_config["_filename"] = filename
            if len(matching_files) > 1:
                raise ValueError(f"uuid {pinned!r} matches {len(matching_files)} stats files ({matching_files}): give more characters.")
            return result_config
        for filename, result in self.all_results:
            trigger_chain = result.get("trigger_chain") or result.get("trigger_chain", [])
            if trigger_chain is None:
                continue

            # normalize chain elements (lists -> tuples can happen with JSON)
            chain_norm: ConfigType = [(str(s), dict(p)) for s, p in trigger_chain]

            if self._match_chain(chain_norm, to_find_config):
                matching_files.append(filename)
                if result_config is None:     # first match wins ...
                    result_config = dict(result)  # shallow copy
                    result_config["trigger_chain"] = chain_norm
                    result_config["_filename"] = filename

        if result_config is None:
            return None
        if len(matching_files) > 1:
            # ... but never silently: the other files are shadowed.
            self._warn_once(
                "multi-match:" + "|".join(matching_files),
                f"Config matches {len(matching_files)} stats files; using "
                f"'{matching_files[0]}' and ignoring {matching_files[1:]}. "
                "Pin more parameters in the config (e.g. 'id') to disambiguate.")

        return result_config

    def _is_base_config(
        self,
        chain: Optional[ConfigType] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if result is self.base_config_result:
            return True
        if result is None and chain is not None and self.pinned_uuid(chain) is not None:
            return str(self.base_config_result.get("uuid", "")).startswith(self.pinned_uuid(chain))
        if result is not None:
            chain = result.get("trigger_chain")
        if not chain:
            return False

        chain_norm: ConfigType = []
        for stage, params in chain:
            chain_norm.append((str(stage), self._as_mapping(params) or {}))
        return self._match_chain(chain_norm, self.base_reference_config)

    def _format_counts_line(self) -> str:
        """Return a short 'Gamma events: X | NSB events: Y' string based on base config metadata."""
        def _fmt(v: Any) -> str:
            if v is None:
                return "NA"
            try:
                iv = int(v)
                return f"{iv:,}"
            except Exception:
                try:
                    return f"{float(v):g}"
                except Exception:
                    return str(v)

        g = self.base_config_result.get(f"num_events_{self._report_kind}")
        n = self.base_config_result.get("num_events_nsb")
        return f"{self._report_kind.capitalize()} events: {_fmt(g)} | NSB events: {_fmt(n)}"

    def _as_mapping(self, value: Any) -> Optional[Dict[str, Any]]:
        if value is None:
            return None
        if isinstance(value, dict):
            return dict(value)
        if isinstance(value, (str, bytes)):
            return None
        if hasattr(value, "items"):
            try:
                return {str(k): v for k, v in value.items()}
            except Exception:
                pass
        try:
            return dict(value)
        except Exception:
            return None

    @staticmethod
    def _format_label_value(value: Any, precision: int = 6) -> str:
        if value is None:
            return "None"
        try:
            return f"{float(value):.{precision}g}"
        except Exception:
            return str(value)

    @staticmethod
    def _format_hash_short(value: Any) -> Optional[str]:
        if value is None:
            return None
        value_str = str(value)
        if not value_str:
            return None
        if len(value_str) <= 6:
            return value_str
        return f"{value_str[:2]}{value_str[-2:]}"

    def _format_quantize_step_label(self, quantize_step: Any) -> str:
        qmap = self._as_mapping(quantize_step)
        if not qmap:
            return ""

        order = [
            ("input", "i"),
            ("ring_weights", "w"),
            ("convolution_accumulator", "c"),
            ("convolution_rescale_shift", "cs"),
            ("temporal_accumulator", "t"),
            ("temporal_rescale_shift", "ts"),
            ("shift_value", "v"),
            ("output", "o"),
        ]
        parts = []
        seen = set()

        for key, short in order:
            value = qmap.get(key)
            if value is None:
                continue
            parts.append(f"{short}={value}")
            seen.add(key)

        for key, value in qmap.items():
            if key in seen or value is None:
                continue
            parts.append(f"{key}={value}")

        if not parts:
            return ""
        return f" q({','.join(parts)})"

    # ----------------------------
    # HDF5 streaming helpers
    # ----------------------------

    def _is_h5(self, result: Dict[str, Any]) -> bool:
        return result.get("_format") == "h5"

    def _apply_fold_override(self, fold: Any = _FOLD_UNSET) -> None:
        """Switch the active fold for the NEXT data read.

        ``fold=_FOLD_UNSET`` (default) resets to the constructor's fold. An
        explicit value (including ``None`` = aggregate every fold) overrides it.
        Every cache keyed only by file path (``_score_rate_cache``,
        ``_score_threshold_cache``, ``_roc_auc_cache``) is invalidated when the
        fold actually changes, since those caches were built assuming one fold
        per file for the plotter's lifetime -- comparing several conditions
        (e.g. low/medium/high NSB) stored as folds of the SAME file breaks that
        assumption, so a fold switch must not reuse a stale cached value.
        """
        resolved = self._default_fold if fold is _FOLD_UNSET else fold
        if resolved == self._fold_filter:
            return
        self._fold_filter = resolved
        self._score_rate_cache.clear()
        self._score_threshold_cache.clear()
        self._roc_auc_cache.clear()

    def _kind_code(self, kind: str) -> int:
        """Particle code of a kind name (``"gamma"``, ``"nsb"``, ``"proton"``, ``"muon"``)."""
        name = _as_str(kind)
        if name not in PARTICLE_CODES:
            raise ValueError(f"kind must be one of {tuple(PARTICLE_CODES)}, got {kind!r}")
        return PARTICLE_CODES[name]

    def _view(self, result: Dict[str, Any], kind: Optional[str], columns: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """The rows of the selected fold (every fold if none is selected) for one event type, as aligned arrays.

        Keys: the requested event columns, ``particle``, ``event`` and, per chain, ``score`` or ``decision``, ``triggered``
        (decision at the stored threshold) and the extra per-stage columns of a cascade. ``kind=None`` keeps every type.
        """
        if not self._is_h5(result):
            raise ValueError("_view called on non-h5 result.")
        sf = self._stats(result["_path"])
        wanted = None if columns is None else sorted(set(columns) | {"particle"})
        wanted = None if wanted is None else [c for c in wanted if c in sf.event_columns]
        view = sf.fold(self._fold_filter, wanted) if self._fold_filter is not None else sf.all_folds(wanted)
        if kind is None:
            return view
        mask = view["particle"] == self._kind_code(kind)
        return {k: v[mask] for k, v in view.items()}

    def _score_trigger_threshold_mask(self, result: Dict[str, Any], view: Dict[str, np.ndarray], threshold: Optional[float]) -> np.ndarray:
        """Decision of a view: its score against ``threshold`` (default the stored one), or the stored decision."""
        if "score" in view:
            thr = threshold if threshold is not None else result.get("reference_threshold")
            if thr is None:
                raise ValueError("no threshold: the file stores none, give one")
            return self._score_trigger_mask(view["score"], float(thr), comparison=result.get("threshold_comparison", "gt"))
        return view["decision"].astype(bool)

    def _collect_metric_values(
        self,
        result: Dict[str, Any],
        metric: str,
        kind: str,
        drop_gated_out: bool = False,
    ) -> np.ndarray:
        """The values of ``metric`` (an event column, or ``"score"``) for one event type of the selected fold.

        An event column keeps its finite values. The scores are ALL kept, as ``StatsFile`` and the thresholds of ``metrics`` count them: a NaN score never
        fires and stays in the denominator of a rate, +inf always fires, and the events an upstream trigger did not fire on (aligned statistics) carry
        ``GATED_OUT_SCORE``, never fire and are part of every rate and threshold. Count them with :func:`~triggerkit.Statistics.metrics.fires` /
        :func:`~triggerkit.Statistics.metrics.count_fired`, never with a plain comparison or a search in the sorted scores (a NaN sorts last, above
        every threshold). ``drop_gated_out=True`` keeps only the finite scores above ``GATED_OUT_SCORE``, for a histogram of the scores (they would
        otherwise be one huge bin at the left).
        """
        view = self._view(result, kind, None if metric == "score" else [metric])
        if metric not in view:
            raise KeyError(f"Metric '{metric}' not found in {result['_path']} (has {sorted(view)}).")
        x = np.asarray(view[metric]).reshape(-1)
        if metric == PRE_THRESHOLD_SCORE_DATASET:
            keep = (np.isfinite(x) & (x > GATED_OUT_SCORE)) if drop_gated_out else np.ones(x.shape, dtype=bool)
        else:
            keep = np.isfinite(x)
        return x[keep].astype(np.float32, copy=False)

    @classmethod
    def _pick_threshold_from_empirical_scores(
        cls,
        scores: np.ndarray,
        desired_fraction: float,
        comparison: Optional[str] = "gt",
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        return pick_threshold_from_scores(scores, desired_fraction, comparison)

    def _fold_stored_rate_hz(self, result: Dict[str, Any]) -> Optional[float]:
        """NSB rate of the currently selected fold at the stored threshold (or the stored decision), or None."""
        if self._fold_filter is None or not self._is_h5(result):
            return None
        key = (result["_path"], str(self._fold_filter))
        if key in self._fold_rate_cache:
            return self._fold_rate_cache[key]
        sf = self._stats(result["_path"])
        rate = None
        if self._fold_filter in sf.fold_names and (sf.reference_threshold is not None or not sf.has_score):
            rate = float(sf.nsb_rate_hz(self._fold_filter)[0])
        self._fold_rate_cache[key] = rate
        return rate

    def _get_result_trigger_rate_hz(self, result: Dict[str, Any]) -> float:
        fold_rate = self._fold_stored_rate_hz(result)
        if fold_rate is not None:
            return fold_rate
        if result.get("trigger_rate") is not None:
            rate = result["trigger_rate"]
            if isinstance(rate, tuple):
                return float(rate[0])
            return float(rate)

        if result.get("has_pre_threshold_score", False) and result.get("reference_threshold") is not None:
            comparison = result.get("threshold_comparison", "gt")
            cache_key = (result["_path"], float(result["reference_threshold"]), comparison)
            if cache_key in self._score_rate_cache:
                return float(self._score_rate_cache[cache_key])

            nsb_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
            if nsb_scores.size == 0:
                return 0.0
            rate = float(
                np.count_nonzero(
                    self._score_trigger_mask(
                        nsb_scores,
                        float(result["reference_threshold"]),
                        comparison=comparison,
                    )
                )
                / nsb_scores.size
                / float(self._nsb_window_sec(result))
            )
            self._score_rate_cache[cache_key] = rate
            return rate

        nsb_trig = result.get("nsb_trig", -1)
        n_nsb = result.get("num_events_nsb", 0)
        ws = self._nsb_window_sec(result)
        if nsb_trig >= 0 and n_nsb > 0 and ws > 0:
            return float(nsb_trig) / float(n_nsb) / float(ws)
        return float("nan")

    def _resolve_trigger_strategy(
        self,
        result: Dict[str, Any],
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        if target_rate_hz is not None and score_threshold is not None:
            raise ValueError("Use either target_rate_hz or score_threshold, not both.")

        if score_threshold is not None:
            threshold = float(score_threshold)
            comparison = result.get("threshold_comparison", "gt")
            cache_key = (result["_path"], threshold, comparison)
            if cache_key in self._score_rate_cache:
                rate_hz = self._score_rate_cache[cache_key]
            else:
                if not result.get("has_pre_threshold_score", False):
                    self._warn_once(
                        f"missing-score-threshold:{result['_path']}",
                        f"{os.path.basename(result['_path'])} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset; falling back to stored trigger decisions.",
                    )
                    return {
                        "mode": "stored",
                        "score_threshold": None,
                        "trigger_rate_hz": self._get_result_trigger_rate_hz(result),
                        "reference_threshold": result.get("reference_threshold"),
                    }
                nsb_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
                if nsb_scores.size == 0:
                    rate_hz = 0.0
                else:
                    rate_hz = float(
                        np.count_nonzero(
                            self._score_trigger_mask(
                                nsb_scores,
                                threshold,
                                comparison=comparison,
                            )
                        )
                        / nsb_scores.size
                        / self._nsb_window_sec(result)
                    )
                self._score_rate_cache[cache_key] = rate_hz
            return {
                "mode": "score",
                "score_threshold": threshold,
                "trigger_rate_hz": rate_hz,
                "reference_threshold": threshold,
            }

        if target_rate_hz is not None:
            desired_rate = float(target_rate_hz)
            comparison = result.get("threshold_comparison", "gt")
            cache_key = (result["_path"], desired_rate, comparison)
            cached = self._score_threshold_cache.get(cache_key)
            if cached is not None:
                return dict(cached)

            if not result.get("has_pre_threshold_score", False):
                self._warn_once(
                    f"missing-score-rate:{result['_path']}",
                    f"{os.path.basename(result['_path'])} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset; falling back to stored trigger decisions.",
                )
                return {
                    "mode": "stored",
                    "score_threshold": None,
                    "trigger_rate_hz": self._get_result_trigger_rate_hz(result),
                    "reference_threshold": result.get("reference_threshold"),
                }

            nsb_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
            if nsb_scores.size == 0:
                resolved = {
                    "mode": "score",
                    "score_threshold": None,
                    "trigger_rate_hz": 0.0,
                    "reference_threshold": None,
                    "target_rate_hz": desired_rate,
                    "selection_mode": None,
                }
            else:
                desired_fraction = float(np.clip(desired_rate * self._nsb_window_sec(result), 0.0, 1.0))
                threshold, predicted_fraction, selection_mode = self._pick_threshold_from_empirical_scores(
                    nsb_scores,
                    desired_fraction=desired_fraction,
                    comparison=comparison,
                )
                rate_hz = 0.0 if predicted_fraction is None else float(predicted_fraction / self._nsb_window_sec(result))
                resolved = {
                    "mode": "score",
                    "score_threshold": threshold,
                    "trigger_rate_hz": rate_hz,
                    "reference_threshold": threshold,
                    "target_rate_hz": desired_rate,
                    "selection_mode": selection_mode,
                }

            self._score_threshold_cache[cache_key] = dict(resolved)
            return resolved

        return {
            "mode": "score" if result.get("has_pre_threshold_score", False) and result.get("reference_threshold") is not None else "stored",
            "score_threshold": result.get("reference_threshold") if result.get("has_pre_threshold_score", False) else None,
            "trigger_rate_hz": self._get_result_trigger_rate_hz(result),
            "reference_threshold": result.get("reference_threshold"),
        }

    def _get_default_range(self, result: Dict[str, Any], metric: str, kind: str) -> Tuple[float, float]:
        metric = self._normalize_metric_name(metric)

        # Use stored ranges when available (best for streaming)
        if metric == "n_pe" and kind == "gamma":
            lo = float(result.get("gamma_n_pe_min", 1.0))
            hi = float(result.get("gamma_n_pe_max", 1e3))
            # guard
            if not np.isfinite(lo) or lo <= 0:
                lo = 1.0
            if not np.isfinite(hi) or hi <= lo:
                hi = max(lo * 10.0, 100.0)
            return lo, hi

        # If no attrs, pick a safe range
        if metric == "n_pe":
            return 1.0, 2000.0
        if metric == "energy":
            return 0.005, 50.0
        return 1.0, 1000.0

    def _make_log_bins(self, lo: float, hi: float, nbins: int) -> np.ndarray:
        eps = 1e-3
        lo = max(float(lo), eps)
        hi = float(hi)
        if hi <= lo:
            hi = lo * 10.0
        return np.logspace(np.log10(lo), np.log10(hi + eps), nbins)

    def _histogram_stream(
        self,
        result: Dict[str, Any],
        metric: str,
        kind: str,
        bins: np.ndarray,
        score_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns ``(hist_all, hist_triggered)`` of ``metric`` over the events of one type of the selected fold."""
        view = self._view(result, kind, [metric])
        if metric not in view:
            raise KeyError(f"Metric '{metric}' not found in {result['_path']} (has {sorted(view)}).")
        x = np.asarray(view[metric]).reshape(-1)
        trig = self._score_trigger_threshold_mask(result, view, score_threshold)
        inside = (x >= bins[0]) & (x <= bins[-1])
        x, trig = x[inside], trig[inside]
        hist_all = np.histogram(x, bins=bins)[0].astype(np.int64)
        hist_trig = np.histogram(x[trig], bins=bins)[0].astype(np.int64) if np.any(trig) else np.zeros(len(bins) - 1, dtype=np.int64)
        return hist_all, hist_trig

    def _histogram2d_stream(
        self,
        result: Dict[str, Any],
        x_metric: str,
        y_metric: str,
        kind: str,
        x_bins: np.ndarray,
        y_bins: np.ndarray,
    ) -> np.ndarray:
        """Returns the 2D histogram (shape ``len(x_bins)-1, len(y_bins)-1``) of two event columns for one type."""
        view = self._view(result, kind, [x_metric, y_metric])
        for metric in (x_metric, y_metric):
            if metric not in view:
                raise KeyError(f"Metric '{metric}' not found in {result['_path']} (has {sorted(view)}).")
        x = np.asarray(view[x_metric]).reshape(-1)
        y = np.asarray(view[y_metric]).reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y) & (x >= x_bins[0]) & (x <= x_bins[-1]) & (y >= y_bins[0]) & (y <= y_bins[-1])
        if not keep.any():
            return np.zeros((len(x_bins) - 1, len(y_bins) - 1), dtype=np.int64)
        return np.histogram2d(x[keep], y[keep], bins=[x_bins, y_bins])[0].astype(np.int64)

    # ----------------------------
    # Original computations (now H5-aware)
    # ----------------------------

    def compute_efficiency_ratio(
        self,
        to_compare_result: Dict[str, Any],
        base_target_rate_hz: Optional[float] = None,
        base_score_threshold: Optional[float] = None,
        compare_target_rate_hz: Optional[float] = None,
        compare_score_threshold: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        # streaming path (HDF5)
        """Efficiency of a chain divided by the efficiency of the reference chain, per bin of the current metric (``n_pe`` or ``energy``, logarithmic bins), with errors:
        the dict of :func:`compute_ratio_with_errors`. ``to_compare_result`` is what :meth:`get_results` returns; the ``base_*`` arguments choose the threshold of the
        reference chain, the ``compare_*`` ones the threshold of the other.
        """
        if self.x_range is None:
            lo, hi = self._get_default_range(self.base_config_result, self.metrics, kind=self._report_kind)
        else:
            lo, hi = self.x_range
        bins = self._make_log_bins(lo, hi, self.nbins)

        base_model = self._compute_efficiency_absolute_stats(
            self.base_config_result,
            binning=bins,
            target_rate_hz=base_target_rate_hz,
            score_threshold=base_score_threshold,
        )
        cmp_model = self._compute_efficiency_absolute_stats(
            to_compare_result,
            binning=bins,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        return compute_ratio_with_errors(base_model, cmp_model)

    def _efficiency_from_counts(self, all_h: np.ndarray, trig_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        efficiency = []
        err_low = []
        err_high = []

        for total, passed in zip(all_h, trig_h):
            eff, low, high = wilson(int(passed), int(total), level=self.wilson_level)
            efficiency.append(eff)
            err_low.append(low)
            err_high.append(high)

        efficiency = np.asarray(efficiency, dtype=np.float64)
        err_low = np.asarray(err_low, dtype=np.float64)
        err_high = np.asarray(err_high, dtype=np.float64)

        # a bin with no event has no efficiency: NaN (not drawn), not a measured 0 +- 0 (the rule of StatsFile.efficiency)
        err_low = np.clip(err_low, 0.0, None)
        err_high = np.clip(err_high, 0.0, None)
        eff_err = np.vstack([err_low, err_high])
        return efficiency, eff_err

    def _compute_efficiency_absolute_hist(
        self,
        to_compare_result: Dict[str, Any],
        binning: Optional[np.ndarray] = None,
        score_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if binning is None:
            if self.x_range is None:
                lo, hi = self._get_default_range(to_compare_result, self.metrics, kind=self._report_kind)
            else:
                lo, hi = self.x_range
            binning = self._make_log_bins(lo, hi, self.nbins)

        all_h, trig_h = self._histogram_stream(
            to_compare_result,
            self.metrics,
            kind=self._report_kind,
            bins=binning,
            score_threshold=score_threshold,
        )
        return binning, all_h, trig_h

    def _compute_efficiency_absolute_stats(
        self,
        to_compare_result: Dict[str, Any],
        binning: Optional[np.ndarray] = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        trigger_strategy = self._resolve_trigger_strategy(
            to_compare_result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
        )
        binning, all_h, trig_h = self._compute_efficiency_absolute_hist(
            to_compare_result,
            binning=binning,
            score_threshold=trigger_strategy.get("score_threshold"),
        )
        efficiency, eff_err = self._efficiency_from_counts(all_h, trig_h)
        return {
            "bin_centers": np.sqrt(binning[:-1] * binning[1:]),
            "binning": binning,
            "efficiency": efficiency,
            "err_low": eff_err[0],
            "err_high": eff_err[1],
            "all_h": all_h,
            "trig_h": trig_h,
            "trigger_strategy": trigger_strategy,
        }

    def compute_efficiency_absolute(
        self,
        to_compare_result: Dict[str, Any],
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Efficiency of a chain per bin of the current metric: ``(bin centres, efficiency, errors)``, the errors as ``(2, n)`` = lower and upper Wilson errors.
        ``to_compare_result`` is what :meth:`get_results` returns. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring).
        """
        stats = self._compute_efficiency_absolute_stats(
            to_compare_result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
        )
        eff_err = np.vstack([stats["err_low"], stats["err_high"]])
        return stats["bin_centers"], stats["efficiency"], eff_err

    # ----------------------------
    # Trigger-rate / NSB helpers
    # ----------------------------

    def compute_ratio_nsb_gamma(self, n_event_NSB: int, n_event_gamma: int, window_size_ns: float = 75e-9) -> float:
        # legacy heuristic
        """Old heuristic, kept for scripts that call it: the ratio of a "gamma time" (0.5 s per gamma event) to the NSB time simulated (``n_event_NSB`` windows of
        ``window_size_ns``, which is in SECONDS despite its name).
        """
        time_simulated_nsb = n_event_NSB * window_size_ns
        time_simulated_gamma = n_event_gamma * 0.5
        if time_simulated_nsb == 0:
            return 0.0
        return time_simulated_gamma / time_simulated_nsb

    def retrieve_nsb_trigged_from_trigger_rate(self, trigger_rate_hz: Union[float, Tuple[float, float]], num_events: int, ws: float = 75e-9) -> float:
        """The number of NSB windows that fire for a rate: ``trigger_rate_hz x ws x num_events`` (``ws``: the duration of a window, in seconds)."""
        if isinstance(trigger_rate_hz, tuple):
            trigger_rate_hz = trigger_rate_hz[0]
        return float(trigger_rate_hz) * float(ws) * float(num_events)

    def get_nsb_trigger_rate_hz(
        self,
        to_compare_config: Optional[ConfigType] = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ) -> float:
        """
        Returns the NSB trigger rate (Hz) for a config.
        Uses stored attribute trigger_rate_hz if present; otherwise derives it from nsb_trig/num_events_nsb.
        """
        if to_compare_config is None:
            r = self.base_config_result
        else:
            r = self.get_results(to_compare_config)
            if r is None:
                return float("nan")
        strategy = self._resolve_trigger_strategy(
            r,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
        )
        return float(strategy.get("trigger_rate_hz", float("nan")))

    # ----------------------------
    # Plot interface (kept similar)
    # ----------------------------

    # ----------------------------
    # Generic plot API: init_plot / add_plot / showPlot(plot_type=...)
    # ----------------------------

    def init_plot(self, **kwargs) -> "StatPlotter":
        """
        Generic init that stores plot options (but does not render anything yet).

        Typical usage::

            plotter.init_plot(title="My plot", metrics="energy", x_range=(0.2, 50), y_range=(0, 1), bins=50)
            plotter.add_plot(cfg1)
            plotter.add_plot(cfg2)
            plotter.showPlot(plot_type="absolute")
            # ... or ... plotter.showPlot(plot_type="effective_area")
            # ... or ... plotter.showPlot(plot_type="effective_area_counts")

        Parameters are stored and later filtered depending on plot_type.
        Unknown keys are ignored for a given plot_type.
        """
        # Keep a copy so caller dict mutations don't affect us
        self._plot_init_kwargs = dict(kwargs)
        self._queued_plots = []
        self._queued_plot_colors = {}
        return self

    def add_plot(self, to_compare_config: ConfigType, label: Optional[str] = None,
                 fold: Any = _FOLD_UNSET, **kwargs) -> "StatPlotter":
        """
        Queue a configuration to be plotted.

        ``fold`` optionally overrides the plotter's default fold (set in the
        constructor) for THIS one queued entry -- e.g. to plot the same chain
        config under several NSB conditions (each stored as a fold of the same
        file) as separate series in the same figure: ``add_plot(cfg,
        label="TDSCAN (low)", fold="low")``.

        Any extra kwargs are stored and passed to the underlying addPlotXXX method
        when you call showPlot(plot_type=...).

        Examples::

            plotter.add_plot(cfg, label="threshold 300")
            plotter.add_plot(cfg, mul_trig_rate=1000.0)  # for ratio plots
            plotter.add_plot(cfg)  # for effective-area or count plots
        """
        config_key = self._config_color_key(to_compare_config)
        if config_key not in self._queued_plot_colors:
            self._queued_plot_colors[config_key] = self._color_for_palette_index(len(self._queued_plot_colors))
        self._queued_plots.append(
            {"config": to_compare_config, "label": label, "fold": fold, "kwargs": dict(kwargs)})
        return self

    def _normalize_plot_type(self, plot_type: str) -> str:
        pt = (plot_type or "").strip().lower()
        aliases = {
            # absolute efficiency
            "abs": "absolute",
            "absolute_efficiency": "absolute",
            "absoluteefficiency": "absolute",
            "absolute": "absolute",
            # ratio efficiency
            "rel": "ratio",
            "relative": "ratio",
            "ratio": "ratio",
            "efficiency_ratio": "ratio",
            # effective area
            "aeff": "effective_area",
            "effectivearea": "effective_area",
            "effective_area": "effective_area",
            "effective-area": "effective_area",
            "aeff_counts": "effective_area_counts",
            "effective_area_counts": "effective_area_counts",
            "effective-area-counts": "effective_area_counts",
            "effectiveareacounts": "effective_area_counts",
            # trigger rate scan
            "trigger_rate_vs_threshold": "trigger_rate_vs_threshold",
            "trigger-rate-vs-threshold": "trigger_rate_vs_threshold",
            "trigger_rate_scan": "trigger_rate_vs_threshold",
            "rate_vs_threshold": "trigger_rate_vs_threshold",
            "threshold_scan": "trigger_rate_vs_threshold",
            # trigger rate scan, per-curve normalized threshold axis
            "trigger_rate_vs_threshold_normalized": "trigger_rate_vs_threshold_normalized",
            "trigger-rate-vs-threshold-normalized": "trigger_rate_vs_threshold_normalized",
            "rate_vs_threshold_normalized": "trigger_rate_vs_threshold_normalized",
            "threshold_scan_normalized": "trigger_rate_vs_threshold_normalized",
            "normalized_threshold_scan": "trigger_rate_vs_threshold_normalized",
            # gamma-efficiency vs rate tradeoff
            "efficiency_vs_trigger_rate": "efficiency_vs_trigger_rate",
            "efficiency-vs-trigger-rate": "efficiency_vs_trigger_rate",
            "efficiency_vs_rate": "efficiency_vs_trigger_rate",
            "performance_vs_rate": "efficiency_vs_trigger_rate",
            "tradeoff": "efficiency_vs_trigger_rate",
        }
        return aliases.get(pt, pt)

    def _render_queued_plot(self, plot_type: str, **overrides) -> None:
        """Render the queued configs as the requested plot_type."""
        pt = self._normalize_plot_type(plot_type)

        # Merge stored init kwargs with per-call overrides (overrides win)
        init_kwargs = dict(getattr(self, "_plot_init_kwargs", {}) or {})
        init_kwargs.update(overrides or {})

        def pick(keys: Iterable[str]) -> Dict[str, Any]:
            return {k: init_kwargs[k] for k in keys if k in init_kwargs and init_kwargs[k] is not None}

        if pt == "absolute":
            # initPlotAbsolute uses 'bins' (not nbins)
            abs_kwargs = pick(["title", "metrics", "mode", "x_range", "y_range", "target_rate_hz", "score_threshold"])
            if "bins" in init_kwargs and init_kwargs["bins"] is not None:
                abs_kwargs["bins"] = int(init_kwargs["bins"])
            elif "nbins" in init_kwargs and init_kwargs["nbins"] is not None:
                abs_kwargs["bins"] = int(init_kwargs["nbins"])
            self.initPlotAbsolute(**abs_kwargs)
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotAbsolute(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    mul_trig_rate=float(kw.pop("mul_trig_rate", 1.0)),
                    target_rate_hz=kw.pop("target_rate_hz", None),
                    score_threshold=kw.pop("score_threshold", None),
                )

        elif pt == "ratio":
            # initPlotRatio uses 'nbins'
            ratio_kwargs = pick(["title", "metrics", "x_range", "y_range", "target_rate_hz", "score_threshold"])
            if "bins" in init_kwargs and init_kwargs["bins"] is not None:
                ratio_kwargs["nbins"] = int(init_kwargs["bins"])
            elif "nbins" in init_kwargs and init_kwargs["nbins"] is not None:
                ratio_kwargs["nbins"] = int(init_kwargs["nbins"])
            self.initPlotRatio(**ratio_kwargs)
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotRatio(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    mul_trig_rate=float(kw.pop("mul_trig_rate", 1.0)),
                    target_rate_hz=kw.pop("target_rate_hz", None),
                    score_threshold=kw.pop("score_threshold", None),
                )

        elif pt == "effective_area_counts":
            ea_counts_kwargs = pick([
                "title", "emin_tev", "emax_tev", "nbins", "show_expected_powerlaw",
                "expected_N", "expected_slope", "x_range", "y_range_counts",
                "target_rate_hz", "score_threshold",
            ])
            # allow 'bins' as alias for nbins in EA
            if "nbins" not in ea_counts_kwargs:
                if "bins" in init_kwargs and init_kwargs["bins"] is not None:
                    ea_counts_kwargs["nbins"] = int(init_kwargs["bins"])
            self.initPlotEffectiveAreaCounts(**ea_counts_kwargs)
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotEffectiveAreaCounts(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    target_rate_hz=kw.pop("target_rate_hz", None),
                    score_threshold=kw.pop("score_threshold", None),
                )

        elif pt == "effective_area":
            ea_kwargs = pick([
                "title", "emin_tev", "emax_tev", "nbins", "A_gen_m2", "use_base_thrown",
                "use_theoretical_thrown", "plot_errors", "expected_N", "expected_slope",
                "x_range", "y_range_aeff", "target_rate_hz", "score_threshold",
            ])
            if "nbins" not in ea_kwargs:
                if "bins" in init_kwargs and init_kwargs["bins"] is not None:
                    ea_kwargs["nbins"] = int(init_kwargs["bins"])
            self.initPlotEffectiveArea(**ea_kwargs)
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotEffectiveArea(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    A_gen_m2=kw.pop("A_gen_m2", None),
                    use_base_thrown=kw.pop("use_base_thrown", None),
                    use_theoretical_thrown=kw.pop("use_theoretical_thrown", None),
                    plot_errors=kw.pop("plot_errors", None),
                    target_rate_hz=kw.pop("target_rate_hz", None),
                    score_threshold=kw.pop("score_threshold", None),
                )

        elif pt == "trigger_rate_vs_threshold":
            rate_kwargs = pick(["title", "x_range", "y_range"])
            self.initPlotTriggerRateVsThreshold(**rate_kwargs)
            drawn_target_rates: set = set()
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                item_target_rate_hz = kw.pop("target_rate_hz", init_kwargs.get("target_rate_hz"))
                item_max_points = kw.pop("max_points", init_kwargs.get("max_points", 20_000))
                target_key = None if item_target_rate_hz is None else float(item_target_rate_hz)
                draw_target_rate_line = target_key is not None and target_key not in drawn_target_rates
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotTriggerRateVsThreshold(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    target_rate_hz=item_target_rate_hz,
                    max_points=item_max_points,
                    draw_target_rate_line=draw_target_rate_line,
                )
                if target_key is not None:
                    drawn_target_rates.add(target_key)

        elif pt == "trigger_rate_vs_threshold_normalized":
            rate_norm_kwargs = pick(["title", "x_range", "y_range"])
            self.initPlotTriggerRateVsThresholdNormalized(**rate_norm_kwargs)
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                item_max_points = kw.pop("max_points", init_kwargs.get("max_points", 20_000))
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotTriggerRateVsThresholdNormalized(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    target_rate_hz=kw.pop("target_rate_hz", init_kwargs.get("target_rate_hz")),
                    max_points=item_max_points,
                )

        elif pt == "efficiency_vs_trigger_rate":
            eff_rate_kwargs = pick(["title", "x_range", "y_range", "target_rate_hz", "max_points"])
            eff_rate_kwargs["metric"] = self._normalize_metric_name(init_kwargs.get("metrics", "energy"))
            if "metric_bins" in init_kwargs:
                eff_rate_kwargs["metric_bins"] = init_kwargs.get("metric_bins")
            self.initPlotEfficiencyVsTriggerRate(**eff_rate_kwargs)
            drawn_target_rates: set = set()
            for item in getattr(self, "_queued_plots", []):
                kw = dict(item.get("kwargs") or {})
                item_target_rate_hz = kw.pop("target_rate_hz", init_kwargs.get("target_rate_hz"))
                item_max_points = kw.pop("max_points", init_kwargs.get("max_points", 4_000))
                item_metric = self._normalize_metric_name(kw.pop("metrics", init_kwargs.get("metrics", "energy")))
                item_metric_bins = kw.pop("metric_bins", init_kwargs.get("metric_bins"))
                target_key = None if item_target_rate_hz is None else float(item_target_rate_hz)
                draw_target_rate_line = target_key is not None and target_key not in drawn_target_rates
                self._apply_fold_override(item.get("fold", _FOLD_UNSET))
                self.addPlotEfficiencyVsTriggerRate(
                    to_compare_config=item["config"],
                    label=item.get("label"),
                    metric=item_metric,
                    metric_bins=item_metric_bins,
                    target_rate_hz=item_target_rate_hz,
                    max_points=item_max_points,
                    draw_target_rate_line=draw_target_rate_line,
                )
                if target_key is not None:
                    drawn_target_rates.add(target_key)

        else:
            raise ValueError(
                f"Unknown plot_type='{plot_type}'. Supported: 'absolute', 'ratio', 'effective_area', 'effective_area_counts', 'trigger_rate_vs_threshold', 'efficiency_vs_trigger_rate'."
            )

    # Convenience alias (snake_case):
    def show_plot(self, *args, **kwargs):
        """Alias of :meth:`showPlot`."""
        return self.showPlot(*args, **kwargs)

    def showTriggerRateVsThreshold(
        self,
        filename: Optional[str] = None,
        show: bool = True,
        location: str = "outside bottom",
        **plot_kwargs,
    ):
        """:meth:`showPlot` with ``plot_type="trigger_rate_vs_threshold"``: the NSB rate against the threshold, for the chains queued with :meth:`add_plot`."""
        return self.showPlot(
            filename=filename,
            show=show,
            location=location,
            plot_type="trigger_rate_vs_threshold",
            **plot_kwargs,
        )

    def show_trigger_rate_vs_threshold(self, *args, **kwargs):
        """Alias of :meth:`showTriggerRateVsThreshold`."""
        return self.showTriggerRateVsThreshold(*args, **kwargs)

    def showEfficiencyVsTriggerRate(
        self,
        filename: Optional[str] = None,
        show: bool = True,
        location: str = "best",
        **plot_kwargs,
    ):
        """:meth:`showPlot` with ``plot_type="efficiency_vs_trigger_rate"``: the gamma efficiency against the NSB rate, for the chains queued with :meth:`add_plot`."""
        return self.showPlot(
            filename=filename,
            show=show,
            location=location,
            plot_type="efficiency_vs_trigger_rate",
            **plot_kwargs,
        )

    def show_efficiency_vs_trigger_rate(self, *args, **kwargs):
        """Alias of :meth:`showEfficiencyVsTriggerRate`."""
        return self.showEfficiencyVsTriggerRate(*args, **kwargs)

    def _report_config_label(self, config: ConfigType, index: Optional[int] = None) -> str:
        label = self._generate_config_label_text(
            config,
            threshold_override=None,
            include_threshold=True,
        )
        if label:
            return label
        if index is not None:
            return f"config {index + 1}"
        return "config"

    def _report_config_slug(self, config: ConfigType, index: int) -> str:
        result = self.get_results(config)
        if result is not None:
            filename = result.get("_filename")
            if filename:
                stem = os.path.splitext(os.path.basename(str(filename)))[0]
                if stem:
                    return f"{index + 1:02d}_{stem}"

        label = self._report_config_label(config, index=index).lower()
        slug = "".join(ch if ch.isalnum() else "_" for ch in label)
        slug = "_".join(part for part in slug.split("_") if part)
        if not slug:
            slug = f"config_{index + 1:02d}"
        return f"{index + 1:02d}_{slug[:96]}"

    def _report_config_short_name(self, config: ConfigType, index: int) -> str:
        prefix = f"C{index + 1}"
        for stage_type, raw_params in config:
            params = self._as_mapping(raw_params) or {}
            st = str(stage_type).lower()
            if st == "digital_sum":
                mode = params.get("mode", "")
                return f"{prefix} DS {mode}".strip()
            if st == "tdscan":
                tdscan_id = params.get("id")
                tdscan_id_short = self._format_hash_short(tdscan_id) or "td"
                qmap = self._as_mapping(params.get("quantize_step")) or {}
                conv_q = qmap.get("convolution_accumulator")
                temp_q = qmap.get("temporal_accumulator")
                kind = "TDmax" if params.get("neighbor_reduce") == "max" else "TD"      # TDSCAN-max: the max of each ring instead of its sum
                if conv_q is not None and temp_q is not None:
                    return f"{prefix} {kind} h{tdscan_id_short} [{conv_q}/{temp_q}]"
                return f"{prefix} {kind} h{tdscan_id_short}"
        return f"{prefix} Config"

    def _report_chain_lines(self, config: ConfigType) -> List[Tuple[str, str]]:
        """Readable per-stage summary of a config's chain for the report.

        Weights are read from the matched stored result (full precision) then
        squeezed/rounded for display, so the tdscan weights show up even when the
        config selected the file by id alone.
        """
        result = self.get_results(config)
        chain = (result.get("trigger_chain") if result else None) or config

        def fmt_num(v: Any) -> str:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return str(v)
            return str(int(fv)) if fv.is_integer() else f"{fv:g}"

        lines: List[Tuple[str, str]] = []
        for stage, raw in chain:
            params = self._as_mapping(raw) or {}
            st = str(stage).lower()
            if st == "tdscan":
                parts = [f"eps_xy={params.get('eps_xy')}", f"eps_t={params.get('eps_t')}"]
                if params.get("neighbor_reduce") == "max":
                    parts.append("neighbor_reduce=max")
                weights = params.get("ring_weights", params.get("kernel_weights"))
                if weights is not None:
                    try:
                        arr = np.round(np.squeeze(np.asarray(weights, dtype=float)), 4)
                        parts.append(f"weights={arr.tolist()}")
                    except (TypeError, ValueError):
                        pass
                qlabel = self._format_quantize_step_label(params.get("quantize_step")).strip()
                if qlabel:
                    parts.append(qlabel)
                if params.get("pad_value"):
                    parts.append(f"pad={fmt_num(params.get('pad_value'))}")
                if params.get("id"):
                    parts.append(f"id={self._format_hash_short(params.get('id'))}")
                lines.append(("tdscan", ", ".join(parts)))
            elif st == "score_quantizer":
                edges = params.get("edges") or []
                lines.append(("score_quantizer", "edges=[" + ", ".join(fmt_num(e) for e in edges) + "]"))
            elif st == "threshold":
                thr = params.get("threshold")
                bits = [fmt_num(thr) if thr is not None else "NA"]
                if params.get("comparison"):
                    bits.append(str(params.get("comparison")))
                if params.get("binary"):
                    bits.append("binary")
                lines.append(("threshold", " ".join(bits)))
            elif st == "shift":
                lines.append(("shift", f"value={fmt_num(params.get('value'))}"))
            elif st == "digital_sum":
                lines.append(("digital_sum", f"mode={params.get('mode')}"))
            else:
                kv = ", ".join(
                    f"{k}={v}" for k, v in params.items() if k not in self._IGNORED_MATCH_KEYS
                )
                lines.append((st, kv))
        return lines

    def _render_distribution_plot(self, metric, x_range, bins, title, full_path, show, kind="gamma"):
        """Render a histogram of all `kind` events for `metric` (trigger-independent).

        Uses the base config's stored events (the gamma sample is shared across
        configs), so this is the distribution of the whole dataset.
        """
        self._apply_fold_override()  # whole-dataset plot: reset to the default fold
        metric = self._normalize_metric_name(metric)
        try:
            values = self._collect_metric_values(self.base_config_result, metric, kind=kind)
        except KeyError:
            return False
        if values.size == 0:
            return False
        lo, hi = x_range
        edges = self._make_log_bins(lo, hi, int(bins))
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            plt.hist(values, bins=edges, color="#2E91E5", alpha=0.85,
                     edgecolor="white", linewidth=0.4)
            plt.xscale("log")
            plt.xlabel(self._metric_xlabel(metric))
            plt.ylabel("Number of events")
            plt.title(title)
            plt.minorticks_on()
            plt.grid(which="major", linestyle="-", linewidth=0.5, alpha=0.4)
            plt.grid(which="minor", linestyle=":", linewidth=0.5, alpha=0.2)
            plt.xlim(max(lo, 1e-3), hi)
            self._report_style_current_figure(title=title)
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _collect_event_columns(self, result, names, kind="gamma"):
        """Several event columns (or ``"score"``) together, row-aligned, for one event type of the selected fold.

        Unlike `_collect_metric_values`, no per-field finite filtering is applied, so derived quantities (e.g. impact distance from
        xcore/ycore/tel_pos) stay row-aligned. The caller is responsible for a joint finite mask.
        """
        view = self._view(result, kind, [n for n in names if n != "score"])
        out = {}
        for nm in names:
            if nm not in view:
                raise KeyError(nm)
            out[nm] = np.asarray(view[nm]).reshape(-1)
        return out

    def _gamma_impact_columns(self, result, with_energy=False):
        """Return aligned (impact_distance, score[, energy]) arrays for gamma events."""
        names = ["xcore", "ycore", "tel_pos_x", "tel_pos_y", PRE_THRESHOLD_SCORE_DATASET]
        if with_energy:
            names.append("energy")
        cols = self._collect_event_columns(result, names, kind="gamma")
        r = np.sqrt((cols["xcore"] - cols["tel_pos_x"]) ** 2 + (cols["ycore"] - cols["tel_pos_y"]) ** 2)
        score = cols[PRE_THRESHOLD_SCORE_DATASET]
        finite = np.isfinite(r) & np.isfinite(score)
        if with_energy:
            energy = cols["energy"]
            finite &= np.isfinite(energy)
            return r[finite], score[finite], energy[finite]
        return r[finite], score[finite]

    def _auto_impact_distance_range(self):
        try:
            r, _ = self._gamma_impact_columns(self.base_config_result)
        except (KeyError, OSError, ValueError):
            return (0.0, 500.0)
        if r.size == 0:
            return (0.0, 500.0)
        hi = float(np.percentile(r, 99.0))
        if not np.isfinite(hi) or hi <= 0:
            hi = float(np.max(r)) or 500.0
        return (0.0, hi)

    def _render_score_distribution(self, cfg, label, target_rate_hz, full_path, show, bins=200):
        result = self.get_results(cfg)
        if result is None or not result.get("has_pre_threshold_score", False):
            return False
        gamma = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma", drop_gated_out=True)
        nsb = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb", drop_gated_out=True)
        if gamma.size == 0 and nsb.size == 0:
            return False
        all_scores = np.concatenate([a for a in (gamma, nsb) if a.size > 0])
        lo, hi = float(np.min(all_scores)), float(np.max(all_scores))
        if np.isclose(lo, hi):
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        gh = np.histogram(gamma, bins=edges)[0] if gamma.size else np.zeros(bins)
        nh = np.histogram(nsb, bins=edges)[0] if nsb.size else np.zeros(bins)
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            plt.yscale("log")
            if gamma.size:
                plt.step(centers, gh, where="mid", label="Gamma", color="#1CA71C")
            if nsb.size:
                plt.step(centers, nh, where="mid", label="NSB", color="#FB0D0D")
            strat = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
            tau = strat.get("score_threshold")
            rate = float(strat.get("trigger_rate_hz", float("nan")))
            if tau is not None:
                plt.axvline(tau, color="black", linestyle="--",
                            label=f"threshold={tau:.6g}, rate={rate:.0f} Hz")
            roc = self._config_roc_auc(result)
            auc_txt = f"; AUC={roc * 100.0:.1f}%" if np.isfinite(roc) else ""
            plt.xlabel("Pre-threshold score")
            plt.ylabel("Events / bin")
            plt.title(f"Pre-threshold score distribution\n{label}; {self._rate_suffix(rate)}{auc_txt}")
            plt.grid(True, which="both", alpha=0.3)
            plt.legend(loc="best", fontsize=9)
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_roc_curves(self, plot_items, full_path, show):
        """Overlay the gamma-vs-NSB ROC curve of every config (area = ROC AUC)."""
        drew = False
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            for cfg, label, fold in plot_items:
                self._apply_fold_override(fold)
                result = self.get_results(cfg)
                if result is None or not result.get("has_pre_threshold_score", False):
                    continue
                gamma = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma")
                nsb = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
                if gamma.size == 0 or nsb.size == 0:
                    continue
                fpr, tpr = roc_curve(gamma, nsb)
                auc = self._config_roc_auc(result)
                auc_txt = f"; AUC={auc * 100.0:.1f}%" if np.isfinite(auc) else ""
                plt.plot(fpr, tpr, color=self._get_config_plot_color(cfg),
                         linestyle=self._get_fold_plot_linestyle(), label=f"{label}{auc_txt}")
                drew = True
            if not drew:
                plt.close("all")
                return False
            plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="random")
            plt.xlabel("NSB acceptance (false positive rate)")
            plt.ylabel("Gamma efficiency (true positive rate)")
            plt.xlim(0.0, 1.0)
            plt.ylim(0.0, 1.02)
            plt.grid(True, alpha=0.3)
            plt.title("ROC curve (gamma vs NSB, pre-threshold score)")
            plt.legend(loc="lower right", fontsize=9)
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_efficiency_vs_impact_distance(self, plot_items, target_rate_hz, r_range, bins, full_path, show):
        edges = np.linspace(r_range[0], r_range[1], int(bins) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        drew = False
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            for cfg, label, fold in plot_items:
                self._apply_fold_override(fold)
                result = self.get_results(cfg)
                if result is None or not result.get("has_pre_threshold_score", False):
                    continue
                strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
                tau = strategy.get("score_threshold")
                if tau is None:
                    continue
                try:
                    r, score = self._gamma_impact_columns(result)
                except (KeyError, OSError, ValueError):
                    continue
                if r.size == 0:
                    continue
                trig = self._score_trigger_mask(score, float(tau), comparison=result.get("threshold_comparison", "gt"))
                inr = (r >= edges[0]) & (r <= edges[-1])
                all_h = np.histogram(r[inr], bins=edges)[0]
                trig_h = np.histogram(r[inr & trig], bins=edges)[0]
                eff, eff_err = self._efficiency_from_counts(all_h, trig_h)
                curve_label = f"{label}; {self._rate_suffix(strategy.get('trigger_rate_hz', 0.0))}"
                plt.errorbar(centers, eff, yerr=eff_err, fmt="o", markersize=3, capsize=2,
                             linestyle=self._get_fold_plot_linestyle(),
                             color=self._get_config_plot_color(cfg), label=curve_label)
                drew = True
            if not drew:
                plt.close("all")
                return False
            plt.xlabel("Impact distance r [m]")
            plt.ylabel("Trigger efficiency")
            plt.ylim(0.0, 1.05)
            plt.grid(True, alpha=0.3)
            rate_txt = f"  (target {float(target_rate_hz):.0f} Hz)" if target_rate_hz is not None else ""
            plt.title(f"Gamma trigger efficiency vs impact distance{rate_txt}")
            plt.legend(loc="best", fontsize=9)
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _gate_share_counts(self, result, gate_result, tau, gate_tau, bins, metric="n_pe"):
        """Per-bin counts of the gammas ``result`` triggers, and of those a second file (the gate) also passes.

        The gate is a stats file whose score is a per-event pass/fail, e.g. 1 when the image has valid Hillas
        parameters and 0 otherwise. Both files are read row by row on the active fold; they must hold the same
        events in the same order (``event_id`` and ``metric`` are compared), otherwise a ValueError is raised.
        Returns (triggered_hist, triggered_and_gate_hist).
        """
        score = PRE_THRESHOLD_SCORE_DATASET
        names = (metric, "event_id", score)
        a = self._collect_event_columns(result, names, kind="gamma")
        b = self._collect_event_columns(gate_result, names, kind="gamma")
        if (a[metric].shape != b[metric].shape or not np.array_equal(a["event_id"], b["event_id"])
                or not np.allclose(a[metric], b[metric], rtol=1e-6, equal_nan=True)):
            raise ValueError(
                f"{os.path.basename(gate_result['_path'])} does not hold the same gamma events, in the same order, as "
                f"{os.path.basename(result['_path'])}: cannot be crossed by row.")
        trig = self._score_trigger_mask(a[score], float(tau), comparison=result.get("threshold_comparison", "gt"))
        gate = self._score_trigger_mask(b[score], float(gate_tau), comparison=gate_result.get("threshold_comparison", "gt"))
        x = a[metric]
        inside = np.isfinite(x) & (x >= bins[0]) & (x <= bins[-1])
        return np.histogram(x[inside & trig], bins=bins)[0], np.histogram(x[inside & trig & gate], bins=bins)[0]

    def _render_gate_share(self, plot_items, gate_configs, target_rate_hz, x_range, nbins, min_triggered,
                           full_path, show, notes, metric="n_pe"):
        """Share of the triggered gammas that also pass each gate, against ``metric`` ("n_pe" or "energy") (top) and its difference with the base config (bottom).

        ``gate_configs`` is a list of ``(config, label)``; each config is found in the stat folders like any
        other and read through ``_gate_share_counts``. Colour is the config of the report, line style the gate.
        Bins with fewer than ``min_triggered`` triggered gammas are not drawn. Whatever cannot be drawn
        (gate not found, fold missing in the gate file, events that differ) is described in ``notes``.
        """
        bins = self._make_log_bins(x_range[0], x_range[1], nbins)
        centers = np.sqrt(bins[:-1] * bins[1:])
        gate_styles = ["-", "--", ":", "-."]
        base_cfg = self.base_reference_config
        base_cache: Dict[Any, Any] = {}

        def share_of(cfg, gate_result, gate_tau):
            result = self.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                return None
            strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
            tau = strategy.get("score_threshold")
            if tau is None:
                return None
            trig_h, both_h = self._gate_share_counts(result, gate_result, tau, gate_tau, bins, metric=metric)
            eff, eff_err = self._efficiency_from_counts(trig_h, both_h)
            low = trig_h < int(min_triggered)
            eff[low] = np.nan
            eff_err[:, low] = np.nan
            return eff, eff_err, strategy

        curves = []
        reported = set()
        for g, (gate_cfg, gate_label) in enumerate(gate_configs):
            gate_result = self.get_results(gate_cfg)
            if gate_result is None:
                notes.append(f"Gate share: {gate_label}: configuration not found in stat folder")
                continue
            if not gate_result.get("has_pre_threshold_score", False):
                notes.append(f"Gate share: {gate_label}: no '{PRE_THRESHOLD_SCORE_DATASET}' dataset")
                continue
            gate_tau = self._resolve_trigger_strategy(gate_result).get("score_threshold")
            if gate_tau is None:
                notes.append(f"Gate share: {gate_label}: no threshold stored in the file")
                continue
            linestyle = gate_styles[g % len(gate_styles)]
            for cfg, label, fold in plot_items:
                self._apply_fold_override(fold)
                try:
                    out = share_of(cfg, gate_result, gate_tau)
                    key = (g, self._fold_filter)
                    if key not in base_cache:
                        base_cache[key] = share_of(base_cfg, gate_result, gate_tau)
                except (KeyError, ValueError) as exc:
                    reason = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
                    if (g, reason) not in reported:
                        reported.add((g, reason))
                        notes.append(f"Gate share: {gate_label}: {label}: {reason}")
                    continue
                if out is None:
                    continue
                eff, eff_err, strategy = out
                base = base_cache.get((g, self._fold_filter))
                curves.append({
                    "eff": eff, "err": eff_err, "linestyle": linestyle, "color": self._get_config_plot_color(cfg),
                    "label": f"{label}; {self._rate_suffix(strategy.get('trigger_rate_hz', 0.0))}", "gate": gate_label,
                    "delta": None if base is None or cfg == base_cfg else eff - base[0],
                })
        if not curves:
            return False

        # the legend gets its own row of the figure (sized by its number of lines), so it can never cover an axis label
        # whichever way the figure is later placed (png, pdf page, svg)
        n_lines = len(curves)
        gates_drawn = list(dict.fromkeys(c["gate"] for c in curves))
        if len(gates_drawn) > 1:       # several gates: the line style tells them apart, so name the gate on each line
            for c in curves:
                c["label"] = f"{c['label']} \u2014 {c['gate']}"
        top_in, delta_in, legend_in = 5.0, 2.3, 0.27 * n_lines + 0.3
        with self._report_style_context():
            plt.close("all")
            fig, (ax, ad, al) = plt.subplots(
                3, 1, figsize=self._figsize((12, top_in + delta_in + legend_in + 1.8)),
                gridspec_kw={"height_ratios": [top_in, delta_in, legend_in]}, constrained_layout=True)
            ad.sharex(ax)
            for c in curves:
                ax.errorbar(centers, 100 * c["eff"], yerr=100 * c["err"], fmt="o", markersize=3, capsize=2,
                            linestyle=c["linestyle"], color=c["color"], label=c["label"])
                if c["delta"] is not None:
                    ad.plot(centers, 100 * c["delta"], marker="o", markersize=3, linestyle=c["linestyle"], color=c["color"])
            ax.set_xscale("log")
            ax.set_xlim(x_range[0], x_range[1])
            ax.set_ylim(0.0, 100.0)
            ax.set_ylabel("Triggered gammas\npassing the gate (%)", fontsize=11)
            ax.tick_params(labelbottom=False)
            handles, labels = ax.get_legend_handles_labels()
            al.axis("off")
            # anchored just below the top of the row, so the last line stays on the page and clear of the x axis label
            al.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=1, fontsize=8.5, borderaxespad=0.0)
            gate_text = f"\ngate: {gates_drawn[0]}" if len(gates_drawn) == 1 else ""
            ax.set_title(f"Triggered gammas that pass the gate vs {self._metric_xlabel(metric)}{gate_text}", fontsize=14)
            ad.axhline(0.0, color="gray", linestyle="--")
            ad.set_xlabel(self._metric_xlabel(metric))
            ad.set_ylabel("Share \u2212 base share\n(% points)", fontsize=11)
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            fig.savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_efficiency_map_energy_impact(self, cfg, label, target_rate_hz, energy_range, r_range,
                                             full_path, show, e_bins=25, r_bins=20):
        result = self.get_results(cfg)
        if result is None or not result.get("has_pre_threshold_score", False):
            return False
        strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
        tau = strategy.get("score_threshold")
        if tau is None:
            return False
        try:
            r, score, energy = self._gamma_impact_columns(result, with_energy=True)
        except (KeyError, OSError, ValueError):
            return False
        if r.size == 0:
            return False
        trig = self._score_trigger_mask(score, float(tau), comparison=result.get("threshold_comparison", "gt"))
        e_edges = np.logspace(np.log10(max(energy_range[0], 1e-4)), np.log10(energy_range[1]), e_bins + 1)
        r_edges = np.linspace(r_range[0], r_range[1], r_bins + 1)
        all2d = np.histogram2d(energy, r, bins=[e_edges, r_edges])[0]
        trig2d = np.histogram2d(energy[trig], r[trig], bins=[e_edges, r_edges])[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            eff = np.where(all2d > 0, trig2d / all2d, np.nan)
        if not np.isfinite(eff).any():
            return False
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            mesh = plt.pcolormesh(e_edges, r_edges, eff.T, vmin=0.0, vmax=1.0, cmap="viridis", shading="auto")
            plt.colorbar(mesh, label="Trigger efficiency")
            plt.xscale("log")
            plt.xlabel("Energy (TeV)")
            plt.ylabel("Impact distance r [m]")
            plt.title(f"Trigger efficiency map (E × impact distance)\n{label}; {self._rate_suffix(strategy.get('trigger_rate_hz', 0.0))}")
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_npe_vs_energy(self, energy_range, n_pe_range, full_path, show, e_bins=60, npe_bins=60):
        self._apply_fold_override()  # whole-dataset plot: reset to the default fold
        result = self.base_config_result
        e_edges = np.logspace(np.log10(max(energy_range[0], 1e-4)), np.log10(energy_range[1]), e_bins)
        npe_edges = np.logspace(np.log10(max(n_pe_range[0], 1e-3)), np.log10(n_pe_range[1]), npe_bins)
        try:
            counts = self._histogram2d_stream(result, "energy", "n_pe", kind="gamma",
                                              x_bins=e_edges, y_bins=npe_edges)
        except (KeyError, OSError, ValueError):
            return False
        if counts.size == 0 or float(np.nanmax(counts)) <= 0:
            return False
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            norm = colors.LogNorm(vmin=1, vmax=float(np.nanmax(counts)))
            mesh = plt.pcolormesh(e_edges, npe_edges, counts.T, norm=norm, cmap="viridis", shading="auto")
            plt.colorbar(mesh, label="Number of events")
            plt.xscale("log")
            plt.yscale("log")
            plt.xlabel("Energy (TeV)")
            plt.ylabel("Number of Photoelectrons (n_pe)")
            plt.title("n_pe vs Energy (all gamma events)")
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    @staticmethod
    def _draw_score_quantizer_inset(fig, edges, rect, color="#2E91E5", ink="#2f2f2f", muted="#6b6b6b"):
        """Draw the score-quantizer staircase transfer function as an inset.

        Convention (see ScoreQuantizer): code = count(score >= edge), i.e. a step
        function rising by one at every edge, from 0 up to len(edges).
        """
        try:
            edges = [float(e) for e in edges]
        except (TypeError, ValueError):
            return
        if not edges:
            return
        n = len(edges)
        # Input is an 8-bit value, so always show the full 0..255 range.
        x_min, x_max = 0.0, 255.0
        xs = [x_min] + edges + [x_max]
        ys = [0] + list(range(1, n + 1)) + [n]

        ax = fig.add_axes(rect)
        ax.step(xs, ys, where="post", color=color, linewidth=1.4)
        ax.plot(edges, list(range(1, n + 1)), "o", color=color, markersize=2.5)
        ax.set_title("Score quantizer transfer fn", fontsize=7, color=ink, pad=2)
        ax.set_xlabel("input", fontsize=6, color=muted, labelpad=1)
        ax.set_ylabel("output", fontsize=6, color=muted, labelpad=1)
        ax.tick_params(labelsize=6, colors=muted, length=2)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.5, n + 0.5)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    def _config_score_quantizer_edges(self, cfg: ConfigType) -> Optional[List[float]]:
        """Return the score_quantizer edges for a config, or None if it has none.

        Prefers the matched stored chain (full precision) and falls back to the
        config as written, mirroring the inset lookup in the PDF details page.
        """
        stored_chain = (self.get_results(cfg) or {}).get("trigger_chain") or cfg
        for stage, raw in stored_chain:
            if str(stage).lower() == "score_quantizer":
                return (self._as_mapping(raw) or {}).get("edges")
        return None

    def _render_score_quantizer(self, cfg, label, full_path, show, presentation_svg=False):
        """Render the score-quantizer transfer function as a standalone plot.

        Draws the same staircase as the PDF inset (see
        :meth:`_draw_score_quantizer_inset`) but as a full-size figure, then
        stashes it as a vector figure and saves the PNG, exactly like every
        other report plot. Returns False if the config has no score_quantizer.

        When ``presentation_svg`` is set, the standalone ``.svg`` is rendered in
        a polished, slide-ready style (large type, filled staircase, fonts
        embedded as paths so Keynote/PowerPoint render it identically regardless
        of installed fonts). The report PNG/PDF stay in the standard style.
        """
        edges = self._config_score_quantizer_edges(cfg)
        if not edges:
            return False
        try:
            edges = [float(e) for e in edges]
        except (TypeError, ValueError):
            return False
        if not edges:
            return False

        n = len(edges)
        # Input is an 8-bit value, so always show the full 0..255 range.
        x_min, x_max = 0.0, 255.0
        xs = [x_min] + edges + [x_max]
        ys = [0] + list(range(1, n + 1)) + [n]

        color = self._get_config_plot_color(cfg)
        title = f"Score quantizer transfer function\n{label}"
        with self._report_style_context():
            plt.close("all")
            plt.figure()
            ax = plt.gca()
            ax.step(xs, ys, where="post", color=color, linewidth=2.0)
            ax.plot(edges, list(range(1, n + 1)), "o", color=color, markersize=6)
            ax.set_xlabel("Input (8-bit score)")
            ax.set_ylabel("Output (quantized code)")
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(-0.5, n + 0.5)
            ax.grid(True, which="major", alpha=0.3)
            plt.title(title)
            self._report_style_current_figure(title=title)
            self._report_stash_vector_figure(
                full_path,
                presentation_svg_renderer=(
                    (lambda svg_path: self._render_score_quantizer_presentation(
                        edges, label, color, svg_path))
                    if presentation_svg else None
                ),
            )
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_score_quantizer_presentation(self, edges, label, color, svg_path):
        """Write a slide-ready vector SVG of the score-quantizer transfer fn.

        Standalone from the report styling: bigger fonts, a filled staircase,
        and fonts embedded as paths (``svg.fonttype='path'``) so the file looks
        identical in Keynote/PowerPoint even without the rendering font.
        """
        edges = [float(e) for e in edges]
        n = len(edges)
        x_min, x_max = 0.0, 255.0
        xs = [x_min] + edges + [x_max]
        ys = [0] + list(range(1, n + 1)) + [n]

        with plt.rc_context({
            "svg.fonttype": "path",        # embed glyphs as paths -> font-independent
            "figure.figsize": (12.0, 7.5),
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.6,
            "axes.titlesize": 26,
            "axes.titleweight": "bold",
            "axes.labelsize": 20,
            "axes.labelweight": "bold",
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "font.size": 16,
        }):
            fig = plt.figure()
            ax = fig.add_subplot(111)
            # Filled staircase + crisp outline for a bold slide read.
            ax.fill_between(xs, ys, step="post", color=color, alpha=0.18, linewidth=0)
            ax.step(xs, ys, where="post", color=color, linewidth=3.5,
                    solid_capstyle="round", solid_joinstyle="round")
            ax.plot(edges, list(range(1, n + 1)), "o", color=color,
                    markersize=11, markeredgecolor="white", markeredgewidth=1.6,
                    zorder=5)
            ax.set_xlabel("Input (8-bit score)")
            ax.set_ylabel("Output (quantized code)")
            ax.set_title(f"Score quantizer transfer function\n{label}", pad=16)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(-0.5, n + 0.5)
            ax.grid(True, which="major", color="#cccccc", linestyle="--",
                    linewidth=1.0, alpha=0.8)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.margins(x=0.0)
            fig.tight_layout()
            fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    def _report_stash_vector_figure(self, full_path: str, presentation_svg_renderer=None) -> None:
        """Stash the current figure so the PDF/HTML can embed it as vector graphics.

        When vector mode is active (see generateReport(vector_plots=...)),
        the PDF renderer draws the live Matplotlib figure straight onto the
        page — sharp at any zoom, like the score-quantizer transfer-function
        inset — instead of pasting the rasterized PNG. No-op otherwise.

        When generateReport(save_svg=True), this also writes a vector ``.svg``
        next to the ``.png`` the caller is about to save, so each plot is
        available as a standalone scalable file too.

        ``presentation_svg_renderer``, when given, is called as
        ``renderer(svg_path)`` to write the standalone ``.svg`` instead of the
        default ``fig.savefig`` — letting a caller emit a slide-ready variant
        while the stashed PDF/HTML figure stays in the report style.

        The figure object survives the helper's trailing ``plt.close("all")``
        (close only detaches it from pyplot), so it is safe to call this just
        before that close.
        """
        figs = getattr(self, "_report_vector_figs", None)
        if figs is None:
            return
        fig = plt.gcf()
        figs[os.path.abspath(full_path)] = fig
        if getattr(self, "_report_save_svg", False):
            svg_path = os.path.splitext(full_path)[0] + ".svg"
            try:
                if presentation_svg_renderer is not None:
                    presentation_svg_renderer(svg_path)
                else:
                    fig.savefig(svg_path, bbox_inches="tight", facecolor="#fbfbf8")
            except Exception as exc:  # pragma: no cover - SVG is best-effort
                self._warn_once(
                    "report-svg-failed",
                    f"Failed to write SVG plot ({exc!r}); PNG still available.",
                )

    _PAPER_RC = {
        "figure.figsize": (6.0, 3.9),
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.format": "pdf",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "errorbar.capsize": 1.5,
    }

    def _figsize(self, default: Tuple[float, float]) -> Tuple[float, float]:
        """Figure size of a plot: its own default, or the paper size in style="paper"."""
        return self._PAPER_RC["figure.figsize"] if self.style == "paper" else default

    @contextmanager
    def _paper_style_context(self):
        """rcParams of style="paper"; does nothing in the report style."""
        if self.style != "paper":
            yield
            return
        with plt.rc_context(self._PAPER_RC):
            yield

    @contextmanager
    def _report_style_context(self):
        if self.style == "paper":
            with self._paper_style_context():
                yield
            return
        with plt.rc_context({
            "figure.figsize": (11.5, 7.0),
            "figure.facecolor": "#fbfbf8",
            "savefig.facecolor": "#fbfbf8",
            "axes.facecolor": "#fffdfa",
            "axes.edgecolor": "#2f2f2f",
            "axes.linewidth": 1.0,
            "axes.titleweight": "bold",
            "axes.titlesize": 17,
            "axes.labelsize": 13,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.facecolor": "#fffdfa",
            "legend.edgecolor": "#d9d3c7",
            "legend.fancybox": True,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "lines.linewidth": 2.3,
            "lines.markersize": 6.5,
            "errorbar.capsize": 3.5,
        }):
            yield

    def _apply_title_policy(self, fig: Optional["plt.Figure"] = None) -> None:
        """Clear every axes title and the suptitle in the paper style."""
        if self.style != "paper":
            return
        fig = fig if fig is not None else plt.gcf()
        for ax in fig.get_axes():
            for loc in ("left", "center", "right"):
                ax.set_title("", loc=loc)
        if fig._suptitle is not None:
            fig._suptitle.set_text("")

    def _report_style_current_figure(self, title: Optional[str] = None) -> None:
        fig = plt.gcf()
        if self.style == "paper":
            self._apply_title_policy(fig)
            return
        for ax in fig.get_axes():
            try:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            except Exception:
                pass
            if title:
                try:
                    current_title = ax.get_title()
                    if not current_title:
                        ax.set_title(title, fontsize=17, fontweight="bold")
                except Exception:
                    pass
            try:
                ax.grid(True, which="major", alpha=0.22, linestyle="--")
                ax.grid(True, which="minor", alpha=0.08, linestyle=":")
            except Exception:
                pass
        self._apply_title_policy(fig)

    def _report_render_queued_plot(
        self,
        plot_items: List[Tuple[ConfigType, str, Any]],
        *,
        plot_type: str,
        filename: str,
        show: bool,
        location: str = "best",
        title: Optional[str] = None,
        **plot_kwargs,
    ) -> bool:
        if not plot_items:
            return False
        # A caller-supplied `title` must reach the actual initPlotXXX call
        # (via plot_kwargs -> showPlot -> _render_queued_plot's "title" pick)
        # to show up as the real plot title -- _report_style_current_figure
        # below only back-fills a title when the axes ends up with NONE at
        # all, and every initPlotXXX here sets its own default title first,
        # so a title passed only to _report_style_current_figure is silently
        # dropped whenever it differs from that default.
        if title is not None:
            plot_kwargs.setdefault("title", title)
        with self._report_style_context():
            plt.close("all")
            self.init_plot()
            for cfg, label, fold in plot_items:
                self.add_plot(cfg, label=label, fold=fold)
            drawn = self.showPlot(
                filename=filename,
                show=show,
                location=location,
                plot_type=plot_type,
                **plot_kwargs,
            )
            if drawn is False:
                # the configs are not comparable (sanity check): nothing was
                # drawn, so do not save/report a blank figure
                plt.close("all")
                return False
            self._report_style_current_figure(title=title)
            self._report_stash_vector_figure(filename)
            self._apply_title_policy()
            plt.gcf().savefig(filename, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
            return os.path.exists(filename)

    # ------------------------------------------------------------------ #
    # Cross-validation (per-fold leakage) plot
    # ------------------------------------------------------------------ #
    def _cv_label_for_chain(self, chain: ConfigType) -> str:
        """Short human label for a chain (stage types + threshold)."""
        try:
            stages = [str(stage[0]) for stage in chain]
        except Exception:
            return "chain"
        thr = self._extract_threshold_from_chain(chain)
        core = "+".join(s for s in stages if s != "threshold") or "chain"
        return f"{core} (thr={thr:.3g})" if thr is not None else core

    def _read_folds_group(self, h5_path: str) -> Optional[List[Dict[str, Any]]]:
        """The ``/folds`` summary table of one stats file (see ``Statistics.folds``)."""
        return read_folds_group(h5_path, wilson_level=self.wilson_level)

    def _fold_signature(self, h5_path: str, fold: str) -> Optional[Dict[str, Any]]:
        """Fingerprint of one fold's event sample, used to tell whether two
        stats files ran the SAME events under that fold.

        Holds the fold's /folds/config row (condition, NSB kind, seed, shifts,
        ...) and, per class, the event count plus a digest of the sorted
        (event_id, n_pe) multiset -- event_id alone is not unique (several
        simtel runs reuse ids). Returns None when the file has no such fold,
        and ``{"no_folds": True}`` for a legacy file without a `fold` column
        (its rows are read as one sample, so there is nothing to check).
        Cached per (path, fold).
        """
        import hashlib

        cache = self.__dict__.setdefault("_fold_signature_cache", {})
        key = (h5_path, fold)
        if key in cache:
            return cache[key]

        def s(x):
            return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)

        sf = self._stats(h5_path)
        sig: Optional[Dict[str, Any]]
        if fold not in sf.fold_names:
            sig = None
        else:
            view = sf.fold(fold, columns=["particle", "event_id", "n_pe"])
            sig = {"config": sf.fold_config(fold)}
            for kind in ("gamma", "nsb"):
                km = view["particle"] == PARTICLE_CODES[kind]
                h = hashlib.sha1()
                e = view["event_id"][km].astype(np.int64)
                p = np.round(view["n_pe"][km].astype(np.float64), 3)
                order = np.lexsort((p, e))
                h.update(np.ascontiguousarray(e[order], dtype=np.int64).tobytes())
                h.update(np.ascontiguousarray(p[order], dtype=np.float64).tobytes())
                sig[kind] = (int(km.sum()), h.hexdigest())
        cache[key] = sig
        return sig

    def check_common_folds(
        self,
        items: List[Tuple[ConfigType, Any]],
    ) -> Tuple[set, List[str]]:
        """Find the requested folds that are NOT comparable across configs.

        ``items`` are ``(config, fold)`` pairs as in generateReport
        (``_FOLD_UNSET`` = the constructor's fold, ``None`` = every fold, which
        is not checked). A fold is comparable when every config's file holds it
        and every file ran the same sample under it: same /folds/config row,
        same gamma and NSB counts, same (event_id, n_pe) multisets.

        Lets one simulation carry e.g. low+medium and another only medium: the
        report keeps "medium" for everyone and drops "low" instead of failing.
        Returns ``(dropped_folds, messages)``.
        """
        by_fold: Dict[str, List[Tuple[str, str]]] = {}
        for cfg, fold in items:
            eff = self._default_fold if fold is _FOLD_UNSET else fold
            if eff is None:
                continue
            res = self.get_results(cfg)
            path = res.get("_path") if res else None
            if not path:
                continue
            entries = by_fold.setdefault(str(eff), [])
            if path not in [p for p, _ in entries]:
                entries.append((path, self._cv_label_for_chain(res.get("trigger_chain", []))))

        dropped: set = set()
        messages: List[str] = []
        for fold, entries in by_fold.items():
            sigs = [(label, self._fold_signature(path, fold)) for path, label in entries]
            missing = [label for label, sg in sigs if sg is None]
            if missing:
                dropped.add(fold)
                messages.append(f"fold '{fold}' dropped: missing in {', '.join(missing)}")
                continue
            sigs = [(label, sg) for label, sg in sigs if not sg.get("no_folds")]
            if len(sigs) < 2:
                continue
            ref_label, ref = sigs[0]
            problems = []
            for label, sg in sigs[1:]:
                diff = []
                if sg["config"] != ref["config"]:
                    keys = sorted(k for k in set(sg["config"]) | set(ref["config"])
                                  if sg["config"].get(k) != ref["config"].get(k))
                    diff.append(f"fold config ({', '.join(keys)})")
                for kind in ("gamma", "nsb"):
                    if sg[kind][0] != ref[kind][0]:
                        diff.append(f"{kind} count {sg[kind][0]} vs {ref[kind][0]}")
                    elif sg[kind][1] != ref[kind][1]:
                        diff.append(f"{kind} events/n_pe")
                if diff:
                    problems.append(f"{label} vs {ref_label}: {'; '.join(diff)}")
            if problems:
                dropped.add(fold)
                messages.append(f"fold '{fold}' dropped: different samples -- " + " | ".join(problems))
        return dropped, messages

    @staticmethod
    def _auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
        """Hanley & McNeil standard error of an AUC."""
        return auc_standard_error(auc, n_pos, n_neg)

    def _filter_cv_folds(
        self,
        folds: List[Dict[str, Any]],
        condition: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Restrict a file's folds to one condition's rotation/shuffle family.

        The leakage check's reference point is ``folds[0]`` -- a physically
        honest trigger stays FLAT (within n_sigma) across every OTHER fold in
        the list. That assumption breaks the moment a fold from a genuinely
        different NSB condition (e.g. "rot0_original_low" sitting next to
        fifteen "..._medium" rotation/shuffle/roll variants) is mixed in: it
        differs by design, not by leakage, but a blind ``folds[0]`` would use
        it as the reference band every _medium fold gets compared against
        (or, worse, get compared itself and look like a huge, fake leak).
        ``condition=None`` keeps every fold (single-condition reports,
        unaffected). ``condition="medium"`` keeps only folds whose name ends
        with "_medium", matching how make_rotation_folds names each
        condition's instance ("<base>_<condition>").
        """
        if condition is None:
            return folds
        suffix = f"_{condition}"
        return [d for d in folds if str(d.get("fold", "")).endswith(suffix)]

    def _resolve_cv_rows(
        self,
        configs: Optional[List[ConfigType]],
        legend_overrides: Optional[List[Optional[str]]],
        condition: Optional[str] = None,
    ) -> List[Tuple[str, List[Dict[str, Any]]]]:
        """Resolve the ``(label, folds)`` rows to draw for the CV plot.

        ``configs=None`` picks every loaded stats file carrying a ``/folds``
        group; otherwise each config is matched to its file. Files without a
        ``/folds`` group are silently skipped (they are plain single-pass runs).
        ``condition`` restricts each file's folds to one condition's family
        (see ``_filter_cv_folds``); a file left with fewer than 2 folds after
        filtering is skipped (nothing to compare).
        """
        rows: List[Tuple[str, List[Dict[str, Any]]]] = []
        if configs is None:
            seen = set()
            for _fn, res in self.all_results:
                path = res.get("_path")
                if not path or path in seen:
                    continue
                seen.add(path)
                folds = self._filter_cv_folds(self._read_folds_group(path) or [], condition)
                if len(folds) >= 2:
                    rows.append((self._cv_label_for_chain(res.get("trigger_chain", [])), folds))
        else:
            for i, config in enumerate(configs):
                res = self.get_results(config)
                if res is None or not self._is_h5(res):
                    self._warn_once(f"cv-miss-{i}", f"cross-validation: no stats file matched config #{i}; skipping.")
                    continue
                folds = self._filter_cv_folds(self._read_folds_group(res["_path"]) or [], condition)
                if len(folds) < 2:
                    continue  # plain single-pass file, or nothing left after the condition filter
                label = None
                if legend_overrides and i < len(legend_overrides):
                    label = legend_overrides[i]
                rows.append((label or self._cv_label_for_chain(res.get("trigger_chain", [])), folds))
        return rows

    def _draw_cross_validation(
        self,
        rows: List[Tuple[str, List[Dict[str, Any]]]],
        n_sigma: float = 3.0,
    ) -> "plt.Figure":
        """Draw the per-fold eff + NSB-rate grid onto a fresh figure and return it.

        One row per config: separation power vs fold (left), NSB rate vs fold
        (right), a dashed fold-0 reference and an ``n_sigma`` band around it.
        Flat across folds = no leak.

        The left panel shows the threshold-free AUC, falling back to gamma
        efficiency for files stored without per-event scores.
        """
        n = len(rows)
        # Width scales with the longest fold list actually drawn -- a fixed
        # 11.5in crams every fold's rotated x-tick label together once there
        # are more than a handful (17 folds on one row was unreadable).
        max_folds = max((len(folds) for _, folds in rows), default=1)
        fig_width = max(11.5, 0.62 * max_folds)
        fig, axes = plt.subplots(n, 2, figsize=(fig_width, 3.3 * n), squeeze=False)
        for r, (label, folds) in enumerate(rows):
            names = [d["fold"] for d in folds]
            xs = np.arange(len(folds))
            has_auc = bool(np.isfinite([d.get("auc", np.nan) for d in folds]).any())
            first = (("auc", "auc_err", "AUC (gamma vs NSB)",
                      "Separation power (AUC) vs fold -- threshold-free")
                     if has_auc else
                     ("eff", "eff_err", "gamma efficiency",
                      "Gamma efficiency vs fold (no per-event score stored)"))
            for c, (key, err, ylab, sub) in enumerate([
                first,
                ("rate_hz", "rate_err", "NSB rate [Hz]", "NSB rate vs fold (frozen tau)"),
            ]):
                ax = axes[r][c]
                ax.errorbar(xs, [d[key] for d in folds], yerr=[d[err] for d in folds],
                            fmt="o-", capsize=4)
                ref = folds[0]
                ax.axhline(ref[key], ls="--", c="gray", alpha=0.6, label="fold-0")
                # Band width per fold, not a single ref-only width: a fixed
                # n_sigma * ref[err] band uses only the REFERENCE fold's own
                # (tiny, since it's usually run at a much bigger budget --
                # e.g. 200k/100k vs 10k/10k) sampling error, so a smaller
                # comparison fold's genuinely larger sampling noise routinely
                # pokes outside it and looks like a leak even under an exact
                # symmetry (confirmed empirically: rot120 -- a plain camera
                # rotation with nothing to leak -- drifted outside the old
                # ref-only band purely from its own 20x-smaller sample).
                # Combining both folds' errors in quadrature gives each
                # fold the band width its OWN comparison actually supports.
                combined_err = [float(np.hypot(ref[err], d[err])) for d in folds]
                lower = [ref[key] - n_sigma * ce for ce in combined_err]
                upper = [ref[key] + n_sigma * ce for ce in combined_err]
                ax.fill_between(xs, lower, upper, color="gray", alpha=0.10,
                                 label=f"±{n_sigma:g}σ (ref ⊕ fold)")
                ax.set_xticks(xs)
                ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
                ax.set_ylabel(ylab)
                # The column-level description ("sub") is identical on every
                # row and, appended inline to a long config label, routinely
                # made the title wider than the subplot -- overflowing left,
                # into the rotated y-axis label. Show it once (row 0, as a
                # column header, on its OWN line so it doesn't widen the
                # title further) and keep every other row's title to just
                # its own short config label.
                ax.set_title(f"{sub}\n{label}" if r == 0 else label, fontsize=10)
                ax.grid(alpha=0.3)
                ax.legend(loc="best", fontsize=8)
        # Extra vertical padding: each row's own title sits close enough to
        # the row above's rotated x-tick labels / this row's y-axis label to
        # visually collide at the default spacing once there's more than one
        # row (default tight_layout() padding assumes single-row figures).
        fig.tight_layout(h_pad=4.0)
        return fig

    def _draw_cross_validation_all(self, rows: List[Tuple[str, List[Dict[str, Any]]]], n_sigma: float = 3.0) -> "plt.Figure":
        """Every run on ONE pair of panels: the deviation of each fold from the run's own fold 0, in sigma.

        The per-run figure shows the raw values (each run has its own scale: an AUC of 0.68 here, 0.70 there; a rate of 50 kHz). Divided by
        the combined error of the fold and of fold 0, every run lives on the same axis, so one flat band of ``+-n_sigma`` serves all of
        them and the runs can be compared at a glance. Runs are shifted a little along the fold axis so their points do not hide each other.
        """
        names: List[str] = []
        for _label, folds in rows:
            for d in folds:
                if d["fold"] not in names:
                    names.append(d["fold"])
        xs = np.arange(len(names))
        fig, axes = plt.subplots(1, 2, figsize=(max(11.5, 0.62 * len(names) * 2), 5.2), squeeze=False)
        n = len(rows)
        for c, (key, err, ylab, sub) in enumerate([
            ("auc", "auc_err", "(AUC - AUC fold 0) / sigma", "Separation power (AUC)"),
            ("rate_hz", "rate_err", "(rate - rate fold 0) / sigma", "NSB rate (frozen threshold)"),
        ]):
            ax = axes[0][c]
            ax.axhspan(-n_sigma, n_sigma, color="gray", alpha=0.10, label=f"±{n_sigma:g}σ")
            ax.axhline(0.0, ls="--", c="gray", alpha=0.6)
            for r, (label, folds) in enumerate(rows):
                k, e = (key, err)
                if key == "auc" and not np.isfinite([d.get("auc", np.nan) for d in folds]).any():
                    k, e = "eff", "eff_err"          # a file stored without per-event scores
                ref = folds[0]
                x = [names.index(d["fold"]) + (r - (n - 1) / 2) * 0.12 for d in folds]
                z = [(d[k] - ref[k]) / max(float(np.hypot(ref[e], d[e])), 1e-12) if d is not ref else 0.0 for d in folds]
                ax.plot(x, z, "o-", ms=4, lw=1, color=self._color_for_palette_index(r), label=label)
            ax.set_xticks(xs)
            ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel(ylab)
            ax.set_title(sub, fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        return fig

    def _render_cv_rows(self, rows, full_path: str, show: bool, n_sigma: float = 3.0, overlay: bool = False) -> bool:
        """PNG into ``full_path`` + stash for the PDF of the cross-validation of ``rows`` (one grid row per run, or all runs overlaid)."""
        with self._report_style_context():
            plt.close("all")
            if overlay:
                self._draw_cross_validation_all(rows, n_sigma=n_sigma)
            else:
                self._draw_cross_validation(rows, n_sigma=n_sigma)
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    # ---- efficiency of the other particle types -------------------------------------------------------------------------------
    @staticmethod
    def _range_for(values: np.ndarray, x_range) -> Tuple[float, float]:
        """``x_range`` (the one given to ``generateReport``), unless the events sit far below it (the muons are 30 times under the gamma
        energy range, its page would be empty): then the 0.5 to 99.5 percentile of the events."""
        values = values[np.isfinite(values) & (values > 0)]
        if x_range is not None and (values.size < 2 or np.percentile(values, 99.5) >= x_range[1] / 30.0):
            return float(x_range[0]), float(x_range[1])
        if values.size < 2:
            return 1.0, 10.0
        lo, hi = np.percentile(values, [0.5, 99.5])
        return float(lo), float(hi)

    def _kind_range(self, kind: str, metric: str, x_range: Tuple[float, float]) -> Tuple[float, float]:
        return self._range_for(self._collect_metric_values(self.base_config_result, metric, kind=kind), x_range)

    _PARTICLE_LINESTYLE = {"gamma": "-", "proton": "--", "muon": ":"}
    _PARTICLE_METRIC_LABEL = {"energy": ("Energy (TeV)", "energy"), "n_pe": ("n_pe (photo-electrons)", "n_pe")}
    _MIN_EVENTS_PER_ENERGY_BIN = 20      # a bin with fewer events than that is noise, not an efficiency

    def _particle_total(self, result: Dict[str, Any], particle: str, n_read: int) -> Tuple[float, bool]:
        """What an efficiency of ``particle`` is divided by: the showers SIMULATED in the selected fold (all folds if none), and whether it is that."""
        sf = self._stats(result["_path"])
        folds = [self._fold_filter] if self._fold_filter is not None else list(sf.fold_names)
        folds = [f for f in folds if sf.read_counts(f).get(particle, 0) > 0]      # a fold that read none of them adds no shower to the total
        try:
            return float(sum(sf.simulated(f, particle) for f in folds)), True
        except KeyError:
            return float(n_read), False          # no total in the file: the events it holds

    def _gamma_simulated_total(self, result: Dict[str, Any]) -> Optional[float]:
        """The gamma showers simulated for the events of ``result`` (selected fold, all folds if none), ``None`` if the file does not say (0.0 if no selected fold read any gamma)."""
        total, from_file = self._particle_total(result, "gamma", 0)
        return total if from_file else None

    def _particle_efficiency_at(self, result: Dict[str, Any], particle: str, thresholds: np.ndarray):
        """Triggered / simulated showers of ``particle`` at each threshold (None if the fold has none of them)."""
        scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind=particle)
        if scores.size == 0:
            return None
        total, _ = self._particle_total(result, particle, scores.size)
        return count_fired(scores, thresholds, result.get("threshold_comparison", "gt")) / max(total, 1.0)

    def _render_particle_efficiency_vs_rate(self, plot_items, target_rate_hz, full_path, show) -> bool:
        """Efficiency of every event type against the NSB rate, all on ONE axes: the colour is the trigger, the line style the particle."""
        from matplotlib.lines import Line2D
        drew, particles_seen, config_handles = False, [], []
        with self._report_style_context():
            plt.close("all")
            fig, ax = plt.subplots()
            for cfg, label, fold in plot_items:
                self._apply_fold_override(fold)
                result = self.get_results(cfg)
                if result is None or not result.get("has_pre_threshold_score", False):
                    continue
                thresholds, rates = self._get_result_trigger_rate_curve(result)
                keep = (rates >= 1e3) & (rates <= 2e6)    # below ~1 kHz the NSB sample holds a handful of triggers: flat noise
                color = self._get_config_plot_color(cfg)
                tau = None
                if target_rate_hz is not None:
                    tau = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz).get("score_threshold")
                for particle, linestyle in self._PARTICLE_LINESTYLE.items():
                    eff = self._particle_efficiency_at(result, particle, thresholds)
                    if eff is None:
                        continue
                    ax.plot(rates[keep], eff[keep], linestyle=linestyle, color=color, lw=1.6)
                    finite = np.isfinite(thresholds) & (np.abs(thresholds) < np.finfo(np.float32).max)      # a +inf score gives a +inf threshold (or its float32 neighbour of the include-ties candidate), which np.interp turns into NaN
                    if tau is not None and np.isfinite(tau) and finite.any():
                        rate_tau = float(np.interp(tau, thresholds[finite], rates[finite]))
                        ax.plot([rate_tau], [self._particle_efficiency_at(result, particle, np.array([tau]))[0]], "o", color=color, ms=5)
                    if particle not in particles_seen:
                        particles_seen.append(particle)
                    drew = True
                config_handles.append(Line2D([0], [0], color=color, lw=2, label=label))
            if not drew:
                plt.close("all")
                return False
            if target_rate_hz is not None:
                ax.axvline(float(target_rate_hz), color="gray", ls="-.", lw=0.8)
            ax.set_xscale("log")
            ax.set_ylim(bottom=0.0)
            ax.set_xlabel("NSB trigger rate (Hz)")
            ax.set_ylabel("triggered / simulated showers")
            ax.grid(True, alpha=0.3)
            ax.set_title("Trigger efficiency vs NSB rate -- gammas, protons, muons")
            first = ax.legend(handles=config_handles, loc="upper left", fontsize=9, title="trigger")
            ax.add_artist(first)
            ax.legend(handles=[Line2D([0], [0], color="black", lw=1.6, linestyle=self._PARTICLE_LINESTYLE[p], label=p) for p in particles_seen],
                      loc="lower right", fontsize=9, title="particle (dots: target rate)" if target_rate_hz is not None else "particle")
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _particle_energy_stats(self, result: Dict[str, Any], particle: str, target_rate_hz, n_bins: int = 30, metric: str = "energy", x_range=None):
        """Efficiency (triggered / events in the files) of ``particle`` in log bins of ``metric`` (energy or n_pe) at the target rate, or None without events.

        ``x_range``: the bins span it (the range given to ``generateReport``), unless the events sit far below it (see ``_range_for``).
        """
        energy = self._collect_metric_values(result, metric, kind=particle)
        energy = energy[energy > 0]
        if energy.size < 2:
            return None
        lo, hi = self._range_for(energy, x_range) if x_range is not None else (float(energy.min()), float(energy.max()))
        bins = np.geomspace(lo, hi, n_bins + 1)
        tau = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz).get("score_threshold")
        all_h, trig_h = self._histogram_stream(result, metric, particle, bins, score_threshold=tau)
        eff, err = self._efficiency_from_counts(all_h, trig_h)
        return {"bin_centers": np.sqrt(bins[:-1] * bins[1:]), "binning": bins, "efficiency": eff, "err_low": err[0], "err_high": err[1],
                "all_h": all_h}

    def _base_plot_item(self, plot_items):
        """The (config, label, fold) of the plotted items that is the base reference config, or None."""
        for item in plot_items:
            if self._is_base_config(chain=item[0]):
                return item
        return None

    def _render_particle_ratio_vs_energy(self, plot_items, target_rate_hz, full_path, show, metric: str = "energy", x_range=None) -> bool:
        """Efficiency of every trigger over the base trigger's, against the energy (or n_pe), one panel per event type."""
        xlabel, name = self._PARTICLE_METRIC_LABEL[metric]
        base = self._base_plot_item(plot_items)
        others = [item for item in plot_items if item is not base]
        if base is None or not others:
            return False
        panels = list(self._PARTICLE_LINESTYLE)
        drew = False
        with self._report_style_context():
            plt.close("all")
            fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
            for ax, particle in zip(axes[0], panels):
                self._apply_fold_override(base[2])
                base_result = self.get_results(base[0])
                base_stats = None if base_result is None or not base_result.get("has_pre_threshold_score", False) else \
                    self._particle_energy_stats(base_result, particle, target_rate_hz, metric=metric, x_range=x_range)
                if base_stats is not None:
                    ax.axhline(1.0, color=self._get_config_plot_color(base[0]), lw=1.2, label=f"{base[1]} (reference)")
                    for cfg, label, fold in others:
                        self._apply_fold_override(fold)
                        result = self.get_results(cfg)
                        if result is None or not result.get("has_pre_threshold_score", False):
                            continue
                        stats = self._particle_energy_stats(result, particle, target_rate_hz, metric=metric, x_range=x_range)
                        if stats is None:
                            continue
                        ratio = compute_ratio_with_errors(base_stats, stats)
                        ok = (base_stats["all_h"] >= self._MIN_EVENTS_PER_ENERGY_BIN) & np.isfinite(ratio["efficiency"])
                        ax.errorbar(ratio["bin_centers"][ok], ratio["efficiency"][ok],
                                    yerr=np.vstack([ratio["err_low"][ok], ratio["err_high"][ok]]), fmt="o-", ms=3, capsize=2, lw=1.2,
                                    color=self._get_config_plot_color(cfg), label=label)
                        drew = True
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_xlabel(xlabel)
                ax.set_title(particle)
                ax.grid(True, alpha=0.3)
                if particle == panels[0]:
                    ax.set_ylabel(f"efficiency / efficiency of {base[1]}")
                    ax.legend(loc="best", fontsize=8)
            if not drew:
                plt.close("all")
                return False
            rate_txt = f" at {float(target_rate_hz):.0f} Hz of NSB" if target_rate_hz is not None else ""
            fig.suptitle(f"Efficiency ratio to {base[1]} vs {name}{rate_txt}")
            fig.tight_layout()
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_particle_ratio_vs_rate(self, plot_items, target_rate_hz, full_path, show) -> bool:
        """Efficiency of every trigger over the base trigger's AT THE SAME NSB rate, all event types on one axes (colour: trigger, style: particle)."""
        from matplotlib.lines import Line2D
        base = self._base_plot_item(plot_items)
        others = [item for item in plot_items if item is not base]
        if base is None or not others:
            return False
        grid = np.geomspace(1e3, 2e6, 80)

        def curve(item, particle):
            self._apply_fold_override(item[2])
            result = self.get_results(item[0])
            if result is None or not result.get("has_pre_threshold_score", False):
                return None
            thresholds, rates = self._get_result_trigger_rate_curve(result)
            eff = self._particle_efficiency_at(result, particle, thresholds)
            if eff is None:
                return None
            order = np.argsort(rates, kind="stable")
            return np.interp(grid, rates[order], eff[order])

        particles_seen, config_handles, drew = [], [], False
        with self._report_style_context():
            plt.close("all")
            fig, ax = plt.subplots()
            ax.axhline(1.0, color="gray", lw=0.8)
            for item in others:
                color = self._get_config_plot_color(item[0])
                for particle, linestyle in self._PARTICLE_LINESTYLE.items():
                    base_eff, eff = curve(base, particle), curve(item, particle)
                    if base_eff is None or eff is None:
                        continue
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ax.plot(grid, np.where(base_eff > 0, eff / base_eff, np.nan), linestyle=linestyle, color=color, lw=1.6)
                    if particle not in particles_seen:
                        particles_seen.append(particle)
                    drew = True
                config_handles.append(Line2D([0], [0], color=color, lw=2, label=item[1]))
            if not drew:
                plt.close("all")
                return False
            if target_rate_hz is not None:
                ax.axvline(float(target_rate_hz), color="gray", ls="-.", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("NSB trigger rate (Hz)")
            ax.set_ylabel(f"efficiency / efficiency of {base[1]}")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"Efficiency ratio to {base[1]} at equal NSB rate -- gammas, protons, muons")
            first = ax.legend(handles=config_handles, loc="upper left", fontsize=9, title="trigger")
            ax.add_artist(first)
            ax.legend(handles=[Line2D([0], [0], color="black", lw=1.6, linestyle=self._PARTICLE_LINESTYLE[p], label=p) for p in particles_seen],
                      loc="lower right", fontsize=9, title="particle")
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def _render_particle_efficiency_vs_energy(self, plot_items, target_rate_hz, full_path, show, n_bins: int = 30, metric: str = "energy", x_range=None) -> bool:
        """One panel per event type: efficiency (triggered / events in the files) against the energy (or n_pe), every trigger on each panel."""
        xlabel, name = self._PARTICLE_METRIC_LABEL[metric]
        panels = list(self._PARTICLE_LINESTYLE)
        drew = False
        with self._report_style_context():
            plt.close("all")
            fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
            for ax, particle in zip(axes[0], panels):
                panel_drew = False
                for cfg, label, fold in plot_items:
                    self._apply_fold_override(fold)
                    result = self.get_results(cfg)
                    if result is None or not result.get("has_pre_threshold_score", False):
                        continue
                    stats = self._particle_energy_stats(result, particle, target_rate_hz, n_bins=n_bins, metric=metric, x_range=x_range)
                    if stats is None:
                        continue
                    ok = stats["all_h"] >= self._MIN_EVENTS_PER_ENERGY_BIN
                    ax.errorbar(stats["bin_centers"][ok], stats["efficiency"][ok], yerr=np.vstack([stats["err_low"], stats["err_high"]])[:, ok],
                                fmt="o-", ms=3, capsize=2, lw=1.2, color=self._get_config_plot_color(cfg), label=label)
                    panel_drew = drew = True
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())      # overlapping minor labels on a narrow range
                ax.set_ylim(0.0, 1.05)
                ax.set_xlabel(xlabel)
                ax.set_title(particle)
                ax.grid(True, alpha=0.3)
                if panel_drew and particle == panels[0]:
                    ax.set_ylabel("triggered / events in the files")
                    ax.legend(loc="best", fontsize=8)
            if not drew:
                plt.close("all")
                return False
            rate_txt = f" at {float(target_rate_hz):.0f} Hz of NSB" if target_rate_hz is not None else ""
            fig.suptitle(f"Trigger efficiency vs {name}{rate_txt}")
            fig.tight_layout()
            self._report_style_current_figure()
            self._report_stash_vector_figure(full_path)
            self._apply_title_policy()
            plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
            if show:
                plt.show()
            plt.close("all")
        return os.path.exists(full_path)

    def plot_cross_validation(
        self,
        configs: Optional[List[ConfigType]] = None,
        output_dir: str = "trigger_report",
        filename: str = "cross_validation",
        n_sigma: float = 3.0,
        legend_overrides: Optional[List[Optional[str]]] = None,
        formats: Tuple[str, ...] = ("png",),
        show: bool = False,
        condition: Optional[str] = None,
    ) -> Optional[str]:
        """Standalone per-fold AUC + NSB rate cross-validation plot.

        Renders the leakage-detector graph from the ``/folds`` group written by
        ``compute_statistics(folds=...)``: one row per config, gamma efficiency
        vs fold (left) and NSB rate vs fold (right), with Wilson error bars and a
        dashed fold-0 reference. A physically-honest trigger is FLAT across folds
        (efficiency invariant under camera rotation, rate invariant under an NSB
        reshuffle); a drift beyond ``n_sigma`` of fold-0's band is a leak.

        ``condition``: when the file's folds mix several NSB conditions (each
        named "<base>_<condition>" by make_rotation_folds), restrict the
        comparison to one condition's family, e.g. ``condition="medium"``.
        Needed whenever a condition with only a lone reference fold (no
        rotation/shuffle siblings, e.g. "low") is stored alongside one that
        has the full family: leaving them mixed makes fold[0] (the
        reference/band for every other fold) an arbitrary pick between two
        conditions that differ by design, not by leakage. ``None`` keeps
        every fold (default, matches prior behavior for single-condition runs).

        This writes a STANDALONE file (one per entry in ``formats``). The same
        graph is embedded automatically as a section of ``generateReport`` when
        any plotted config carries folds, so you rarely need to call this
        directly. ``configs=None`` picks every loaded file that has folds.
        Returns the first written path, or None if no config had folds.
        """
        rows = self._resolve_cv_rows(configs, legend_overrides, condition=condition)
        if not rows:
            print("plot_cross_validation: no config with a /folds group; nothing to plot.")
            return None

        fig = self._draw_cross_validation(rows, n_sigma=n_sigma)
        os.makedirs(output_dir, exist_ok=True)
        written = []
        for ext in formats:
            path = os.path.join(output_dir, f"{filename}.{ext}")
            fig.savefig(path, bbox_inches="tight", dpi=200)
            written.append(path)
        if show:
            plt.show()
        plt.close(fig)
        print(f"plot_cross_validation: wrote {', '.join(written)}")
        return written[0] if written else None

    def generateReport(
        self,
        configs: Optional[List[ConfigType]] = None,
        output_dir: str = "stat_report",
        report_name: str = "report.md",
        title: str = "StatPlotter Report",
        target_rate_hz: Optional[float] = None,
        show: bool = False,
        include_base_config: bool = False,
        legend_overrides: Optional[List[Optional[str]]] = None,
        generate_pdf: bool = True,
        pdf_name: str = "report.pdf",
        vector_plots: bool = True,
        generate_html: bool = True,
        html_name: str = "report.html",
        save_svg: bool = True,
        presentation_svg: bool = False,
        individual_rate_scan_max_points: int = 20_000,
        effective_area_emin_tev: float = EA_DEFAULT_EMIN_TEV,
        effective_area_emax_tev: float = EA_DEFAULT_EMAX_TEV,
        effective_area_expected_N: Optional[float] = None,
        effective_area_expected_slope: float = EA_DEFAULT_SLOPE,
        effective_area_a_gen_m2: float = EA_DEFAULT_A_GEN_M2,
        effective_area_nbins: int = 50,
        n_pe_x_range: Tuple[float, float] = (20, 350),
        n_pe_absolute_y_range: Tuple[float, float] = (0.0, 1.05),
        n_pe_ratio_y_range: Tuple[float, float] = (0.6, 2.05),
        n_pe_bins: int = 60,
        energy_x_range: Tuple[float, float] = (0.1, 800),
        energy_absolute_y_range: Tuple[float, float] = (0.0, 1.05),
        energy_ratio_y_range: Tuple[float, float] = (0.0, 2.05),
        energy_bins: int = 70,
        impact_distance_range: Optional[Tuple[float, float]] = None,
        impact_distance_bins: int = 40,
        cross_validation: bool = True,
        cross_validation_n_sigma: float = 3.0,
        cross_validation_condition: Optional[str] = None,
        common_folds_only: bool = True,
        gate_configs: Optional[List[Tuple[ConfigType, str]]] = None,
        gate_min_triggered: int = 20,
    ) -> str:
        """
        Generate a markdown report plus the main plots commonly used in the
        SST-1M TDScan studies.

        ``common_folds_only``: drop every requested fold that is missing from
        one config's file or ran a different sample there (see
        ``check_common_folds``); the dropped folds are printed and listed with
        the skipped configs in the report.

        ``gate_configs``: optional list of ``(config, label)``. Each config is a stats file whose
        score is a per-event pass/fail (e.g. valid Hillas parameters), holding the same events in the
        same order as the plotted configs. When given, a section shows, against n_pe, the share of
        the triggered gammas that also pass each gate (``gate_min_triggered``: bins with fewer
        triggered gammas are not drawn), once against n_pe and once against energy. Without it the report
        is unchanged.

        The report contains:
        - combined plots for the provided configurations
        - one independent trigger-rate-vs-threshold scan per configuration

        ``presentation_svg`` (requires ``save_svg``): emit the standalone
        score-quantizer ``.svg`` in a polished, slide-ready style (large type,
        filled staircase, fonts embedded as paths for Keynote/PowerPoint). The
        report PNG/PDF keep the standard style. No effect when a config has no
        score_quantizer stage.

        Returns the path of the report: the PDF when ``generate_pdf`` succeeded,
        otherwise the markdown file (always written, next to the plots).
        """
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        saved_plot_init_kwargs = dict(getattr(self, "_plot_init_kwargs", {}) or {})
        saved_queue = [dict(item) for item in getattr(self, "_queued_plots", [])]

        # Helpers stash their live figures here (keyed by absolute output path) so
        # the PDF can embed them as vector graphics (instead of the rasterized
        # PNGs) and the HTML report can inline them as zoomable SVG. The PNGs are
        # still written for the markdown report; only the PDF/HTML benefit.
        # When save_svg is on, each helper also drops a .svg next to its .png.
        need_figs = (generate_pdf and vector_plots) or generate_html or save_svg
        self._report_vector_figs = {} if need_figs else None
        self._report_save_svg = bool(save_svg)

        try:
            if configs is None:
                configs = [dict(item).get("config") for item in saved_queue if dict(item).get("config") is not None]
            else:
                configs = list(configs)

            # An entry may be a bare config (a LIST of (stage, params) tuples) or
            # ``(config, fold)`` sugar -- a plain tuple whose second element is a
            # fold name -- to plot the SAME chain under a different fold of the
            # same file (e.g. an NSB condition stored via augment.make_condition_folds).
            # A real config is always a list, so the tuple form is unambiguous.
            configs = [(c, _FOLD_UNSET) if isinstance(c, list) else tuple(c) for c in configs]

            legend_overrides = list(legend_overrides) if legend_overrides is not None else None

            if include_base_config:
                if not any(cfg == self.base_reference_config for cfg, _fold in configs):
                    configs = [(self.base_reference_config, _FOLD_UNSET)] + configs
                    if legend_overrides is not None:
                        legend_overrides = [None] + legend_overrides

            if not configs:
                raise ValueError("generateReport requires at least one configuration.")

            if legend_overrides is not None and len(legend_overrides) != len(configs):
                self._warn_once(
                    "legend-overrides-length",
                    f"legend_overrides has {len(legend_overrides)} entries but {len(configs)} "
                    "configs were provided; extra/missing entries fall back to auto labels.",
                )

            resolved_configs: List[ConfigType] = []
            skipped_configs: List[str] = []
            config_descriptions: List[Tuple[ConfigType, str, str, str, Any]] = []

            for idx, (cfg, fold_override) in enumerate(configs):
                label = self._report_config_label(cfg, index=idx)
                short_name = self._report_config_short_name(cfg, index=idx)
                if legend_overrides is not None and idx < len(legend_overrides):
                    override = legend_overrides[idx]
                    if override:
                        short_name = str(override)
                result = self.get_results(cfg)
                if result is None:
                    skipped_configs.append(f"{label}: configuration not found in stat folder")
                    continue
                slug = self._report_config_slug(cfg, idx)
                resolved_configs.append(cfg)
                config_descriptions.append((cfg, label, slug, short_name, fold_override))

            # Keep only the folds every config can be compared on (present in
            # each file, same events/n_pe) -- e.g. one simulation has low+medium,
            # another only medium: plot medium only rather than fail.
            if common_folds_only and config_descriptions:
                dropped_folds, fold_messages = self.check_common_folds(
                    [(cfg, fold) for cfg, _l, _s, _n, fold in config_descriptions])
                for msg in fold_messages:
                    print(f"[generateReport] {msg}")
                    skipped_configs.append(msg)
                if dropped_folds:
                    def _eff(fold):
                        return self._default_fold if fold is _FOLD_UNSET else fold
                    config_descriptions = [d for d in config_descriptions
                                           if _eff(d[4]) not in dropped_folds]
                    resolved_configs = [d[0] for d in config_descriptions]
                    if not resolved_configs:
                        raise ValueError(
                            "No fold is common to every configuration: " + "; ".join(fold_messages))

            if not resolved_configs:
                raise ValueError("None of the requested configurations were found in the stat folder.")

            combined_sections: List[Tuple[str, str]] = []
            report_plot_items = [
                (cfg, short_name, fold_override)
                for cfg, _label, _slug, short_name, fold_override in config_descriptions
            ]

            # Distinct fold/condition values actually present across every
            # combined plot's items -- e.g. ["rot0_original_low",
            # "rot0_original_medium"] under a COMPARE_CONDITIONS-style report.
            # More than one means every combined plot below gets faceted:
            # one panel per condition, side by side, instead of overlaying
            # every (config, condition) curve on one axes. Overlaying relied
            # on linestyle to tell conditions apart (solid vs dashed) on top
            # of color telling configs apart -- confirmed still hard to read
            # once curves sit close together. One condition per panel needs
            # only color (config), which is what every other, single-
            # condition report already uses.
            _facet_fold_order: List[Any] = []
            for _cfg, _label, _fold in report_plot_items:
                fold_key = _FOLD_UNSET if _fold is _FOLD_UNSET else _fold
                if fold_key not in _facet_fold_order:
                    _facet_fold_order.append(fold_key)
            _facet_by_condition = len(_facet_fold_order) > 1

            def add_combined_plot(section_title: str, filename: str, plot_type: str, location: str = "best", **kwargs) -> None:
                full_path = os.path.join(output_dir, filename)
                if not _facet_by_condition:
                    if self._report_render_queued_plot(
                        report_plot_items,
                        plot_type=plot_type,
                        filename=full_path,
                        show=show,
                        location=location,
                        title=section_title,
                        **kwargs,
                    ):
                        combined_sections.append((section_title, filename))
                    else:
                        skipped_configs.append(
                            f"{section_title}: not drawn (configs failed the sanity check or had no data)")
                    return

                # One full page per condition -- each keeps its own vector
                # figure (unlike a stitched raster), and each config keeps
                # the SAME color across every condition's page since
                # _active_plot_colors persists for the whole report.
                stem = os.path.splitext(filename)[0]
                ext = os.path.splitext(filename)[1] or ".png"
                for i, fold_key in enumerate(_facet_fold_order):
                    panel_items = [item for item in report_plot_items if
                                   (_FOLD_UNSET if item[2] is _FOLD_UNSET else item[2]) == fold_key]
                    condition_label = "default" if fold_key is _FOLD_UNSET else str(fold_key)
                    panel_filename = f"{stem}__{condition_label}{ext}"
                    panel_title = f"{section_title} — {condition_label}"
                    # The title must go through **kwargs (the "title" plot-init
                    # kwarg every initPlotXXX accepts), not
                    # _report_render_queued_plot's OWN separate `title=`
                    # argument: that one only back-fills via
                    # _report_style_current_figure when the axes ends up with
                    # NO title at all, and every initPlotXXX here always sets
                    # its own default title first -- so a title passed that
                    # way was silently dropped (confirmed: every panel
                    # rendered with an identical title, condition suffix
                    # never showing, before this was routed through kwargs).
                    panel_kwargs = dict(kwargs)
                    panel_kwargs["title"] = panel_title
                    if self._report_render_queued_plot(
                        panel_items,
                        plot_type=plot_type,
                        filename=os.path.join(output_dir, panel_filename),
                        show=show,
                        location=location,
                        **panel_kwargs,
                    ):
                        combined_sections.append((panel_title, panel_filename))
                    else:
                        skipped_configs.append(
                            f"{panel_title}: not drawn (configs failed the sanity check or had no data)")

                # PLUS one additional page with every condition overlaid on
                # the same axes -- color-shaded per condition (same hue per
                # config, lighter for the first condition seen, darker for
                # the next) instead of the split pages' plain per-config
                # color, since with everything on one axes color alone can
                # no longer tell two curves of the same config apart.
                overlay_filename = f"{stem}__overlay{ext}"
                overlay_title = f"{section_title} — all conditions overlaid"
                overlay_kwargs = dict(kwargs)
                overlay_kwargs["title"] = overlay_title
                self._shade_by_fold_active = True
                try:
                    if self._report_render_queued_plot(
                        report_plot_items,
                        plot_type=plot_type,
                        filename=os.path.join(output_dir, overlay_filename),
                        show=show,
                        location=location,
                        **overlay_kwargs,
                    ):
                        combined_sections.append((overlay_title, overlay_filename))
                finally:
                    self._shade_by_fold_active = False

            add_combined_plot(
                "NSB Trigger Rate vs Threshold",
                "nsb_trigger_rate_vs_threshold_all.png",
                "trigger_rate_vs_threshold",
                location="best",
                target_rate_hz=target_rate_hz,
            )
            add_combined_plot(
                "NSB Trigger Rate vs Threshold (Normalized)",
                "nsb_trigger_rate_vs_threshold_normalized.png",
                "trigger_rate_vs_threshold_normalized",
                location="best",
            )
            add_combined_plot(
                "Gamma Efficiency vs NSB Trigger Rate",
                "gamma_efficiency_vs_rate_all.png",
                "efficiency_vs_trigger_rate",
                location="upper left",
                target_rate_hz=target_rate_hz,
            )

            ea_common_kwargs: Dict[str, Any] = {
                "emin_tev": effective_area_emin_tev,
                "emax_tev": effective_area_emax_tev,
                "expected_slope": effective_area_expected_slope,
                "nbins": effective_area_nbins,
                "target_rate_hz": target_rate_hz,
            }
            if effective_area_expected_N is not None:
                ea_common_kwargs["expected_N"] = effective_area_expected_N

            if effective_area_expected_N is None and self._gamma_simulated_total(self.base_config_result) is None:
                skipped_configs.append("Effective Area: not drawn (the stats file does not say how many gamma showers were simulated: "
                                       "give effective_area_expected_N)")
            else:
                add_combined_plot(
                    "Effective Area Counts",
                    "effective_area_counts.png",
                    "effective_area_counts",
                    location="upper left",
                    **ea_common_kwargs,
                )
                add_combined_plot(
                    "Effective Area",
                    "effective_area.png",
                    "effective_area",
                    location="upper left",
                    A_gen_m2=effective_area_a_gen_m2,
                    **ea_common_kwargs,
                )
            add_combined_plot(
                "Absolute Efficiency vs Npe",
                "absolute_efficiency_npe.png",
                "absolute",
                metrics="n_pe",
                x_range=n_pe_x_range,
                y_range=n_pe_absolute_y_range,
                bins=n_pe_bins,
                target_rate_hz=target_rate_hz,
            )
            add_combined_plot(
                "Efficiency Ratio vs Npe",
                "ratio_efficiency_npe.png",
                "ratio",
                metrics="n_pe",
                x_range=n_pe_x_range,
                y_range=n_pe_ratio_y_range,
                bins=n_pe_bins,
                target_rate_hz=target_rate_hz,
            )
            add_combined_plot(
                "Absolute Efficiency vs Energy",
                "absolute_efficiency_energy.png",
                "absolute",
                metrics="energy",
                x_range=energy_x_range,
                y_range=energy_absolute_y_range,
                bins=energy_bins,
                target_rate_hz=target_rate_hz,
            )
            add_combined_plot(
                "Efficiency Ratio vs Energy",
                "ratio_efficiency_energy.png",
                "ratio",
                metrics="energy",
                x_range=energy_x_range,
                y_range=energy_ratio_y_range,
                bins=energy_bins,
                target_rate_hz=target_rate_hz,
            )

            # The same four pages (absolute / ratio, against n_pe / energy) for the other showers: protons, muons.
            read_counts = self.base_config_result
            for kind in ("proton", "muon"):
                if not read_counts.get(f"num_events_{kind}", 0):
                    continue
                self._report_kind = kind
                try:
                    ranges = {"n_pe": self._kind_range(kind, "n_pe", n_pe_x_range), "energy": self._kind_range(kind, "energy", energy_x_range)}
                    for what, plot_type, y_npe, y_energy in (("Absolute Efficiency", "absolute", n_pe_absolute_y_range, energy_absolute_y_range),
                                                              ("Efficiency Ratio", "ratio", n_pe_ratio_y_range, energy_ratio_y_range)):
                        for metric, label, y_range, nbins in (("n_pe", "Npe", y_npe, n_pe_bins), ("energy", "Energy", y_energy, energy_bins)):
                            add_combined_plot(
                                f"{kind.capitalize()}: {what} vs {label}",
                                f"{plot_type}_efficiency_{'npe' if metric == 'n_pe' else 'energy'}_{kind}.png",
                                plot_type,
                                metrics=metric,
                                x_range=ranges[metric],
                                y_range=y_range,
                                bins=nbins,
                                target_rate_hz=target_rate_hz,
                            )
                finally:
                    self._report_kind = "gamma"

            # Distributions of the whole dataset (all gamma events, trigger-independent).
            def add_distribution(section_title: str, filename: str, metric: str, x_range, bins) -> None:
                full_path = os.path.join(output_dir, filename)
                if self._render_distribution_plot(metric, x_range, bins, section_title, full_path, show):
                    combined_sections.append((section_title, filename))

            add_distribution(
                "Npe Distribution (all gamma events)",
                "distribution_npe.png", "n_pe", n_pe_x_range, n_pe_bins,
            )
            add_distribution(
                "Energy Distribution (all gamma events)",
                "distribution_energy.png", "energy", energy_x_range, energy_bins,
            )

            # ROC curve (gamma vs NSB separability) for every config.
            roc_path = os.path.join(output_dir, "roc_curves.png")
            if self._render_roc_curves(report_plot_items, roc_path, show):
                combined_sections.append(("ROC Curve (gamma vs NSB)", "roc_curves.png"))

            # Cross-validation (per-fold leakage) -- only when a config carries a
            # /folds group. One row per UNIQUE underlying trigger config:
            # gamma efficiency + NSB rate vs fold with Wilson bars; flat = no
            # leak. Embedded as a report section (no standalone file).
            #
            # config_descriptions has one entry per (config, fold) pair --
            # under COMPARE_CONDITIONS-style reports the SAME config appears
            # once per condition (e.g. PATCH7 under "low" and again under
            # "medium"). get_results() matches on the config alone (folds
            # live inside one file, not one file per fold), so passing every
            # entry through unchanged would read and draw the identical
            # /folds group twice under two different labels. Dedup to one
            # row per unique config here.
            if cross_validation:
                seen_cv_keys: set = set()
                cv_configs: List[ConfigType] = []
                cv_labels: List[Optional[str]] = []
                for cfg, _label, _slug, short_name, _fold in config_descriptions:
                    key = self._config_color_key(cfg)
                    if key in seen_cv_keys:
                        continue
                    seen_cv_keys.add(key)
                    cv_configs.append(cfg)
                    cv_labels.append(short_name)
                cv_rows = self._resolve_cv_rows(cv_configs, cv_labels, condition=cross_validation_condition)
                # one page per run (every fold, raw values) ...
                for i, row in enumerate(cv_rows):
                    cv_file = f"cross_validation_{i + 1}.png" if len(cv_rows) > 1 else "cross_validation.png"
                    if self._render_cv_rows([row], os.path.join(output_dir, cv_file), show, n_sigma=cross_validation_n_sigma):
                        combined_sections.append((f"Cross-Validation -- {row[0]}", cv_file))
                # ... and one page with every run, in sigma
                if len(cv_rows) > 1 and self._render_cv_rows(
                        cv_rows, os.path.join(output_dir, "cross_validation_all.png"), show,
                        n_sigma=cross_validation_n_sigma, overlay=True):
                    combined_sections.append(("Cross-Validation -- all runs (deviation from fold 0, in sigma)", "cross_validation_all.png"))

            # n_pe vs energy correlation (whole gamma sample).
            npe_energy_path = os.path.join(output_dir, "npe_vs_energy.png")
            if self._render_npe_vs_energy(energy_x_range, n_pe_x_range, npe_energy_path, show):
                combined_sections.append(("n_pe vs Energy (all gamma events)", "npe_vs_energy.png"))

            # Trigger efficiency vs impact distance (overlay of all configs).
            if impact_distance_range is None:
                impact_distance_range = self._auto_impact_distance_range()
            impact_path = os.path.join(output_dir, "efficiency_vs_impact_distance.png")
            if self._render_efficiency_vs_impact_distance(
                report_plot_items, target_rate_hz, impact_distance_range, impact_distance_bins,
                impact_path, show,
            ):
                combined_sections.append(("Gamma Efficiency vs Impact Distance", "efficiency_vs_impact_distance.png"))

            # Protons and muons next to the gammas: efficiency against the NSB rate (all on one axes) and against the energy.
            for _fn, _title, _render in (
                ("particle_efficiency_vs_rate.png", "Efficiency of Gammas, Protons and Muons vs NSB Rate", self._render_particle_efficiency_vs_rate),
                ("particle_efficiency_vs_energy.png", "Efficiency of Gammas, Protons and Muons vs Energy",
                 lambda *a: self._render_particle_efficiency_vs_energy(*a, metric="energy", x_range=energy_x_range)),
                ("particle_efficiency_vs_npe.png", "Efficiency of Gammas, Protons and Muons vs n_pe",
                 lambda *a: self._render_particle_efficiency_vs_energy(*a, metric="n_pe", x_range=n_pe_x_range)),
                ("particle_ratio_vs_rate.png", "Efficiency Ratio to the Base Trigger vs NSB Rate (Gammas, Protons, Muons)", self._render_particle_ratio_vs_rate),
                ("particle_ratio_vs_energy.png", "Efficiency Ratio to the Base Trigger vs Energy (Gammas, Protons, Muons)",
                 lambda *a: self._render_particle_ratio_vs_energy(*a, metric="energy", x_range=energy_x_range)),
                ("particle_ratio_vs_npe.png", "Efficiency Ratio to the Base Trigger vs n_pe (Gammas, Protons, Muons)",
                 lambda *a: self._render_particle_ratio_vs_energy(*a, metric="n_pe", x_range=n_pe_x_range)),
            ):
                if _render(report_plot_items, target_rate_hz, os.path.join(output_dir, _fn), show):
                    combined_sections.append((_title, _fn))

            # Share of the triggered gammas that also pass each gate (optional).
            if gate_configs:
                for entry in gate_configs:
                    if not (isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], list) and isinstance(entry[1], str)):
                        raise ValueError("gate_configs must be a list of (config, label) pairs, e.g. [(CONFIG_VALID, 'valid Hillas')].")
                gate_notes: List[str] = []
                for metric, suffix, title_suffix, x_range, nbins in (
                    ("n_pe", "npe", "Npe", n_pe_x_range, n_pe_bins),
                    ("energy", "energy", "Energy", energy_x_range, energy_bins),
                ):
                    gate_file = f"gate_share_{suffix}.png"
                    if self._render_gate_share(
                        report_plot_items, list(gate_configs), target_rate_hz, x_range, nbins,
                        gate_min_triggered, os.path.join(output_dir, gate_file), show, gate_notes, metric=metric,
                    ):
                        combined_sections.append((f"Share of Triggered Gammas Passing the Gate vs {title_suffix}", gate_file))
                    else:
                        gate_notes.append(f"Gate share vs {title_suffix}: not drawn (no gate could be read, see above)")
                skipped_configs.extend(n for n in dict.fromkeys(gate_notes) if n not in skipped_configs)

            # Per-config: pre-threshold score distribution (gamma vs NSB) + 2D efficiency map.
            for _idx, (cfg, _label, slug, short_name, fold_override) in enumerate(config_descriptions):
                self._apply_fold_override(fold_override)
                quantizer_fn = f"score_quantizer_{slug}.png"
                if self._render_score_quantizer(
                    cfg, short_name, os.path.join(output_dir, quantizer_fn), show,
                    presentation_svg=presentation_svg,
                ):
                    combined_sections.append((f"Score Quantizer — {short_name}", quantizer_fn))

                score_fn = f"score_distribution_{slug}.png"
                if self._render_score_distribution(
                    cfg, short_name, target_rate_hz, os.path.join(output_dir, score_fn), show,
                ):
                    combined_sections.append((f"Score Distribution — {short_name}", score_fn))

                map_fn = f"efficiency_map_{slug}.png"
                if self._render_efficiency_map_energy_impact(
                    cfg, short_name, target_rate_hz, energy_x_range, impact_distance_range,
                    os.path.join(output_dir, map_fn), show,
                ):
                    combined_sections.append((f"Efficiency Map (E × impact distance) — {short_name}", map_fn))

            individual_sections: List[Tuple[str, str]] = []
            for idx, (cfg, label, slug, short_name, fold_override) in enumerate(config_descriptions):
                self._apply_fold_override(fold_override)
                result = self.get_results(cfg)
                if result is None:
                    continue
                if not result.get("has_pre_threshold_score", False):
                    skipped_configs.append(f"{label}: no '{PRE_THRESHOLD_SCORE_DATASET}' dataset, skipped individual trigger-rate plot")
                    continue

                filename = f"trigger_rate_vs_threshold_{slug}.png"
                full_path = os.path.join(output_dir, filename)
                with self._report_style_context():
                    plt.close("all")
                    self.initPlotTriggerRateVsThreshold(
                        title=f"NSB Trigger Rate vs Threshold\n{short_name}",
                    )
                    self.addPlotTriggerRateVsThreshold(
                        to_compare_config=cfg,
                        label=short_name,
                        target_rate_hz=target_rate_hz,
                        max_points=individual_rate_scan_max_points,
                        draw_target_rate_line=True,
                        draw_target_threshold_line=True,
                    )
                    self._report_style_current_figure()
                    self._report_stash_vector_figure(full_path)
                    self._apply_title_policy()
                    plt.gcf().savefig(full_path, bbox_inches="tight", dpi=320)
                    if show:
                        plt.show()
                    plt.close("all")
                if os.path.exists(full_path):
                    individual_sections.append((label, filename))
                else:
                    skipped_configs.append(f"{label}: failed to generate individual trigger-rate plot")

            report_path = os.path.join(output_dir, report_name)
            with open(report_path, "w", encoding="utf-8") as fh:
                fh.write(f"# {title}\n\n")
                fh.write(f"- Stat folder: `{self.stat_folder}`\n")
                fh.write(f"- Base reference config: `{self.base_reference_config}`\n")
                if target_rate_hz is not None:
                    fh.write(f"- Target rate: `{float(target_rate_hz):.1f} Hz`\n")
                fh.write("\n")

                fh.write("## Configurations\n\n")
                for idx, (_cfg, label, slug, short_name, fold_override) in enumerate(config_descriptions, start=1):
                    fname = os.path.basename(str((self.get_results(_cfg) or {}).get("_filename") or slug))
                    fold_txt = f", fold: `{fold_override}`" if fold_override not in (_FOLD_UNSET, None) else ""
                    fh.write(f"{idx}. `{short_name}` — file: `{fname}`{fold_txt}\n")
                    for si, (stage, detail) in enumerate(self._report_chain_lines(_cfg), start=1):
                        fh.write(f"   - Stage {si} — `{stage}`: {detail}\n")
                fh.write("\n")

                fh.write("## Combined Plots\n\n")
                for section_title, filename in combined_sections:
                    fh.write(f"### {section_title}\n\n")
                    fh.write(f"![{section_title}]({filename})\n\n")

                fh.write("## Individual Trigger Rate Scans\n\n")
                for label, filename in individual_sections:
                    fh.write(f"### {label}\n\n")
                    fh.write(f"![{label}]({filename})\n\n")

                if skipped_configs:
                    fh.write("## Skipped Items\n\n")
                    for item in skipped_configs:
                        fh.write(f"- {item}\n")
                    fh.write("\n")

            # HTML must be built before the PDF: the PDF renderer pops figures
            # out of the stash as it embeds them.
            if generate_html:
                html_path = os.path.join(output_dir, html_name)
                try:
                    self._render_report_html(
                        html_path=html_path,
                        output_dir=output_dir,
                        title=title,
                        target_rate_hz=target_rate_hz,
                        config_descriptions=config_descriptions,
                        combined_sections=combined_sections,
                        individual_sections=individual_sections,
                        skipped_configs=skipped_configs,
                        vector_figs=self._report_vector_figs,
                    )
                except Exception as exc:  # pragma: no cover - HTML is best-effort
                    self._warn_once(
                        "report-html-failed",
                        f"Failed to render HTML report ({exc!r}); other formats still available.",
                    )

            if generate_pdf:
                pdf_path = os.path.join(output_dir, pdf_name)
                try:
                    self._render_report_pdf(
                        pdf_path=pdf_path,
                        output_dir=output_dir,
                        title=title,
                        target_rate_hz=target_rate_hz,
                        config_descriptions=config_descriptions,
                        combined_sections=combined_sections,
                        individual_sections=individual_sections,
                        skipped_configs=skipped_configs,
                        vector_figs=self._report_vector_figs,
                    )
                    return pdf_path
                except Exception as exc:  # pragma: no cover - PDF is best-effort
                    self._warn_once(
                        "report-pdf-failed",
                        f"Failed to render PDF report ({exc!r}); markdown report still available.",
                    )

            return report_path
        finally:
            self._plot_init_kwargs = saved_plot_init_kwargs
            self._queued_plots = saved_queue
            # Drop any figures still held by the vector-plot stash so they don't
            # linger in memory after the report is built.
            stale_figs = getattr(self, "_report_vector_figs", None)
            if stale_figs:
                for _fig in stale_figs.values():
                    try:
                        plt.close(_fig)
                    except Exception:
                        pass
            self._report_vector_figs = None
            self._report_save_svg = False
            self._apply_fold_override()   # back to the constructor's fold

    def generate_report(self, *args, **kwargs):
        """Alias of :meth:`generateReport`."""
        return self.generateReport(*args, **kwargs)

    def _render_report_pdf(
        self,
        *,
        pdf_path: str,
        output_dir: str,
        title: str,
        target_rate_hz: Optional[float],
        config_descriptions: List[Tuple[ConfigType, str, str, str, Any]],
        combined_sections: List[Tuple[str, str]],
        individual_sections: List[Tuple[str, str]],
        skipped_configs: List[str],
        vector_figs: Optional[Dict[str, "plt.Figure"]] = None,
    ) -> None:
        """Render a clean, self-contained PDF bundling the report metadata and plots.

        Plot pages are embedded as vector graphics whenever the live Matplotlib
        figure is available in ``vector_figs`` (keyed by absolute output path) —
        sharp at any zoom, like the score-quantizer transfer-function inset. When
        a figure is not stashed (vector mode off, or the plot was produced
        elsewhere), the page falls back to the rasterized PNG written by
        generateReport, so styling stays identical either way.
        """
        vector_figs = vector_figs or {}
        import datetime
        import textwrap
        from matplotlib.backends.backend_pdf import PdfPages

        # A4 landscape (inches) - plots are wide, so landscape reads best.
        page_w, page_h = 11.69, 8.27
        ink = "#2f2f2f"
        muted = "#6b6b6b"
        accent = "#2E91E5"
        paper = "#fbfbf8"

        def _new_page() -> "plt.Figure":
            fig = plt.figure(figsize=(page_w, page_h), facecolor=paper)
            return fig

        with PdfPages(pdf_path) as pdf:
            # ---------- Cover / metadata page ----------
            fig = _new_page()
            fig.text(0.06, 0.93, title, fontsize=26, fontweight="bold", color=ink, va="top")
            fig.text(
                0.06, 0.875,
                datetime.datetime.now().strftime("Generated %Y-%m-%d %H:%M"),
                fontsize=11, color=muted, va="top",
            )
            fig.add_artist(
                plt.Line2D([0.06, 0.94], [0.855, 0.855], color=accent, linewidth=2.0, transform=fig.transFigure)
            )

            meta_lines = [
                ("Stat folder", str(self.stat_folder)),
                ("Base reference config", self._report_config_short_name(self.base_reference_config, index=-1)),
                ("Configurations", str(len(config_descriptions))),
            ]
            if target_rate_hz is not None:
                meta_lines.append(("Target NSB rate", f"{float(target_rate_hz):,.0f} Hz"))
            counts_line = self._format_counts_line()
            if counts_line:
                meta_lines.append(("Event counts", counts_line))

            y = 0.81
            for key, value in meta_lines:
                fig.text(0.06, y, f"{key}", fontsize=11, fontweight="bold", color=ink, va="top")
                fig.text(0.30, y, value, fontsize=11, color=ink, va="top")
                y -= 0.038

            # Configurations table
            y -= 0.02
            fig.text(0.06, y, "Configurations", fontsize=14, fontweight="bold", color=ink, va="top")
            y -= 0.015

            col_x = [0.06, 0.11, 0.42]
            headers = ["#", "Legend", "File"]
            header_y = y - 0.025
            for hx, htext in zip(col_x, headers):
                fig.text(hx, header_y, htext, fontsize=10, fontweight="bold", color=muted, va="top")
            fig.add_artist(
                plt.Line2D([0.06, 0.94], [header_y - 0.012, header_y - 0.012],
                           color="#d9d3c7", linewidth=1.0, transform=fig.transFigure)
            )

            row_y = header_y - 0.028
            row_step = 0.030
            for idx, (_cfg, label, slug, short_name, _fold) in enumerate(config_descriptions, start=1):
                if row_y < 0.06:
                    pdf.savefig(fig, facecolor=paper)
                    plt.close(fig)
                    fig = _new_page()
                    fig.text(0.06, 0.93, "Configurations (cont.)", fontsize=16, fontweight="bold", color=ink, va="top")
                    row_y = 0.88
                color = self._get_config_plot_color(_cfg)
                fname = os.path.basename(str((self.get_results(_cfg) or {}).get("_filename") or slug))
                fname_disp = fname if len(fname) <= 95 else fname[:94] + "…"
                fig.text(col_x[0], row_y, str(idx), fontsize=9, color=ink, va="top")
                fig.text(col_x[1], row_y, str(short_name)[:34], fontsize=8, fontweight="bold", color=color, va="top")
                fig.text(col_x[2], row_y, fname_disp, fontsize=7, color=muted, va="top", family="monospace")
                row_y -= row_step

            pdf.savefig(fig, facecolor=paper)
            plt.close(fig)

            # ---------- Trigger chain details (incl. tdscan weights) ----------
            details_title = "Trigger Chain Details"
            fig = _new_page()
            fig.text(0.06, 0.93, details_title, fontsize=18, fontweight="bold", color=ink, va="top")
            dy = 0.86
            legend_step = 0.030
            line_step = 0.022
            plot_w, plot_h = 0.28, 0.13

            def _new_details_page():
                nonlocal fig, dy
                pdf.savefig(fig, facecolor=paper)
                plt.close(fig)
                fig = _new_page()
                fig.text(0.06, 0.93, details_title + " (cont.)", fontsize=16,
                         fontweight="bold", color=ink, va="top")
                dy = 0.86

            for idx, (_cfg, _label, _slug, short_name, _fold) in enumerate(config_descriptions, start=1):
                # Resolve the stored chain to find a score_quantizer (for the inset).
                stored_chain = (self.get_results(_cfg) or {}).get("trigger_chain") or _cfg
                sq_edges = None
                for stage, raw in stored_chain:
                    if str(stage).lower() == "score_quantizer":
                        sq_edges = (self._as_mapping(raw) or {}).get("edges")
                        break

                # Keep text clear of the inset when one is drawn.
                wrap_width = 84 if sq_edges else 110
                render_lines = []
                for si, (stage, detail) in enumerate(self._report_chain_lines(_cfg), start=1):
                    wrapped = textwrap.wrap(f"Stage {si}: {stage}: {detail}", width=wrap_width) or [""]
                    for j, line in enumerate(wrapped):
                        render_lines.append(("         " if j else "  ") + line)

                text_height = legend_step + line_step * len(render_lines)
                block_height = max(text_height, (plot_h + 0.03) if sq_edges else 0.0) + 0.014

                # Keep each config block (and its inset) together on one page.
                if dy - block_height < 0.05:
                    _new_details_page()

                block_top = dy
                color = self._get_config_plot_color(_cfg)
                fig.text(0.06, dy, f"{idx}. {short_name}", fontsize=11, fontweight="bold",
                         color=color, va="top")
                dy -= legend_step
                for line in render_lines:
                    fig.text(0.07, dy, line, fontsize=8, color=ink, va="top", family="monospace")
                    dy -= line_step

                if sq_edges:
                    self._draw_score_quantizer_inset(
                        fig, sq_edges,
                        rect=[0.64, block_top - plot_h, plot_w, plot_h],
                        color=color, ink=ink, muted=muted,
                    )

                dy = block_top - block_height
            pdf.savefig(fig, facecolor=paper)
            plt.close(fig)

            # ---------- One page per plot ----------
            def _vector_page(section_title: str, fig: "plt.Figure") -> bool:
                """Embed a live Matplotlib figure as vector graphics (no rasterizing).

                Mirrors the score-quantizer inset path: the figure's artists are
                drawn straight onto the PDF page, so the plot stays sharp at any
                zoom. The figure's axes are nudged down into a reserved band (as
                the rasterized image page did with its [.., 0.88] sub-axes) so the
                section-title banner clears the plot's own title.
                """
                try:
                    fig.set_size_inches(page_w, page_h)
                    fig.set_facecolor(paper)
                    # Reserve a top band for the section banner by scaling every
                    # axes down in y (keeps main axes + colorbar aligned).
                    band = 0.10
                    scale = 1.0 - band
                    for ax in fig.axes:
                        p = ax.get_position()
                        ax.set_position([p.x0, p.y0 * scale, p.width, p.height * scale])
                    fig.suptitle(section_title, fontsize=16, fontweight="bold", color=ink,
                                 y=1.0 - band / 2.0)
                    pdf.savefig(fig, facecolor=paper)
                    return True
                except Exception:
                    return False
                finally:
                    plt.close(fig)

            def _image_page(section_title: str, filename: str) -> None:
                full_path = filename if os.path.isabs(filename) else os.path.join(output_dir, filename)
                # Prefer the stashed live figure (vector); fall back to the PNG.
                vec_fig = vector_figs.pop(os.path.abspath(full_path), None)
                if vec_fig is not None and _vector_page(section_title, vec_fig):
                    return
                if not os.path.exists(full_path):
                    return
                fig = _new_page()
                fig.suptitle(section_title, fontsize=16, fontweight="bold", color=ink, y=0.97)
                ax = fig.add_axes([0.03, 0.03, 0.94, 0.88])
                ax.axis("off")
                try:
                    img = plt.imread(full_path)
                    ax.imshow(img)
                except Exception:
                    ax.text(0.5, 0.5, f"(could not load {os.path.basename(full_path)})",
                            ha="center", va="center", color=muted)
                pdf.savefig(fig, facecolor=paper)
                plt.close(fig)

            for section_title, filename in combined_sections:
                _image_page(section_title, filename)

            for label, filename in individual_sections:
                _image_page(f"Trigger Rate Scan — {label}", filename)

            # ---------- Skipped items ----------
            if skipped_configs:
                fig = _new_page()
                fig.text(0.06, 0.93, "Skipped Items", fontsize=18, fontweight="bold", color=ink, va="top")
                yy = 0.86
                for item in skipped_configs:
                    for line in textwrap.wrap(str(item), width=110) or [""]:
                        fig.text(0.06, yy, f"• {line}" if line else "", fontsize=10, color=ink, va="top")
                        yy -= 0.028
                        if yy < 0.06:
                            pdf.savefig(fig, facecolor=paper)
                            plt.close(fig)
                            fig = _new_page()
                            yy = 0.93
                pdf.savefig(fig, facecolor=paper)
                plt.close(fig)

            info = pdf.infodict()
            info["Title"] = title
            info["Creator"] = "StatPlotter.generateReport"
            info["CreationDate"] = datetime.datetime.now()

    @staticmethod
    def _figure_to_inline_svg(fig: "plt.Figure", uid: str, paper: str = "#fbfbf8") -> Optional[str]:
        """Serialize a Matplotlib figure to a standalone, inline-able SVG string.

        Every internal id (clipPaths, glyph defs, ...) is prefixed with ``uid``
        so many figures can share one HTML document without id collisions, and
        the outer <svg> is made responsive (width:100%, height auto) so the
        browser can scale it crisply — it stays vector, exactly like the PDF.
        """
        import io as _io
        import re as _re

        buf = _io.StringIO()
        try:
            fig.savefig(buf, format="svg", bbox_inches="tight", facecolor=paper)
        except Exception:
            return None
        svg = buf.getvalue()

        # Drop the XML/doctype preamble; keep from the first <svg ...> tag on.
        start = svg.find("<svg")
        if start == -1:
            return None
        svg = svg[start:]

        # Namespace every id and the references to it (url(#id), href="#id").
        ids = set(_re.findall(r'id="([^"]+)"', svg))
        for old in sorted(ids, key=len, reverse=True):
            new = f"{uid}-{old}"
            svg = svg.replace(f'id="{old}"', f'id="{new}"')
            svg = svg.replace(f'#{old}"', f'#{new}"')
            svg = svg.replace(f'url(#{old})', f'url(#{new})')

        # Make the root <svg> responsive: keep the viewBox (set by Matplotlib),
        # but let width/height be driven by the container/zoom transform.
        m = _re.search(r"<svg[^>]*>", svg)
        if m:
            head = m.group(0)
            vb = _re.search(r'viewBox="([^"]+)"', head)
            if vb is None:
                # Synthesize a viewBox from the pt width/height if needed.
                w = _re.search(r'width="([\d.]+)pt"', head)
                h = _re.search(r'height="([\d.]+)pt"', head)
                if w and h:
                    head2 = head[:-1] + f' viewBox="0 0 {w.group(1)} {h.group(1)}">'
                    svg = svg.replace(head, head2, 1)
                    head = head2
            # Strip fixed pt width/height so CSS controls the rendered size.
            head_new = _re.sub(r'\s(width|height)="[\d.]+pt"', "", head)
            head_new = head_new.replace("<svg", '<svg class="plot-svg" preserveAspectRatio="xMidYMid meet"', 1)
            svg = svg.replace(head, head_new, 1)
        return svg

    def _render_report_html(
        self,
        *,
        html_path: str,
        output_dir: str,
        title: str,
        target_rate_hz: Optional[float],
        config_descriptions: List[Tuple[ConfigType, str, str, str, Any]],
        combined_sections: List[Tuple[str, str]],
        individual_sections: List[Tuple[str, str]],
        skipped_configs: List[str],
        vector_figs: Optional[Dict[str, "plt.Figure"]] = None,
    ) -> None:
        """Render a single self-contained, interactive HTML report.

        Each plot is inlined as a zoomable SVG (vector, pixel-for-pixel like the
        PDF — heatmap meshes included). A small dependency-free script adds
        scroll-to-zoom, drag-to-pan and double-click-to-reset per figure, plus a
        sticky table of contents. No server, no external assets, no JS libs.
        """
        import datetime
        import html as _html

        vector_figs = vector_figs or {}
        paper = "#fbfbf8"

        def esc(text: Any) -> str:
            return _html.escape(str(text))

        # ---- Assemble the same metadata the PDF cover shows. ----
        meta_lines: List[Tuple[str, str]] = [
            ("Stat folder", str(self.stat_folder)),
            ("Base reference config", self._report_config_short_name(self.base_reference_config, index=-1)),
            ("Configurations", str(len(config_descriptions))),
        ]
        if target_rate_hz is not None:
            meta_lines.append(("Target NSB rate", f"{float(target_rate_hz):,.0f} Hz"))
        counts_line = self._format_counts_line()
        if counts_line:
            meta_lines.append(("Event counts", counts_line))

        # ---- Collect the sections in the same order as the PDF. ----
        # Each entry: (anchor_id, nav_label, full_title, kind, payload)
        sections: List[Tuple[str, str, str, str, Any]] = []
        idx = 0

        def add_plot_section(full_title: str, filename: str) -> None:
            nonlocal idx
            full_path = filename if os.path.isabs(filename) else os.path.join(output_dir, filename)
            anchor = f"sec{idx}"
            fig = vector_figs.get(os.path.abspath(full_path))
            svg = self._figure_to_inline_svg(fig, anchor, paper=paper) if fig is not None else None
            if svg is None:
                # Fall back to the PNG (relative link) if no live figure exists.
                rel = os.path.relpath(full_path, output_dir)
                sections.append((anchor, full_title, full_title, "img", rel))
            else:
                sections.append((anchor, full_title, full_title, "svg", svg))
            idx += 1

        for section_title, filename in combined_sections:
            add_plot_section(section_title, filename)
        for label, filename in individual_sections:
            add_plot_section(f"Trigger Rate Scan — {label}", filename)

        # ---- Trigger-chain details (text + score-quantizer note). ----
        detail_rows: List[str] = []
        for cfg_i, (_cfg, _label, _slug, short_name, _fold) in enumerate(config_descriptions, start=1):
            color = self._get_config_plot_color(_cfg)
            lines_html = "".join(
                f'<div class="chain-line">Stage {si}: <b>{esc(stage)}</b>: {esc(detail)}</div>'
                for si, (stage, detail) in enumerate(self._report_chain_lines(_cfg), start=1)
            )
            detail_rows.append(
                f'<div class="cfg-block">'
                f'<div class="cfg-head" style="color:{esc(color)}">{cfg_i}. {esc(short_name)}</div>'
                f'{lines_html}</div>'
            )
        details_html = "".join(detail_rows)

        # ---- Build the navigation (table of contents). ----
        nav_items = ['<a href="#top">Overview</a>',
                     '<a href="#details">Trigger Chain Details</a>']
        nav_items += [f'<a href="#{anchor}">{esc(nav_label)}</a>'
                      for anchor, nav_label, _t, _k, _p in sections]
        if skipped_configs:
            nav_items.append('<a href="#skipped">Skipped Items</a>')
        nav_html = "\n".join(nav_items)

        # ---- Build the plot sections. ----
        body_parts: List[str] = []
        for anchor, _nav_label, full_title, kind, payload in sections:
            if kind == "svg":
                fig_html = (
                    f'<div class="plot-stage" tabindex="0">'
                    f'<div class="plot-pan">{payload}</div>'
                    f'<div class="plot-hint">scroll = zoom · drag = pan · double-click = reset</div>'
                    f'</div>'
                )
            else:  # img fallback
                fig_html = f'<div class="plot-stage"><img src="{esc(payload)}" alt="{esc(full_title)}"></div>'
            body_parts.append(
                f'<section id="{anchor}" class="plot-section">'
                f'<h2>{esc(full_title)}</h2>{fig_html}</section>'
            )
        sections_html = "\n".join(body_parts)

        meta_html = "".join(
            f'<div class="meta-row"><span class="meta-key">{esc(k)}</span>'
            f'<span class="meta-val">{esc(v)}</span></div>'
            for k, v in meta_lines
        )

        skipped_html = ""
        if skipped_configs:
            items = "".join(f"<li>{esc(it)}</li>" for it in skipped_configs)
            skipped_html = (
                f'<section id="skipped" class="plot-section">'
                f'<h2>Skipped Items</h2><ul class="skipped">{items}</ul></section>'
            )

        generated = datetime.datetime.now().strftime("Generated %Y-%m-%d %H:%M")

        html_doc = self._HTML_REPORT_TEMPLATE.format(
            title=esc(title),
            generated=esc(generated),
            nav=nav_html,
            meta=meta_html,
            details=details_html,
            sections=sections_html,
            skipped=skipped_html,
        )
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(html_doc)

    # Self-contained HTML shell: layout + per-figure pan/zoom, no external assets.
    # Doubled braces survive str.format(); placeholders are {title}, {nav}, etc.
    _HTML_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ --paper:#fbfbf8; --ink:#2f2f2f; --muted:#6b6b6b; --accent:#2E91E5; --line:#e3ddd0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink);
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  #layout {{ display:flex; align-items:flex-start; }}
  nav {{ position:sticky; top:0; align-self:flex-start; height:100vh; overflow-y:auto;
         width:280px; min-width:280px; padding:18px 14px; border-right:1px solid var(--line);
         background:#f4f1ea; }}
  nav .nav-title {{ font-weight:700; font-size:15px; margin-bottom:10px; }}
  nav a {{ display:block; padding:4px 8px; margin:1px 0; color:var(--ink); text-decoration:none;
           font-size:12.5px; border-radius:5px; line-height:1.3; }}
  nav a:hover {{ background:#e7e2d6; }}
  nav a.active {{ background:var(--accent); color:#fff; }}
  main {{ flex:1; min-width:0; padding:26px 34px 80px; max-width:1180px; margin:0 auto; }}
  header h1 {{ margin:0 0 4px; font-size:28px; }}
  header .sub {{ color:var(--muted); font-size:13px; margin-bottom:6px; }}
  .rule {{ height:2px; background:var(--accent); border:0; margin:10px 0 22px; }}
  .meta-grid {{ display:grid; grid-template-columns:max-content 1fr; gap:4px 18px; margin-bottom:14px; }}
  .meta-row {{ display:contents; }}
  .meta-key {{ font-weight:700; }}
  .meta-val {{ color:var(--ink); word-break:break-word; }}
  h2 {{ font-size:18px; margin:30px 0 10px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  .cfg-block {{ margin:0 0 14px; }}
  .cfg-head {{ font-weight:700; font-size:14px; }}
  .chain-line {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
                 font-size:12px; color:var(--ink); margin-left:14px; }}
  .plot-section {{ scroll-margin-top:12px; }}
  .plot-stage {{ position:relative; border:1px solid var(--line); border-radius:8px;
                 background:var(--paper); overflow:hidden; box-shadow:0 1px 3px rgba(0,0,0,.06); }}
  .plot-pan {{ width:100%; transform-origin:0 0; cursor:grab; will-change:transform; }}
  .plot-pan:active {{ cursor:grabbing; }}
  .plot-svg {{ display:block; width:100%; height:auto; }}
  .plot-stage img {{ display:block; width:100%; height:auto; }}
  .plot-hint {{ position:absolute; top:8px; right:10px; font-size:11px; color:var(--muted);
                background:rgba(251,251,248,.85); padding:2px 8px; border-radius:10px;
                border:1px solid var(--line); pointer-events:none; opacity:0; transition:opacity .15s; }}
  .plot-stage:hover .plot-hint {{ opacity:1; }}
  ul.skipped {{ font-size:13px; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:40px; }}
</style>
</head>
<body>
<div id="layout">
  <nav>
    <div class="nav-title">{title}</div>
    {nav}
  </nav>
  <main>
    <header id="top">
      <h1>{title}</h1>
      <div class="sub">{generated} · interactive · scroll to zoom, drag to pan, double-click to reset</div>
      <hr class="rule">
      <div class="meta-grid">{meta}</div>
    </header>
    <section id="details" class="plot-section">
      <h2>Trigger Chain Details</h2>
      {details}
    </section>
    {sections}
    {skipped}
    <footer>Generated by StatPlotter.generateReport — plots are inline SVG (vector, zoomable).</footer>
  </main>
</div>
<script>
(function() {{
  // Per-figure pan/zoom on the inline SVG. Pure DOM, no dependencies.
  document.querySelectorAll('.plot-stage').forEach(function(stage) {{
    var pan = stage.querySelector('.plot-pan');
    if (!pan) return;
    var scale = 1, tx = 0, ty = 0, dragging = false, sx = 0, sy = 0;
    var MIN = 1, MAX = 40;
    function apply() {{ pan.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')'; }}
    function reset() {{ scale = 1; tx = 0; ty = 0; apply(); }}
    stage.addEventListener('wheel', function(e) {{
      e.preventDefault();
      var rect = pan.getBoundingClientRect();
      var ox = e.clientX - rect.left, oy = e.clientY - rect.top;   // pointer in content space
      var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      var ns = Math.min(MAX, Math.max(MIN, scale * factor));
      factor = ns / scale;
      // keep the point under the cursor fixed
      tx -= ox * (factor - 1);
      ty -= oy * (factor - 1);
      scale = ns;
      if (scale <= MIN + 1e-3) {{ reset(); }} else {{ apply(); }}
    }}, {{ passive: false }});
    stage.addEventListener('mousedown', function(e) {{
      if (e.button !== 0) return;
      dragging = true; sx = e.clientX - tx; sy = e.clientY - ty; e.preventDefault();
    }});
    window.addEventListener('mousemove', function(e) {{
      if (!dragging) return;
      tx = e.clientX - sx; ty = e.clientY - sy; apply();
    }});
    window.addEventListener('mouseup', function() {{ dragging = false; }});
    stage.addEventListener('dblclick', function(e) {{ e.preventDefault(); reset(); }});
  }});

  // Scroll-spy: highlight the nav link of the section in view.
  var links = Array.prototype.slice.call(document.querySelectorAll('nav a'));
  var byId = {{}};
  links.forEach(function(a) {{ byId[a.getAttribute('href').slice(1)] = a; }});
  var targets = Object.keys(byId)
    .map(function(id) {{ return document.getElementById(id); }})
    .filter(Boolean);
  if ('IntersectionObserver' in window && targets.length) {{
    var obs = new IntersectionObserver(function(entries) {{
      entries.forEach(function(en) {{
        if (en.isIntersecting) {{
          links.forEach(function(a) {{ a.classList.remove('active'); }});
          var a = byId[en.target.id];
          if (a) a.classList.add('active');
        }}
      }});
    }}, {{ rootMargin: '-10% 0px -80% 0px', threshold: 0 }});
    targets.forEach(function(t) {{ obs.observe(t); }});
  }}
}})();
</script>
</body>
</html>
"""

    def initPlotAbsolute(self, title: str = "", metrics: str = "n_pe", mode: str = "efficiency",
                        x_range=None, y_range=None, bins: int = 50,
                        target_rate_hz: Optional[float] = None,
                        score_threshold: Optional[float] = None):
        """Start the figure "efficiency against a metric": ``metrics`` is ``"n_pe"`` or ``"energy"`` (logarithmic axis), ``bins`` the number of bins, ``x_range`` /
        ``y_range`` the axes. Add the chains with :meth:`addPlotAbsolute`, finish with :meth:`showPlot`. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring).
        """
        self._reset_custom_legend_state()
        self.x_range = x_range
        self.metrics = self._normalize_metric_name(metrics)
        self.nbins = bins
        self.mode = mode
        self.target_rate_hz = target_rate_hz
        self.score_threshold = score_threshold

        plt.figure(figsize=self._figsize((17, 7)), constrained_layout=True)
        counts_line = self._format_counts_line()
        base_title = self._generate_title_config_text(
            self.base_reference_config,
            result=self.base_config_result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
            include_threshold=True,
        )
        if mode == "efficiency":
            title_parts = [title, "Efficiency Absolute", counts_line]
        else:
            title_parts = [title, f"Metric: {mode}  Base: {base_title}", counts_line]
        plt.title("\n".join([p for p in title_parts if p]))

        # base trigger rate
        if isinstance(self.base_config_result.get("trigger_rate"), tuple):
            self.base_ref_trigger_rate = self.base_config_result["trigger_rate"][0]
            self.base_ref_trigger_rate_std = self.base_config_result["trigger_rate"][1]
        else:
            self.base_ref_trigger_rate = self.base_config_result.get("trigger_rate", 0.0)
            self.base_ref_trigger_rate_std = -1.0

        plt.xlabel(self._metric_xlabel(self.metrics))
        plt.ylabel("Efficiency")
        plt.grid()
        # plt.xscale("log")
        # add more gride lines for x and and more labels for easy reading
        plt.xscale("log")
        plt.minorticks_on()
        plt.grid(which='major', linestyle='-', linewidth='0.5', color='black')
        plt.grid(which='minor', linestyle=':', linewidth='0.5', color='gray')

        if x_range is not None:
            plt.xlim(left=max(x_range[0], 1e-3), right=x_range[1])
        if y_range is not None:
            plt.ylim(y_range)

    def initPlotRatio(self, title: str = "", metrics: str = "n_pe",
                      x_range=None, y_range=None, nbins: int = 50,
                      target_rate_hz: Optional[float] = None,
                      score_threshold: Optional[float] = None):
        """Start the figure "efficiency divided by the efficiency of the reference chain, against a metric" (``"n_pe"`` or ``"energy"``). Add the chains with
        :meth:`addPlotRatio`, finish with :meth:`showPlot`. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring). They apply to the reference chain, and to a chain added without its own.
        """
        self._reset_custom_legend_state()
        self.metrics = self._normalize_metric_name(metrics)
        self.x_range = x_range
        self.nbins = nbins
        self.target_rate_hz = target_rate_hz
        self.score_threshold = score_threshold

        plt.figure(figsize=self._figsize((17, 7)), constrained_layout=True)
        counts_line = self._format_counts_line()
        base_title = self._generate_title_config_text(
            self.base_reference_config,
            result=self.base_config_result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
            include_threshold=True,
        )
        title_parts = [title, f"Efficiency Ratio  Base: {base_title}", counts_line]
        plt.title("\n".join([p for p in title_parts if p]))

        if isinstance(self.base_config_result.get("trigger_rate"), tuple):
            self.base_ref_trigger_rate = self.base_config_result["trigger_rate"][0]
            self.base_ref_trigger_rate_std = self.base_config_result["trigger_rate"][1]
        else:
            self.base_ref_trigger_rate = self.base_config_result.get("trigger_rate", 0.0)
            self.base_ref_trigger_rate_std = -1.0

        plt.xlabel(self._metric_xlabel(self.metrics))
        plt.ylabel("Efficiency Ratio")
        plt.axhline(1.0, color="gray", linestyle="--")
        plt.grid(True, which="both")
        plt.xscale("log")
        if x_range is not None:
            plt.xlim(left=max(x_range[0], 1e-3), right=x_range[1])
        if y_range is not None:
            plt.ylim(y_range)

    def _config_roc_auc(self, result):
        """Gamma-vs-NSB ROC AUC (Mann-Whitney) of a config's pre-threshold score.

        This is the same quantity the training loss optimizes and the live
        simulation prints: P(score_gamma > score_nsb), threshold- and
        scale-independent. Cached per file. Returns NaN if scores are missing.
        """
        if result is None or not result.get("has_pre_threshold_score", False):
            return float("nan")
        path = result.get("_path")
        key = None if path is None else (path, self._report_kind)
        if key in self._roc_auc_cache:
            return self._roc_auc_cache[key]
        shower = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind=self._report_kind)
        nsb = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
        auc = roc_auc_mann_whitney(shower, nsb)
        if key is not None:
            self._roc_auc_cache[key] = auc
        return auc

    def addPlotAbsolute(
        self,
        to_compare_config: ConfigType,
        label: Optional[str] = None,
        mul_trig_rate: float = 1.0,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Add the efficiency of a chain to the figure started by :meth:`initPlotAbsolute`, with Wilson error bars. The legend gives ``label`` (default: the
        config), the NSB rate (multiplied by ``mul_trig_rate`` in the default label) and the AUC. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring). Default: those of the figure.
        """
        to_compare_result = self.get_results(to_compare_config)
        if to_compare_result is None:
            print("Configuration to compare not found.")
            return

        # only efficiency mode kept here (precision removed from focus)
        stats = self._compute_efficiency_absolute_stats(
            to_compare_result,
            target_rate_hz=self.target_rate_hz if target_rate_hz is None else target_rate_hz,
            score_threshold=self.score_threshold if score_threshold is None else score_threshold,
        )
        bin_centers = stats["bin_centers"]
        binning = stats["binning"]
        eff = stats["efficiency"]
        eff_err = np.vstack([stats["err_low"], stats["err_high"]])
        trigger_strategy = stats["trigger_strategy"]

        auc = self._config_roc_auc(to_compare_result)
        auc_txt = f"AUC={auc * 100.0:.1f}%" if np.isfinite(auc) else "AUC=NA"

        rate = float(trigger_strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate * mul_trig_rate,
                threshold_override=trigger_strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        label = f"{label}; {auc_txt}"
        curve_color = self._get_config_plot_color(to_compare_config)
        plt.errorbar(
            bin_centers,
            eff,
            xerr=[bin_centers - binning[:-1], binning[1:] - bin_centers],
            yerr=eff_err,
            fmt="o",
            linestyle=self._get_fold_plot_linestyle(),
            capsize=3,
            label=label,
            color=curve_color,
        )

    def addPlotRatio(
        self,
        to_compare_config: ConfigType,
        label: Optional[str] = None,
        mul_trig_rate: float = 1000.0,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Add the efficiency ratio of a chain to the figure started by :meth:`initPlotRatio`. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring). Default: those of the figure."""
        to_compare_result = self.get_results(to_compare_config)
        if to_compare_result is None:
            print("Configuration to compare not found.")
            return

        compare_target_rate_hz = self.target_rate_hz if target_rate_hz is None else target_rate_hz
        compare_score_threshold = self.score_threshold if score_threshold is None else score_threshold
        ratio_model = self.compute_efficiency_ratio(
            to_compare_result,
            base_target_rate_hz=self.target_rate_hz,
            base_score_threshold=self.score_threshold,
            compare_target_rate_hz=compare_target_rate_hz,
            compare_score_threshold=compare_score_threshold,
        )
        bin_centers = np.asarray(ratio_model["bin_centers"], dtype=np.float64)
        binning = np.asarray(ratio_model["binning"], dtype=np.float64)
        ratio = np.asarray(ratio_model["efficiency"], dtype=np.float64)
        ratio_err = np.vstack([
            np.asarray(ratio_model["err_low"], dtype=np.float64),
            np.asarray(ratio_model["err_high"], dtype=np.float64),
        ])
        xerr = np.vstack([
            np.asarray(bin_centers - binning[:-1], dtype=np.float64),
            np.asarray(binning[1:] - bin_centers, dtype=np.float64),
        ])

        strategy = self._resolve_trigger_strategy(
            to_compare_result,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        rate = float(strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate * mul_trig_rate,
                threshold_override=strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        curve_color = self._get_config_plot_color(to_compare_config)
        plt.errorbar(
            bin_centers,
            ratio,
            xerr=xerr,
            yerr=ratio_err,
            fmt="o",
            linestyle=self._get_fold_plot_linestyle(),
            capsize=3,
            label=label,
            color=curve_color,
        )

    def addPlotRatioPerfect(self, label: str = "Perfect Efficiency"):
        """Add the line ratio = 1 to a ratio figure."""
        if self.x_range is None:
            lo, hi = self._get_default_range(self.base_config_result, self.metrics, kind=self._report_kind)
        else:
            lo, hi = self.x_range
        bins = self._make_log_bins(lo, hi, self.nbins)
        centers = (bins[:-1] + bins[1:]) / 2.0
        ratio = np.ones_like(centers)
        plt.plot(centers, ratio, marker="o", label=label)

    def addPlotAbsolutePerfect(self, label: str = "Perfect Efficiency"):
        """Add the line of a perfect efficiency to an efficiency figure."""
        if self.x_range is None:
            lo, hi = self._get_default_range(self.base_config_result, self.metrics, kind=self._report_kind)
        else:
            lo, hi = self.x_range
        bins = self._make_log_bins(lo, hi, self.nbins)
        centers = (bins[:-1] + bins[1:]) / 2.0
        eff = np.ones_like(centers)
        eff_err = np.zeros_like(centers)
        plt.errorbar(centers, eff, yerr=eff_err, fmt="-o", capsize=3, label=label)

    def _generate_config_label_text(
        self,
        to_compare_config: ConfigType,
        threshold_override: Optional[float] = None,
        include_threshold: bool = True,
    ) -> str:
        label = ""
        saw_threshold_stage = False
        threshold_stage_indices = [
            idx for idx, (stage_type, _raw_params) in enumerate(to_compare_config)
            if str(stage_type).lower() == "threshold"
        ]
        last_threshold_stage_index = threshold_stage_indices[-1] if threshold_stage_indices else None

        for idx, (stage_type, raw_params) in enumerate(to_compare_config):
            params = self._as_mapping(raw_params) or {}
            st = str(stage_type).lower()
            if st == "tdscan":
                eps_xy = params.get("eps_xy", params.get("epx_xy"))
                eps_t = params.get("eps_t")
                tdscan_id_short = self._format_hash_short(params.get("id"))
                pad_value = params.get("pad_value")
                quantize = params.get("quantize")
                quantize_txt = f" qz={quantize}" if quantize is not None else ""
                quantize_step_txt = self._format_quantize_step_label(params.get("quantize_step"))
                id_txt = f" h{tdscan_id_short}" if tdscan_id_short is not None else ""
                pad_txt = f" p={self._format_label_value(pad_value)}" if pad_value is not None else ""
                kind = "tdmax" if params.get("neighbor_reduce") == "max" else "td"
                label += f"{kind} e{eps_xy}/{eps_t}{id_txt}{pad_txt}{quantize_txt}{quantize_step_txt}; "
            elif st == "dbscan":
                label += f"db eps={params.get('eps'):.2f} min={params.get('min_points')} t={params.get('time_norm'):.2f}; "
            elif st == "baselinesubstractor" or st == "fadc":
                label += "fadc; "
            elif st == "digital_sum":
                # label += f"DS{params.get('threshold_flower')} {params.get('mode')}; "
                # sometime threhsold is missing in params
                if "threshold_flower" in params:
                    threshold_flower = self._format_label_value(params.get("threshold_flower"))
                    label += f"ds {params.get('mode','')} {threshold_flower}; "
                else:
                    label += f"ds {params.get('mode','')}; "
            elif st == "shift":
                shift_value = params.get("value")
                quantize_step_txt = self._format_quantize_step_label(params.get("quantize_step"))
                label += f"sub {self._format_label_value(shift_value)}{quantize_step_txt}; "
            elif st == "score_quantizer":
                edges = params.get("edges") or []
                label += f"qscore {len(edges) + 1}lvl; "
            elif st == "threshold":
                saw_threshold_stage = True
                if include_threshold:
                    if threshold_override is not None and idx == last_threshold_stage_index:
                        threshold_value = threshold_override
                    else:
                        threshold_value = params.get("threshold")
                    comparison = self._normalize_threshold_comparison(params.get("comparison", "gt"))
                    comparison_txt = ">=" if comparison == "ge" else ">"
                    threshold_mode = " bin" if params.get("binary") or params.get("binary_output") else ""
                    label += f"thr {comparison_txt} {self._format_label_value(threshold_value)}{threshold_mode}; "
            elif st == "cnn":
                label += f"cnn {params.get('name','')}; "
            else:
                label += f"{stage_type}; "

        if include_threshold and threshold_override is not None and not saw_threshold_stage:
            label += f"thr {self._format_label_value(threshold_override)}; "
        return label.strip("; ")

    def _rate_suffix(self, rate_hz) -> str:
        """Format the realized NSB trigger rate to append next to a custom label."""
        try:
            rate_hz = float(rate_hz)
        except (TypeError, ValueError):
            return ""
        if self.style == "paper":
            return f"{rate_hz / 1e3:.1f} kHz"
        return f"rate={rate_hz:.1f}Hz"

    def generate_label_text(
        self,
        to_compare_config: ConfigType,
        to_compare_trigger_rate: Union[float, Tuple[float, float]],
        threshold_override: Optional[float] = None,
    ) -> str:
        """The legend text of a chain: its config (with ``threshold_override`` as its threshold, when given) followed by its NSB rate."""
        if isinstance(to_compare_trigger_rate, tuple):
            to_compare_trigger_rate = to_compare_trigger_rate[0]

        trigger_rate = float(to_compare_trigger_rate)
        prefix = self._generate_config_label_text(
            to_compare_config,
            threshold_override=threshold_override,
            include_threshold=True,
        )
        if prefix:
            return f"{prefix}; {self._rate_suffix(trigger_rate)}"
        return self._rate_suffix(trigger_rate)

    def _generate_title_config_text(
        self,
        to_compare_config: ConfigType,
        result: Optional[Dict[str, Any]] = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
        include_threshold: bool = True,
    ) -> str:
        if result is None:
            result = self.get_results(to_compare_config)
        threshold_override = None
        if result is not None:
            try:
                strategy = self._resolve_trigger_strategy(
                    result,
                    target_rate_hz=target_rate_hz,
                    score_threshold=score_threshold,
                )
                threshold_override = strategy.get("reference_threshold")
            except Exception:
                threshold_override = None
        return self._generate_config_label_text(
            to_compare_config,
            threshold_override=threshold_override,
            include_threshold=include_threshold,
        )

    def add_all_plots(self, metrics: str = "n_pe", x_range: Tuple[float, float] = (1, 250)):
        """Add the efficiency ratio of EVERY statistics file of the folders to the current ratio figure. ``metrics`` and ``x_range`` are not used."""
        for _, result in self.all_results:
            cfg = result.get("trigger_chain")
            if cfg:
                self.addPlotRatio(to_compare_config=cfg, label=None)

    def resetPlot(self):
        """Clear the current matplotlib figure."""
        plt.clf()

    # sanitycheck funciton
    # will check if all configs contains the same number of events simulated and the same distribution of n_pe
    def sanity_check_configs(self, configs: List[ConfigType], n_pe_bins: int = 50):
        """``True`` when the chains can be compared: their files hold the same number of events and the same distribution of n_pe (``n_pe_bins`` logarithmic bins,
        5 % tolerance) as the first one. A difference is printed. ``ValueError`` when the first config has no file.
        """
        n_events_list = []
        n_pe_hist_list = []
        if not configs:
            return True

        ref_result = self.get_results(configs[0])
        if ref_result is None:
            raise ValueError("Reference configuration not found.")

        # Build common bins from reference (HDF5 streaming)
        lo, hi = self._get_default_range(ref_result, "n_pe", kind=self._report_kind)

        bins = np.logspace(np.log10(max(lo, 1e-3)), np.log10(hi + 1e-3), n_pe_bins)

        def _hist_and_count(res: Dict[str, Any]) -> Tuple[int, np.ndarray]:
            # Every plot of a report re-runs this check: the stats files are
            # immutable, so a full scan per (file, fold, binning) is enough.
            key = (res["_path"], str(self._fold_filter), self._report_kind, float(bins[0]), float(bins[-1]), len(bins))
            if key not in self._npe_hist_cache:
                all_h, _ = self._histogram_stream(res, "n_pe", kind=self._report_kind, bins=bins)
                self._npe_hist_cache[key] = all_h.astype(np.float64)
            hist = self._npe_hist_cache[key]
            return int(hist.sum()), hist

        ok = True
        n_ref, hist_ref = _hist_and_count(ref_result)
        ref_norm = hist_ref / hist_ref.sum() if hist_ref.sum() > 0 else hist_ref

        for cfg in configs[1:]:
            res = self.get_results(cfg)
            if res is None:
                print(f"Config not found: {cfg}")
                ok = False
                continue

            n, hist = _hist_and_count(res)
            n_events_list.append(n)
            n_pe_hist_list.append(hist)

            if n != n_ref:
                print(f"Different number of events for {cfg}: {n} vs {n_ref}")
                ok = False

            norm = hist / hist.sum() if hist.sum() > 0 else hist
            if not np.allclose(norm, ref_norm, rtol=5e-2, atol=1e-6):
                print(f"Different n_pe distribution for {cfg}")
                ok = False

        return ok


    def showPlot(
        self,
        filename: Optional[str] = None,
        show: bool = True,
        location: str = "lower right",
        plot_type: Optional[str] = None,
        **plot_kwargs,
    ):
        """
        Finalize + save/show the plot.

        - Legacy behavior: if plot_type is None, assumes you already called initPlotXXX/addPlotXXX.
        - New behavior: if plot_type is provided, it will render the queued configs (from init_plot/add_plot)
          as the requested plot_type before saving/showing.

        Examples::

            plotter.init_plot(title="Absolute Efficiency", metrics="energy", x_range=(0.2, 50), bins=50)
            plotter.add_plot(cfg1)
            plotter.add_plot(cfg2)
            plotter.showPlot(plot_type="absolute", filename="abs.png")

            plotter.showPlot(plot_type="effective_area", filename="aeff.png", emin_tev=0.01, emax_tev=50, nbins=25)
            plotter.showPlot(plot_type="effective_area_counts", filename="aeff_counts.png", emin_tev=0.01, emax_tev=50, nbins=25)
        """
        with self._paper_style_context():
            try:
                return self._show_plot_impl(filename, show, location, plot_type, **plot_kwargs)
            finally:
                # queued items may have switched the active fold; never leave it
                # switched for whatever the caller does next
                self._apply_fold_override()

    def _show_plot_impl(self, filename, show, location, plot_type, **plot_kwargs):
        # apply the sanity check before plotting
        if not self.sanity_check_configs([item["config"] for item in getattr(self, "_queued_plots", [])]):
            print("Sanity check failed: configurations have different number of events or n_pe distributions.")
            return False
        else:
            print("Sanity check passed: all configurations have consistent number of events and n_pe distributions.")
        if plot_type is not None:
            # Render from the queue (init_plot/add_plot) into a fresh figure
            self._render_queued_plot(plot_type, **(plot_kwargs or {}))

        fig = plt.gcf()
        axes = fig.get_axes()
        if not axes:
            axes = [plt.gca()]

        legend_layout_mode = None
        if getattr(self, "_use_custom_eff_rate_legend", False):
            for ax in axes:
                try:
                    self._apply_efficiency_vs_rate_legends(ax=ax)
                except Exception:
                    pass
        else:
            # Apply legend on every axis that actually has labeled artists
            for ax in axes:
                try:
                    _, labels = ax.get_legend_handles_labels()
                    if labels:
                        current_mode = self._apply_standard_legend(ax=ax, location=location)
                        if current_mode:
                            legend_layout_mode = current_mode
                except Exception:
                    pass

        # Only call tight_layout if constrained_layout is not enabled
        try:
            if not (getattr(fig, "get_constrained_layout", lambda: False)()):
                if getattr(self, "_use_custom_eff_rate_legend", False):
                    fig.tight_layout(rect=(0.0, 0.0, 0.72, 1.0))
                elif legend_layout_mode == "outside_right":
                    width, height = fig.get_size_inches()
                    if width < 16.0:
                        fig.set_size_inches(16.0, height, forward=True)
                    fig.subplots_adjust(left=0.10, right=0.55, bottom=0.12, top=0.90)
                elif legend_layout_mode == "outside_bottom":
                    width, height = fig.get_size_inches()
                    if height < 8.5:
                        fig.set_size_inches(width, 8.5, forward=True)
                    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.42, top=0.90)
                else:
                    fig.tight_layout()
        except Exception:
            pass

        self._apply_title_policy(fig)
        if filename is not None:
            fig.savefig(filename, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        return True

    def plotNpeDistribution(
        self,
        range: Tuple[float, float] = (0, 2000),
        to_compare_config: Optional[ConfigType] = None,
        bins: int = 100,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Histogram of the photoelectrons of the gammas of a chain (default: the reference), all events and triggered ones, in a window. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring)."""
        if to_compare_config is None:
            r = self.base_config_result
            title_config = self.base_reference_config
        else:
            r = self.get_results(to_compare_config)
            title_config = to_compare_config
        if r is None:
            print("Config not found")
            return

        edges = np.linspace(range[0], range[1], bins)

        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Npe Distribution - Config: {title_config}")
        plt.xlabel("Npe")
        plt.ylabel("Number of Events")
        plt.grid()
        plt.yscale("log")

        # stream gamma only
        strategy = self._resolve_trigger_strategy(r, target_rate_hz=target_rate_hz, score_threshold=score_threshold)
        all_h, trig_h = self._histogram_stream(
            r,
            "n_pe",
            kind="gamma",
            bins=edges,
            score_threshold=strategy.get("score_threshold"),
        )
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.step(centers, all_h, where="mid", label="All Events")
        plt.step(centers, trig_h, where="mid", label="Triggered Events")

        plt.legend()
        plt.show()

    def plotNpeDistributionBase(self, bins: int = 100, x_range: Optional[Tuple[float, float]] = None):
        """
        Convenience helper to quickly inspect the n_pe distribution of the base configuration (all events only).
        """
        r = self.base_config_result
        if r is None:
            print("Base configuration not found.")
            return

        if x_range is None:
            lo, hi = self._get_default_range(r, "n_pe", kind="gamma")
        else:
            lo, hi = x_range

        edges = np.logspace(np.log10(max(lo, 1e-3)), np.log10(hi + 1e-3), bins)

        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Npe Distribution - Base Config: {self.base_reference_config}")
        plt.xlabel("Npe")
        plt.ylabel("Number of Events")
        plt.grid()
        plt.xscale("log")
        plt.yscale("log")

        all_h, _ = self._histogram_stream(r, "n_pe", kind="gamma", bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.step(centers, all_h, where="mid", label="All Events (base)")

        plt.legend()
        plt.show()

    def plotEnergyDistribution(
        self,
        to_compare_config: Optional[ConfigType] = None,
        bins: int = 50,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Histogram of the energy of the gammas of a chain (default: the reference), all events and triggered ones, in a window. ``target_rate_hz`` / ``score_threshold``: the threshold the chain is read at (see the module docstring)."""
        if to_compare_config is None:
            r = self.base_config_result
            title_config = self.base_reference_config
        else:
            r = self.get_results(to_compare_config)
            title_config = to_compare_config
        if r is None:
            print("Config not found")
            return

        edges = np.logspace(np.log10(0.005), np.log10(50), bins)

        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Energy Distribution - Config: {title_config}")
        plt.xlabel("Energy (TeV)")
        plt.ylabel("Number of Events")
        plt.grid()
        plt.xscale("log")
        plt.yscale("log")

        strategy = self._resolve_trigger_strategy(r, target_rate_hz=target_rate_hz, score_threshold=score_threshold)
        all_h, trig_h = self._histogram_stream(
            r,
            "energy",
            kind="gamma",
            bins=edges,
            score_threshold=strategy.get("score_threshold"),
        )
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.step(centers, all_h, where="mid", label="All Events")
        plt.step(centers, trig_h, where="mid", label="Triggered Events")

        plt.legend()
        plt.show()

    def plotEnergyDistributionBase(self, bins: int = 50, x_range: Optional[Tuple[float, float]] = None):
        """
        Convenience helper to inspect the energy distribution of the base configuration (all events only).
        """
        r = self.base_config_result
        if r is None:
            print("Base configuration not found.")
            return

        if x_range is None:
            lo, hi = self._get_default_range(r, "energy", kind="gamma")
        else:
            lo, hi = x_range

        edges = np.logspace(np.log10(max(lo, 1e-4)), np.log10(hi + 1e-4), bins)

        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Energy Distribution - Base Config: {self.base_reference_config}")
        plt.xlabel("Energy (TeV)")
        plt.ylabel("Number of Events")
        plt.grid()
        plt.xscale("log")
        plt.yscale("log")

        all_h, _ = self._histogram_stream(r, "energy", kind="gamma", bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.step(centers, all_h, where="mid", label="All Events (base)")

        plt.legend()
        plt.show()

    def find_score_threshold_for_target_rate(
        self,
        target_rate_hz: float,
        to_compare_config: Optional[ConfigType] = None,
    ) -> Tuple[Optional[float], float]:
        """``(threshold, NSB rate in Hz)``: the threshold of a chain (default: the reference) that gives ``target_rate_hz``, and the rate it really gives (the scores are
        discrete). The threshold is ``None`` for a chain that stored no score.
        """
        if to_compare_config is None:
            result = self.base_config_result
        else:
            result = self.get_results(to_compare_config)
        if result is None:
            raise ValueError("Configuration not found.")

        strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
        return strategy.get("score_threshold"), float(strategy.get("trigger_rate_hz", float("nan")))

    @classmethod
    def _build_trigger_rate_curve_from_scores(
        cls,
        scores: np.ndarray,
        window_sec: float,
        comparison: Optional[str] = "gt",
    ) -> Tuple[np.ndarray, np.ndarray]:
        return trigger_rate_curve(scores, window_sec, comparison)

    def _get_efficiency_vs_rate_metric_bins(
        self,
        result: Dict[str, Any],
        metric: str,
        metric_bins: Optional[Iterable[float]] = None,
    ) -> np.ndarray:
        if metric_bins is not None:
            edges = np.asarray(list(metric_bins), dtype=np.float64).reshape(-1)
        elif metric == "energy":
            edges = np.asarray([0.1, 0.3, 1.0, 3.0, 10.0], dtype=np.float64)
        elif metric == "n_pe":
            edges = np.asarray([20.0, 50.0, 100.0, 200.0, 400.0], dtype=np.float64)
        else:
            lo, hi = self._get_default_range(result, metric, kind="gamma")
            edges = self._make_log_bins(lo, hi, 5).astype(np.float64)

        edges = edges[np.isfinite(edges)]
        edges = np.unique(edges)
        if edges.size < 2:
            raise ValueError("metric_bins must contain at least two finite values.")
        return edges

    @staticmethod
    def _format_efficiency_vs_rate_bin_label(metric: str, lo: float, hi: float) -> str:
        if metric == "energy":
            return f"E in [{lo:g}, {hi:g}] TeV"
        if metric == "n_pe":
            return f"n_pe in [{lo:g}, {hi:g}]"
        return f"{metric} in [{lo:g}, {hi:g}]"

    def getEfficiencyVsTriggerRateCurves(
        self,
        to_compare_config: Optional[ConfigType] = None,
        metric: str = "energy",
        metric_bins: Optional[Iterable[float]] = None,
        max_points: Optional[int] = 4_000,
    ) -> Dict[str, Any]:
        """The gamma efficiency against the NSB rate of a chain (default: the reference), as numbers: a dict with ``thresholds``, ``rates_hz``, ``efficiency``
        (all gammas), and ``curves``, one per bin of ``metric`` (``"energy"`` or ``"n_pe"``, edges ``metric_bins``) with its ``bin_range``, ``bin_label``,
        ``total`` and ``efficiency``. ``max_points`` thins the thresholds. ``ValueError`` for a chain that stored no score.
        """
        if to_compare_config is None:
            result = self.base_config_result
        else:
            result = self.get_results(to_compare_config)
        if result is None:
            raise ValueError("Configuration not found.")
        if not result.get("has_pre_threshold_score", False):
            raise ValueError(f"Configuration has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")

        metric = self._normalize_metric_name(metric)
        gamma_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma")
        thresholds, rates_hz = self.get_trigger_rate_curve(to_compare_config=to_compare_config)

        if max_points is not None and thresholds.size > max_points:
            idx = np.linspace(0, thresholds.size - 1, int(max_points), dtype=int)
            idx = np.unique(idx)
            thresholds = thresholds[idx]
            rates_hz = rates_hz[idx]

        comparison = result.get("threshold_comparison", "gt")

        def efficiency_of(scores):
            # triggered / events, at each threshold; a NaN or gated-out gamma never fires and stays in the denominator
            if scores.size == 0:
                return np.full(thresholds.shape, np.nan, dtype=np.float64)
            return count_fired(scores, thresholds, comparison).astype(np.float64) / float(scores.size)

        total = int(gamma_scores.size)
        efficiency = efficiency_of(gamma_scores)
        curves: List[Dict[str, Any]] = [{
            "bin_range": None,
            "bin_label": "All gamma events",
            "total": total,
            "efficiency": efficiency,
        }]

        # one more curve per bin of ``metric`` (the gammas whose metric is in [lo, hi), the last bin closed); the curve of all the gammas does not
        # need the metric: a file without that column, or fewer than two bin edges, gives it alone (with a warning)
        try:
            edges = self._get_efficiency_vs_rate_metric_bins(result, metric, metric_bins)
            view = self._view(result, "gamma", [metric])
            if metric not in view:
                raise KeyError(f"metric {metric!r} not found in {result['_path']} (has {sorted(view)})")
        except (KeyError, ValueError) as exc:
            self._warn_once(f"eff-rate-bins-{metric}", f"Efficiency vs trigger rate: no curve per {metric} bin ({exc}), only the curve of all the gammas.")
            edges, view = np.empty((0,), dtype=np.float64), None
        values = np.asarray(view[metric], dtype=np.float64).reshape(-1) if view is not None else np.empty((0,))
        scores = np.asarray(view[PRE_THRESHOLD_SCORE_DATASET], dtype=np.float32).reshape(-1) if view is not None else np.empty((0,), np.float32)
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            in_bin = (values >= lo) & ((values <= hi) if i == len(edges) - 2 else (values < hi))
            curves.append({
                "bin_range": (float(lo), float(hi)),
                "bin_label": self._format_efficiency_vs_rate_bin_label(metric, float(lo), float(hi)),
                "total": int(in_bin.sum()),
                "efficiency": efficiency_of(scores[in_bin]),
            })

        return {
            "metric": metric,
            "bin_edges": edges,
            "thresholds": thresholds,
            "rates_hz": rates_hz,
            "curves": curves,
            "total": total,
            "efficiency": efficiency,
        }

    def get_efficiency_vs_trigger_rate_curves(self, *args, **kwargs):
        """Alias of :meth:`getEfficiencyVsTriggerRateCurves`."""
        return self.getEfficiencyVsTriggerRateCurves(*args, **kwargs)

    def _get_result_trigger_rate_curve(self, result: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        if result is None:
            raise ValueError("Configuration not found.")
        if not result.get("has_pre_threshold_score", False):
            raise ValueError(f"Configuration has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")

        nsb_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
        return self._build_trigger_rate_curve_from_scores(
            nsb_scores,
            window_sec=float(self._nsb_window_sec(result)),
            comparison=result.get("threshold_comparison", "gt"),
        )

    def get_trigger_rate_curve(
        self,
        to_compare_config: Optional[ConfigType] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(thresholds, NSB rates in Hz)`` of a chain (default: the reference), from its NSB scores. ``ValueError`` for a chain that stored no score."""
        if to_compare_config is None:
            result = self.base_config_result
        else:
            result = self.get_results(to_compare_config)
        return self._get_result_trigger_rate_curve(result)

    def _reset_custom_legend_state(self):
        self._use_custom_eff_rate_legend = False
        self._eff_rate_config_styles = {}
        self._eff_rate_config_handles = []
        self._eff_rate_bin_colors = {}
        self._eff_rate_bin_handles = []
        self._eff_rate_target_handle = None
        self._active_plot_colors = {}
        self._active_plot_linestyles = {}

    def _apply_efficiency_vs_rate_legends(self, ax=None):
        if not getattr(self, "_use_custom_eff_rate_legend", False):
            return

        if ax is None:
            ax = plt.gca()

        fig = ax.figure
        try:
            fig.tight_layout(rect=(0.0, 0.0, 0.72, 1.0))
        except Exception:
            pass

        config_handles = list(getattr(self, "_eff_rate_config_handles", []) or [])
        bin_handles = list(getattr(self, "_eff_rate_bin_handles", []) or [])
        target_handle = getattr(self, "_eff_rate_target_handle", None)
        if target_handle is not None:
            config_handles = config_handles + [target_handle]

        if config_handles:
            config_legend = ax.legend(
                handles=config_handles,
                title="Configs",
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0.0,
                frameon=True,
                fontsize="small",
                title_fontsize="small",
            )
            ax.add_artist(config_legend)

        if bin_handles:
            bin_title = "Energy Bins" if getattr(self, "metrics", "energy") == "energy" else f"{self.metrics} bins"
            ax.legend(
                handles=bin_handles,
                title=bin_title,
                loc="lower left",
                bbox_to_anchor=(1.02, 0.0),
                borderaxespad=0.0,
                frameon=True,
                fontsize="small",
                title_fontsize="small",
            )

    def initPlotEfficiencyVsTriggerRate(
        self,
        title: str = "",
        metric: str = "energy",
        metric_bins: Optional[Iterable[float]] = None,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 4_000,
    ):
        """Start the figure "gamma efficiency against the NSB trigger rate" (logarithmic rate axis), one curve per bin of ``metric`` (``"energy"`` or ``"n_pe"``,
        edges ``metric_bins``). Add the chains with :meth:`addPlotEfficiencyVsTriggerRate`.
        """
        self._reset_custom_legend_state()
        self.metrics = self._normalize_metric_name(metric)
        self.target_rate_hz = target_rate_hz
        self._efficiency_vs_rate_metric_bins = metric_bins
        self._efficiency_vs_rate_max_points = max_points

        plt.figure(figsize=self._figsize((11, 6)))
        counts_line = self._format_counts_line()
        plot_title = title or "Gamma Efficiency vs NSB Trigger Rate"
        plt.title("\n".join([p for p in (plot_title, counts_line) if p]))
        plt.xlabel("NSB Trigger Rate (Hz)")
        plt.ylabel("Gamma Efficiency")
        plt.grid(True, which="both", alpha=0.3)
        plt.xscale("log")
        if x_range is not None:
            plt.xlim(x_range)
        if y_range is not None:
            plt.ylim(y_range)
        else:
            plt.ylim(0.0, 1.05)

    def addPlotEfficiencyVsTriggerRate(
        self,
        to_compare_config: ConfigType,
        label: Optional[str] = None,
        metric: str = "energy",
        metric_bins: Optional[Iterable[float]] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 4_000,
        draw_target_rate_line: bool = True,
    ):
        """Add a chain to the figure started by :meth:`initPlotEfficiencyVsTriggerRate`. ``draw_target_rate_line`` marks ``target_rate_hz`` with a vertical line.
        A chain that stored no score is skipped with a message.
        """
        result = self.get_results(to_compare_config)
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {to_compare_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        resolved_metric = self._normalize_metric_name(metric if metric is not None else getattr(self, "metrics", "energy"))
        resolved_metric_bins = metric_bins if metric_bins is not None else getattr(self, "_efficiency_vs_rate_metric_bins", None)
        resolved_max_points = max_points if max_points is not None else getattr(self, "_efficiency_vs_rate_max_points", 4_000)
        resolved_target_rate_hz = self.target_rate_hz if target_rate_hz is None else target_rate_hz

        curve_data = self.getEfficiencyVsTriggerRateCurves(
            to_compare_config=to_compare_config,
            metric=resolved_metric,
            metric_bins=resolved_metric_bins,
            max_points=resolved_max_points,
        )
        strategy = self._resolve_trigger_strategy(result, target_rate_hz=resolved_target_rate_hz)
        target_threshold = strategy.get("score_threshold")
        marker_rate_hz = float(strategy.get("trigger_rate_hz", float("nan")))

        curve_label = label
        if curve_label is None:
            curve_label = self._generate_config_label_text(
                to_compare_config,
                include_threshold=False,
            )
        elif np.isfinite(marker_rate_hz):
            curve_label = f"{curve_label}; {self._rate_suffix(marker_rate_hz)}"
        curve_label = str(curve_label or "config")
        curve_color = self._get_config_plot_color(to_compare_config)

        thresholds = np.asarray(curve_data["thresholds"], dtype=np.float64)
        rates_hz = np.asarray(curve_data["rates_hz"], dtype=np.float64)
        target_idx: Optional[int] = None
        if resolved_target_rate_hz is not None and target_threshold is not None and thresholds.size > 0:
            close_idx = np.flatnonzero(np.isclose(thresholds, float(target_threshold), rtol=0.0, atol=1e-9))
            if close_idx.size > 0:
                target_idx = int(close_idx[0])
            else:
                target_idx = int(np.argmin(np.abs(thresholds - float(target_threshold))))

        efficiency = np.asarray(curve_data["efficiency"], dtype=np.float64)
        mask = np.isfinite(rates_hz) & (rates_hz > 0.0) & np.isfinite(efficiency)
        if not np.any(mask):
            return

        line = plt.plot(
            rates_hz[mask][::-1],
            efficiency[mask][::-1],
            linewidth=2.0,
            linestyle=self._get_fold_plot_linestyle(),
            label=curve_label,
            color=curve_color,
        )
        curve_color = line[0].get_color() if line else None

        if (
            target_idx is not None
            and curve_color is not None
            and np.isfinite(marker_rate_hz)
            and marker_rate_hz > 0.0
            and 0 <= target_idx < efficiency.size
            and np.isfinite(efficiency[target_idx])
        ):
            plt.scatter(
                [marker_rate_hz],
                [efficiency[target_idx]],
                color=curve_color,
                s=24,
                zorder=3,
                label="_nolegend_",
            )

        if resolved_target_rate_hz is not None and draw_target_rate_line and float(resolved_target_rate_hz) > 0.0:
            plt.axvline(
                float(resolved_target_rate_hz),
                color="black",
                linestyle="--",
                label=f"target rate={float(resolved_target_rate_hz):.1f} Hz",
            )

    def initPlotTriggerRateVsThreshold(
        self,
        title: str = "",
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
    ):
        """Start the figure "NSB trigger rate against the threshold" (logarithmic rate axis). Add the chains with :meth:`addPlotTriggerRateVsThreshold`."""
        self._reset_custom_legend_state()
        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(title or "NSB Trigger Rate vs Threshold")
        plt.xlabel("Threshold")
        plt.ylabel("NSB Trigger Rate (Hz)")
        plt.grid(True, which="both", alpha=0.3)
        plt.yscale("log")
        if x_range is not None:
            plt.xlim(x_range)
        if y_range is not None:
            plt.ylim(y_range)

    def addPlotTriggerRateVsThreshold(
        self,
        to_compare_config: ConfigType,
        label: Optional[str] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 20_000,
        draw_target_rate_line: bool = True,
        draw_target_threshold_line: bool = True,
    ):
        """Add a chain to the figure started by :meth:`initPlotTriggerRateVsThreshold`. With ``target_rate_hz``, ``draw_target_rate_line`` marks the rate and
        ``draw_target_threshold_line`` the threshold that gives it. A chain that stored no score is skipped with a message.
        """
        result = self.get_results(to_compare_config)
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {to_compare_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        thresholds, rates_hz = self.get_trigger_rate_curve(to_compare_config=to_compare_config)
        if thresholds.size == 0:
            print("No NSB pre-threshold scores found.")
            return

        if max_points is not None and thresholds.size > max_points:
            idx = np.linspace(0, thresholds.size - 1, int(max_points), dtype=int)
            idx = np.unique(idx)
            thresholds = thresholds[idx]
            rates_hz = rates_hz[idx]

        strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
        rate = float(strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate,
                threshold_override=strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        curve_color = self._get_config_plot_color(to_compare_config)
        line = plt.step(thresholds, rates_hz, where="post", label=label, color=curve_color,
                         linestyle=self._get_fold_plot_linestyle())
        curve_color = line[0].get_color() if line else None

        if target_rate_hz is not None:
            if draw_target_rate_line:
                plt.axhline(
                    float(target_rate_hz),
                    color="black",
                    linestyle="--",
                    label=f"target rate={float(target_rate_hz):.1f} Hz",
                )

            target_threshold = strategy.get("score_threshold")
            if draw_target_threshold_line and target_threshold is not None and curve_color is not None:
                plt.axvline(
                    float(target_threshold),
                    color=curve_color,
                    linestyle=":",
                    alpha=0.8,
                )

    def initPlotTriggerRateVsThresholdNormalized(
        self,
        title: str = "",
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
    ):
        """Start the figure "NSB trigger rate against the threshold divided by the largest threshold of each curve": for chains whose thresholds have different scales.
        Add the chains with :meth:`addPlotTriggerRateVsThresholdNormalized`.
        """
        self._reset_custom_legend_state()
        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(title or "NSB Trigger Rate vs Threshold (per-curve normalized)")
        plt.xlabel("Threshold / max threshold (per curve)")
        plt.ylabel("NSB Trigger Rate (Hz)")
        plt.grid(True, which="both", alpha=0.3)
        plt.yscale("log")
        # No hardcoded (0, 1): every curve's rate only starts dropping well
        # above 0 (the scan's low end sits at max NSB rate, flat, for a
        # while), so a fixed 0..1 xlim leaves a large dead zone with nothing
        # in it. Let it autoscale to where the data actually is; x_range
        # still overrides when a fixed window across reports is wanted.
        if x_range is not None:
            plt.xlim(x_range)
        if y_range is not None:
            plt.ylim(y_range)

    def addPlotTriggerRateVsThresholdNormalized(
        self,
        to_compare_config: ConfigType,
        label: Optional[str] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 20_000,
        draw_target_threshold_line: bool = True,
    ):
        """Same curve as addPlotTriggerRateVsThreshold, but with each curve's
        OWN threshold axis rescaled to [0, 1] (divided by its own max
        threshold) before plotting -- so chains/conditions with very
        different absolute threshold scales (e.g. patch7 low sweeping
        0..~250 vs patch7 medium sweeping 0..~300) overlay on a shared
        [0, 1] x-axis for shape comparison, instead of the absolute-scale
        comparison addPlotTriggerRateVsThreshold gives. No target-rate
        horizontal line here: a single Hz value would be shared across
        curves but each curve's OWN target threshold still lands at a
        different normalized x position, so only the per-curve vertical
        marker is drawn.
        """
        result = self.get_results(to_compare_config)
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {to_compare_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        thresholds, rates_hz = self.get_trigger_rate_curve(to_compare_config=to_compare_config)
        if thresholds.size == 0:
            print("No NSB pre-threshold scores found.")
            return

        if max_points is not None and thresholds.size > max_points:
            idx = np.linspace(0, thresholds.size - 1, int(max_points), dtype=int)
            idx = np.unique(idx)
            thresholds = thresholds[idx]
            rates_hz = rates_hz[idx]

        finite = np.isfinite(thresholds) & (np.abs(thresholds) < np.finfo(np.float32).max)        # a +inf NSB score (a diverged model) gives a +inf threshold, or its float32 neighbour: it would make every point 0
        thresholds, rates_hz = thresholds[finite], rates_hz[finite]
        max_threshold = float(np.max(thresholds)) if thresholds.size else 0.0
        if not np.isfinite(max_threshold) or max_threshold <= 0.0:
            print(f"Config {to_compare_config}: max threshold is {max_threshold}, cannot normalize.")
            return
        thresholds_norm = thresholds / max_threshold

        ref_threshold = result.get("reference_threshold")
        if target_rate_hz is None and ref_threshold is not None:
            # _resolve_trigger_strategy(target_rate_hz=None, score_threshold=None)
            # falls back to a STATIC per-file "trigger_rate" attribute --
            # recorded once at generation time, identical no matter which
            # fold is currently active (confirmed: patch7 showed the exact
            # same "rate=300.0Hz" for BOTH its low and medium curves here).
            # Passing the file's own stored threshold explicitly instead
            # recomputes the rate from THIS fold's own NSB score distribution
            # (_collect_metric_values respects the active fold filter), which
            # is what actually varies fold to fold and is the whole point of
            # a per-condition label.
            strategy = self._resolve_trigger_strategy(result, score_threshold=float(ref_threshold))
        else:
            strategy = self._resolve_trigger_strategy(result, target_rate_hz=target_rate_hz)
        rate = float(strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate,
                threshold_override=strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        curve_color = self._get_config_plot_color(to_compare_config)
        line = plt.step(thresholds_norm, rates_hz, where="post", label=label, color=curve_color,
                         linestyle=self._get_fold_plot_linestyle())
        curve_color = line[0].get_color() if line else None

        target_threshold = strategy.get("score_threshold")
        if draw_target_threshold_line and target_threshold is not None and curve_color is not None:
            plt.axvline(
                float(target_threshold) / max_threshold,
                color=curve_color,
                linestyle=":",
                alpha=0.8,
            )

    def _is_outside_right_legend_location(self, location: Optional[str]) -> bool:
        normalized = str(location or "").strip().lower().replace("-", " ").replace("_", " ")
        return normalized in {
            "outside right",
            "right outside",
            "outside",
            "outside right center",
            "outside center right",
        }

    def _is_outside_bottom_legend_location(self, location: Optional[str]) -> bool:
        normalized = str(location or "").strip().lower().replace("-", " ").replace("_", " ")
        return normalized in {
            "outside bottom",
            "bottom outside",
            "below",
            "below plot",
            "under plot",
            "outside bottom center",
            "outside center bottom",
        }

    def _apply_standard_legend(self, ax, location: str = "best") -> Optional[str]:
        if self._is_outside_right_legend_location(location):
            ax.legend(
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                borderaxespad=0.0,
            )
            return "outside_right"
        if self._is_outside_bottom_legend_location(location):
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                borderaxespad=0.0,
                ncol=1,
            )
            return "outside_bottom"
        ax.legend(loc=location)
        return None

    def plotEfficiencyVsTriggerRate(
        self,
        to_compare_config: Optional[ConfigType] = None,
        metric: str = "energy",
        metric_bins: Optional[Iterable[float]] = None,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 4_000,
        filename: Optional[str] = None,
        show: bool = True,
    ):
        """The whole figure "gamma efficiency against the NSB rate" for ONE chain (default: the reference), saved to ``filename`` and/or shown."""
        if to_compare_config is None:
            result = self.base_config_result
            title_config = self.base_reference_config
        else:
            result = self.get_results(to_compare_config)
            title_config = to_compare_config
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {title_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        resolved_metric = self._normalize_metric_name(metric)
        title_config_text = self._generate_title_config_text(
            title_config,
            result=result,
            target_rate_hz=target_rate_hz,
            include_threshold=True,
        )
        self.initPlotEfficiencyVsTriggerRate(
            title=f"Gamma Efficiency vs NSB Trigger Rate - Config: {title_config_text}",
            metric=resolved_metric,
            metric_bins=metric_bins,
            x_range=x_range,
            y_range=y_range,
            target_rate_hz=target_rate_hz,
            max_points=max_points,
        )
        self.addPlotEfficiencyVsTriggerRate(
            to_compare_config=title_config,
            label=None,
            metric=resolved_metric,
            metric_bins=metric_bins,
            target_rate_hz=target_rate_hz,
            max_points=max_points,
            draw_target_rate_line=target_rate_hz is not None,
        )

        plt.legend()
        fig = plt.gcf()
        try:
            fig.tight_layout()
        except Exception:
            pass
        if filename is not None:
            fig.savefig(filename, bbox_inches="tight", dpi=300)
        if show:
            plt.show()

    def plot_efficiency_vs_trigger_rate(self, *args, **kwargs):
        """Alias of :meth:`plotEfficiencyVsTriggerRate`."""
        return self.plotEfficiencyVsTriggerRate(*args, **kwargs)

    def plotTriggerRateVsThreshold(
        self,
        to_compare_config: Optional[ConfigType] = None,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        target_rate_hz: Optional[float] = None,
        max_points: Optional[int] = 20_000,
        filename: Optional[str] = None,
        show: bool = True,
        location: str = "outside bottom",
    ):
        """The whole figure "NSB rate against the threshold" for ONE chain (default: the reference), saved to ``filename`` and/or shown."""
        if to_compare_config is None:
            result = self.base_config_result
            title_config = self.base_reference_config
        else:
            result = self.get_results(to_compare_config)
            title_config = to_compare_config
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {title_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        title_config_text = self._generate_title_config_text(
            title_config,
            result=result,
            target_rate_hz=target_rate_hz,
            include_threshold=True,
        )
        self.initPlotTriggerRateVsThreshold(
            title=f"NSB Trigger Rate vs Threshold - Config: {title_config_text}",
            x_range=x_range,
            y_range=y_range,
        )
        self.addPlotTriggerRateVsThreshold(
            to_compare_config=title_config,
            label="Empirical NSB rate",
            target_rate_hz=target_rate_hz,
            max_points=max_points,
            draw_target_rate_line=target_rate_hz is not None,
            draw_target_threshold_line=False,
        )

        if target_rate_hz is not None:
            target_threshold, predicted_rate_hz = self.find_score_threshold_for_target_rate(
                float(target_rate_hz),
                to_compare_config=to_compare_config,
            )
            if target_threshold is not None:
                plt.axvline(
                    float(target_threshold),
                    color="tab:red",
                    linestyle=":",
                    label=(
                        f"target threshold={float(target_threshold):.6g} "
                        f"({float(predicted_rate_hz):.1f} Hz)"
                    ),
                )

        ax = plt.gca()
        legend_layout_mode = self._apply_standard_legend(ax=ax, location=location)
        fig = plt.gcf()
        try:
            if legend_layout_mode == "outside_right":
                width, height = fig.get_size_inches()
                if width < 16.0:
                    fig.set_size_inches(16.0, height, forward=True)
                fig.subplots_adjust(left=0.10, right=0.55, bottom=0.12, top=0.90)
            elif legend_layout_mode == "outside_bottom":
                width, height = fig.get_size_inches()
                if height < 8.5:
                    fig.set_size_inches(width, 8.5, forward=True)
                fig.subplots_adjust(left=0.10, right=0.97, bottom=0.42, top=0.90)
            else:
                fig.tight_layout()
        except Exception:
            pass
        if filename is not None:
            fig.savefig(filename, bbox_inches="tight", dpi=300)
        if show:
            plt.show()

    def plot_trigger_rate_vs_threshold(self, *args, **kwargs):
        """Alias of :meth:`plotTriggerRateVsThreshold`."""
        return self.plotTriggerRateVsThreshold(*args, **kwargs)

    def plotScoreDistribution(
        self,
        to_compare_config: Optional[ConfigType] = None,
        bins: int = 200,
        x_range: Optional[Tuple[float, float]] = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Histograms of the score of the gammas and of the NSB of a chain (default: the reference), before its threshold; the events an upstream trigger dropped
        are left out. ``target_rate_hz`` / ``score_threshold`` only choose the threshold written in the title.
        """
        if to_compare_config is None:
            result = self.base_config_result
            title_config = self.base_reference_config
        else:
            result = self.get_results(to_compare_config)
            title_config = to_compare_config
        if result is None:
            print("Config not found")
            return
        if not result.get("has_pre_threshold_score", False):
            print(f"Config {title_config} has no '{PRE_THRESHOLD_SCORE_DATASET}' dataset.")
            return

        gamma_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma", drop_gated_out=True)
        nsb_scores = self._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb", drop_gated_out=True)
        if gamma_scores.size == 0 and nsb_scores.size == 0:
            print("No pre-threshold scores found.")
            return

        all_scores = np.concatenate([arr for arr in (gamma_scores, nsb_scores) if arr.size > 0])
        if x_range is None:
            lo = float(np.min(all_scores))
            hi = float(np.max(all_scores))
            if np.isclose(lo, hi):
                hi = lo + 1.0
        else:
            lo, hi = x_range

        edges = np.linspace(lo, hi, bins + 1)
        gamma_hist = np.histogram(gamma_scores, bins=edges)[0] if gamma_scores.size > 0 else np.zeros(bins, dtype=np.int64)
        nsb_hist = np.histogram(nsb_scores, bins=edges)[0] if nsb_scores.size > 0 else np.zeros(bins, dtype=np.int64)
        centers = 0.5 * (edges[:-1] + edges[1:])

        title_config_text = self._generate_title_config_text(
            title_config,
            result=result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
            include_threshold=True,
        )
        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Pre-threshold score distribution - Config: {title_config_text}")
        plt.xlabel("Pre-threshold score")
        plt.ylabel("Events / bin")
        plt.grid()
        plt.yscale("log")
        if gamma_scores.size > 0:
            plt.step(centers, gamma_hist, where="mid", label="Gamma")
        if nsb_scores.size > 0:
            plt.step(centers, nsb_hist, where="mid", label="NSB")

        strategy = self._resolve_trigger_strategy(
            result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
        )
        threshold_value = strategy.get("score_threshold")
        if threshold_value is not None:
            rate_hz = float(strategy.get("trigger_rate_hz", float("nan")))
            plt.axvline(
                threshold_value,
                color="black",
                linestyle="--",
                label=f"threshold={threshold_value:.6g}, rate={rate_hz:.1f} Hz",
            )

        plt.legend()
        plt.show()

    # show the difference relation between the energy distribution and the n_pe distribution for the base configuration (av envent can be high energy but low n_pe or vice versa, because it can be far from the telescope or close to the edge of the camera, etc)
    def plotEnergyVsNpeBase(self, energy_bins: int = 50, n_pe_bins: int = 50, energy_range: Optional[Tuple[float, float]] = None, n_pe_range: Optional[Tuple[float, float]] = None):
        """Two-dimensional histogram of the gammas of the reference chain, energy against photoelectrons (both logarithmic), in a window."""
        r = self.base_config_result
        if r is None:
            print("Base configuration not found.")
            return
        if energy_range is None:
            energy_lo, energy_hi = self._get_default_range(r, "energy", kind="gamma")
        else:
            energy_lo, energy_hi = energy_range
        if n_pe_range is None:
            n_pe_lo, n_pe_hi = self._get_default_range(r, "n_pe", kind="gamma")
        else:
            n_pe_lo, n_pe_hi = n_pe_range
        energy_edges = np.logspace(np.log10(max(energy_lo, 1e-4)), np.log10(energy_hi + 1e-4), energy_bins)
        n_pe_edges = np.logspace(np.log10(max(n_pe_lo, 1e-3)), np.log10(n_pe_hi + 1e-3), n_pe_bins)
        plt.figure(figsize=self._figsize((10, 6)))
        plt.title(f"Energy vs Npe - Base Config: {self.base_reference_config}")
        plt.xlabel("Energy (TeV)")
        plt.ylabel("Npe")
        plt.grid()
        plt.xscale("log") # energy
        plt.yscale("log") # n_pe
        # set the limits for x and y axis to have a better visualization
        plt.xlim(left=max(energy_lo, 1e-4), right=energy_hi + 1e-4)
        plt.ylim(10, n_pe_hi + 1e-3)
        if self._is_h5(r):
            counts = self._histogram2d_stream(r, "energy", "n_pe", kind="gamma", x_bins=energy_edges, y_bins=n_pe_edges)
        else:
            all_energy = np.asarray(r.get("energy", []))
            all_n_pe = np.asarray(r.get("n_pe", []))
            if all_energy.size != all_n_pe.size:
                raise ValueError("Energy and n_pe arrays have different sizes.")
            mfinite = np.isfinite(all_energy) & np.isfinite(all_n_pe)
            all_energy = all_energy[mfinite]
            all_n_pe = all_n_pe[mfinite]
            counts, _, _ = np.histogram2d(all_energy, all_n_pe, bins=[energy_edges, n_pe_edges])

        max_count = float(np.nanmax(counts)) if counts.size else 0.0
        use_log = max_count > 0
        norm = colors.LogNorm(vmin=1, vmax=max_count) if use_log else None
        mesh = plt.pcolormesh(energy_edges, n_pe_edges, counts.T, norm=norm, cmap="viridis", shading="auto")
        plt.colorbar(mesh, label="Number of Events")
        if max_count <= 0:
            print("No events found in the selected energy/n_pe ranges.")
        plt.show()


    def _powerlaw_expected_counts(self, bins: np.ndarray, N: int, slope: float) -> np.ndarray:
        """
        Expected bin counts for dN/dE ~ E^-slope over the given bin edges.
        No randomness (unlike np.random sampling).
        """
        bins = np.asarray(bins, dtype=np.float64)
        if slope == 1.0:
            # integral E^-1 dE = ln(E)
            w = np.log(bins[1:] / bins[:-1])
        else:
            a = 1.0 - slope
            w = (bins[1:] ** a - bins[:-1] ** a) / a
        w = np.clip(w, 0.0, np.inf)
        if w.sum() <= 0:
            return np.zeros(len(bins) - 1, dtype=np.float64)
        w = w / w.sum()
        return (N * w).astype(np.float64)

    def _effective_area_denominator_hist(
        self,
        result: Dict[str, Any],
        use_base_thrown: bool,
        use_theoretical_thrown: bool,
    ) -> np.ndarray:
        # computed for the curve being drawn: its own file and the fold selected for it (a report selects a fold per curve after the plot was
        # initialised), so that N_trig and N_thrown always count the same fold(s)
        if not hasattr(self, "_ea_bins"):
            raise RuntimeError("Internal error: no effective-area binning. Call initPlotEffectiveArea first.")
        if use_theoretical_thrown:
            return self._powerlaw_expected_counts(self._ea_bins, N=self._ea_thrown_total(result), slope=self._ea_slope)

        source = self.base_config_result if use_base_thrown else result
        thrown, _ = self._histogram_stream(source, "energy", kind="gamma", bins=self._ea_bins)
        return thrown.astype(np.float64)

    def _ea_thrown_total(self, result: Dict[str, Any]) -> int:
        """The gamma showers thrown for the events of ``result`` in the selected fold(s): the ``expected_N`` given to the plot, else the file's."""
        n_simulated = self._gamma_simulated_total(result)
        given = getattr(self, "_ea_expected_N", None)
        if given is None:
            if n_simulated is None:
                raise ValueError(
                    "Effective area: the stats file says nothing about the gamma showers simulated (no gamma row in /sources): give their number "
                    "(effective_area_expected_N / expected_N)")
            return int(round(n_simulated))
        if n_simulated is not None and abs(n_simulated - int(given)) > 0.05 * int(given):
            self._warn_once(
                "ea-expected-n",
                f"Effective area: normalising with expected_N={int(given)} thrown showers, but the stats file says {int(n_simulated)} gamma "
                "showers were simulated for the events it holds: Aeff is scaled by their ratio.")
        return int(given)

    def _prepare_effective_area_state(
        self,
        emin_tev: float = EA_DEFAULT_EMIN_TEV,
        emax_tev: float = EA_DEFAULT_EMAX_TEV,
        nbins: int = 25,
        A_gen_m2: float = EA_DEFAULT_A_GEN_M2,
        use_base_thrown: bool = True,
        use_theoretical_thrown: bool = True,
        plot_errors: bool = True,
        expected_N: Optional[int] = None,
        expected_slope: float = EA_DEFAULT_SLOPE,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if (float(emin_tev), float(emax_tev), float(expected_slope), float(A_gen_m2)) != (EA_DEFAULT_EMIN_TEV, EA_DEFAULT_EMAX_TEV, EA_DEFAULT_SLOPE, EA_DEFAULT_A_GEN_M2):
            warnings.warn(f"effective area: emin={emin_tev} TeV, emax={emax_tev} TeV, slope={expected_slope}, A_gen={A_gen_m2} m2 are not the generation setup of the current production "
                          f"({EA_DEFAULT_EMIN_TEV}-{EA_DEFAULT_EMAX_TEV} TeV, E^-{EA_DEFAULT_SLOPE}, {EA_DEFAULT_A_GEN_M2:.6g} m2): the showers thrown are spread over [emin, emax] and A_gen multiplies the "
                          "efficiency, so the area is only right if these ARE the generation range, slope and area of your simulation", RuntimeWarning, stacklevel=2)
        # nbins bins -> nbins+1 edges; points are drawn at the geometric bin centre
        self._ea_bins = np.logspace(np.log10(emin_tev), np.log10(emax_tev), nbins + 1)
        self._ea_A_gen_m2 = float(A_gen_m2)
        self._ea_use_base_thrown = bool(use_base_thrown)
        self._ea_use_theoretical_thrown = bool(use_theoretical_thrown)
        self._ea_plot_errors = bool(plot_errors)

        bins = self._ea_bins
        x_values = np.sqrt(bins[:-1] * bins[1:])

        # Aeff = A_gen * N_trig / N_thrown(theory): N_trig comes from the events in the stats file, N_thrown from the showers SIMULATED for the gammas
        # the selected fold(s) read (``/sources``, scaled by the fold budgets, see StatsFile.simulated), spread as E^-slope over [emin, emax], which
        # must therefore be the generation range of the simulation. ``expected_N`` given by hand replaces the file's count (a warning if they differ).
        # Each curve takes its N_thrown from its own file and fold (_effective_area_denominator_hist); this one is the base's, in the fold selected now.
        self._ea_expected_N = None if expected_N is None else int(expected_N)
        self._ea_slope = float(expected_slope)
        expected_thrown = self._powerlaw_expected_counts(bins, N=self._ea_thrown_total(self.base_config_result), slope=self._ea_slope)
        base_strategy = self._resolve_trigger_strategy(
            self.base_config_result,
            target_rate_hz=self.target_rate_hz,
            score_threshold=self.score_threshold,
        )
        base_all, base_trig = self._histogram_stream(
            self.base_config_result,
            "energy",
            kind="gamma",
            bins=bins,
            score_threshold=base_strategy.get("score_threshold"),
        )
        base_all = base_all.astype(np.float64)
        base_trig = base_trig.astype(np.float64)

        return x_values, expected_thrown, base_all, base_trig

    def initPlotEffectiveAreaCounts(
        self,
        title: str = "",
        emin_tev: float = EA_DEFAULT_EMIN_TEV,
        emax_tev: float = EA_DEFAULT_EMAX_TEV,
        nbins: int = 25,
        show_expected_powerlaw: bool = True,
        expected_N: Optional[int] = None,
        expected_slope: float = EA_DEFAULT_SLOPE,
        x_range=None,
        y_range_counts=None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Start the figure "events per energy bin": the gammas of the reference chain, all and triggered, and optionally the power law the simulation threw
        (``show_expected_powerlaw``, ``expected_N`` showers of slope ``expected_slope``). Add the chains with :meth:`addPlotEffectiveAreaCounts`.
        """
        self._reset_custom_legend_state()
        self.target_rate_hz = target_rate_hz
        self.score_threshold = score_threshold
        x_values, expected_thrown, base_all, base_trig = self._prepare_effective_area_state(
            emin_tev=emin_tev,
            emax_tev=emax_tev,
            nbins=nbins,
            expected_N=expected_N,
            expected_slope=expected_slope,
        )

        plt.figure(figsize=self._figsize((17, 7)), constrained_layout=True)
        counts_line = self._format_counts_line()
        title_parts = [title, "Number of simulated and triggered events", counts_line]
        plt.title("\n".join([p for p in title_parts if p]))

        if show_expected_powerlaw:
            plt.plot(x_values, expected_thrown, color="blue", linestyle="--", label="Expected thrown (power law)")

        plt.plot(x_values, base_all, color="green", linestyle="--", label="All gamma events (base)")
        plt.plot(x_values, base_trig, color="red", linestyle="--", label="Triggered events (base)")

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Energy (TeV)")
        plt.ylabel("Events / bin")
        plt.grid(True, which="both", alpha=0.3)

        if x_range is not None:
            plt.xlim(x_range)
        if y_range_counts is not None:
            plt.ylim(y_range_counts)

    def initPlotEffectiveArea(
        self,
        title: str = "",
        emin_tev: float = EA_DEFAULT_EMIN_TEV,
        emax_tev: float = EA_DEFAULT_EMAX_TEV,
        nbins: int = 25,
        A_gen_m2: float = EA_DEFAULT_A_GEN_M2,
        use_base_thrown: bool = True,
        use_theoretical_thrown: bool = True,
        plot_errors: bool = True,
        expected_N: Optional[int] = None,
        expected_slope: float = EA_DEFAULT_SLOPE,
        x_range=None,
        y_range_aeff=None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """
        Single-panel effective-area plot.

        - Aeff(E) = A_gen_m2 * N_trig(E) / N_thrown(E)
        - By default N_thrown(E) is the analytic power-law expectation for the
          CORSIKA generation setup, which matches the older plotting code more closely.
        - If use_theoretical_thrown=False and use_base_thrown=True, N_thrown(E) is
          taken from the base configuration gamma histogram.
        """
        self._reset_custom_legend_state()
        self.target_rate_hz = target_rate_hz
        self.score_threshold = score_threshold
        x_values, _, _, base_trig = self._prepare_effective_area_state(
            emin_tev=emin_tev,
            emax_tev=emax_tev,
            nbins=nbins,
            A_gen_m2=A_gen_m2,
            use_base_thrown=use_base_thrown,
            use_theoretical_thrown=use_theoretical_thrown,
            plot_errors=plot_errors,
            expected_N=expected_N,
            expected_slope=expected_slope,
        )

        plt.figure(figsize=self._figsize((17, 7)), constrained_layout=True)
        counts_line = self._format_counts_line()
        title_parts = [title, "Trigger effective collection area", counts_line]
        plt.title("\n".join([p for p in title_parts if p]))

        thrown_for_base = self._effective_area_denominator_hist(
            result=self.base_config_result,
            use_base_thrown=bool(use_base_thrown),
            use_theoretical_thrown=bool(use_theoretical_thrown),
        )
        aeff_base, sigma_base = self._aeff_from_hist(base_trig, thrown_for_base, A_gen_m2)

        if plot_errors:
            plt.errorbar(x_values, aeff_base, yerr=sigma_base, fmt="-o", capsize=3, label="Base")
        else:
            plt.plot(x_values, aeff_base, "-o", label="Base")

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Energy (TeV)")
        plt.ylabel("Effective Area (m²)" if A_gen_m2 != 1.0 else "Aeff (A_gen units)")
        plt.grid(True, which="both", alpha=0.3)

        if x_range is not None:
            plt.xlim(x_range)
        if y_range_aeff is not None:
            plt.ylim(y_range_aeff)

    def _aeff_from_hist(self, trig_hist: np.ndarray, thrown_hist: np.ndarray, A_gen_m2: float):
        trig_hist = np.asarray(trig_hist, dtype=np.float64)
        thrown_hist = np.asarray(thrown_hist, dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            aeff = (trig_hist / thrown_hist) * float(A_gen_m2)
            sigma = (np.sqrt(trig_hist) / thrown_hist) * float(A_gen_m2)

        aeff = np.nan_to_num(aeff, nan=0.0, posinf=0.0, neginf=0.0)
        sigma = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
        return aeff, sigma


    def _gamma_trigger_hist(
        self,
        result: dict,
        bins: np.ndarray,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Return only the triggered gamma histogram for a config (1 pass for that config)."""
        strategy = self._resolve_trigger_strategy(
            result,
            target_rate_hz=target_rate_hz,
            score_threshold=score_threshold,
        )
        _, trig = self._histogram_stream(
            result,
            "energy",
            kind="gamma",
            bins=bins,
            score_threshold=strategy.get("score_threshold"),
        )
        return trig.astype(np.float64)

    def addPlotEffectiveAreaCounts(
        self,
        to_compare_config,
        label: str = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """Add the triggered events per energy bin of a chain to the figure started by :meth:`initPlotEffectiveAreaCounts` (``RuntimeError`` without it)."""
        to_compare_result = self.get_results(to_compare_config)
        if to_compare_result is None:
            print("Configuration to compare not found.")
            return

        if not hasattr(self, "_ea_bins"):
            raise RuntimeError("Call initPlotEffectiveAreaCounts(...) first.")

        if label is None and self._is_base_config(result=to_compare_result):
            return

        compare_target_rate_hz = self.target_rate_hz if target_rate_hz is None else target_rate_hz
        compare_score_threshold = self.score_threshold if score_threshold is None else score_threshold
        trig = self._gamma_trigger_hist(
            to_compare_result,
            bins=self._ea_bins,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        x_values = np.sqrt(self._ea_bins[:-1] * self._ea_bins[1:])

        strategy = self._resolve_trigger_strategy(
            to_compare_result,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        rate = float(strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate,
                threshold_override=strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        curve_color = self._get_config_plot_color(to_compare_config)
        plt.plot(x_values, trig, linestyle=self._get_fold_plot_linestyle(),
                 label=f"Triggered ({label})", color=curve_color)

    def addPlotEffectiveArea(
        self,
        to_compare_config,
        label: str = None,
        A_gen_m2: float = None,
        use_base_thrown: bool = None,
        use_theoretical_thrown: bool = None,
        plot_errors: bool = None,
        target_rate_hz: Optional[float] = None,
        score_threshold: Optional[float] = None,
    ):
        """
        Adds a config on the effective-area plot.
        """
        to_compare_result = self.get_results(to_compare_config)
        if to_compare_result is None:
            print("Configuration to compare not found.")
            return

        if not hasattr(self, "_ea_bins"):
            raise RuntimeError("Call initPlotEffectiveArea(...) first.")

        bins = self._ea_bins

        if label is None and self._is_base_config(result=to_compare_result):
            return

        if A_gen_m2 is None:
            A_gen_m2 = getattr(self, "_ea_A_gen_m2", 1.0)
        if use_base_thrown is None:
            use_base_thrown = getattr(self, "_ea_use_base_thrown", True)
        if use_theoretical_thrown is None:
            use_theoretical_thrown = getattr(self, "_ea_use_theoretical_thrown", True)
        if plot_errors is None:
            plot_errors = getattr(self, "_ea_plot_errors", True)

        thrown = self._effective_area_denominator_hist(
            result=to_compare_result,
            use_base_thrown=bool(use_base_thrown),
            use_theoretical_thrown=bool(use_theoretical_thrown),
        )

        compare_target_rate_hz = self.target_rate_hz if target_rate_hz is None else target_rate_hz
        compare_score_threshold = self.score_threshold if score_threshold is None else score_threshold
        trig = self._gamma_trigger_hist(
            to_compare_result,
            bins=bins,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        x_values = np.sqrt(bins[:-1] * bins[1:])

        strategy = self._resolve_trigger_strategy(
            to_compare_result,
            target_rate_hz=compare_target_rate_hz,
            score_threshold=compare_score_threshold,
        )
        rate = float(strategy.get("trigger_rate_hz", 0.0))
        if label is None:
            label = self.generate_label_text(
                to_compare_config,
                rate,
                threshold_override=strategy.get("reference_threshold"),
            )
        else:
            label = f"{label}; {self._rate_suffix(rate)}"

        aeff, sigma = self._aeff_from_hist(trig, thrown, A_gen_m2)
        curve_color = self._get_config_plot_color(to_compare_config)
        curve_linestyle = self._get_fold_plot_linestyle()
        if plot_errors:
            plt.errorbar(x_values, aeff, yerr=sigma, fmt="o", linestyle=curve_linestyle,
                         capsize=3, label=label, color=curve_color)
        else:
            plt.plot(x_values, aeff, marker="o", linestyle=curve_linestyle, label=label, color=curve_color)



# # -----------------------------
# if __name__ == "__main__":
#     plotter = StatPlotter(
#         base_reference_config=[("baselinesubstractor", {}), ("digital_sum", {'threshold_flower': 322, 'mode': 'triplet'})],
#         stat_folder="sample/",
#     )
#     # add a absolute plot
#     plotter.initPlotAbsolute(title="Absolute Efficiency Ratio", x_range=(55, 375), y_range=(0, 1.2), metrics="n_pe", bins=35)
#     plotter.addPlotAbsolute(
#         to_compare_config=[("baselinesubstractor", {}), ("digital_sum", {'threshold_flower': 322, 'mode': 'triplet'})],
#         label="Base Config",
#     )


#     # show plot
#     plotter.showPlot(filename="absolute_efficiency.png", show=True)
