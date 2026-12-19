#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""The numbers and the report of statistics files (format ``stats_v2``, written by ``compute_statistics``; see :mod:`triggerkit.Statistics.stats_file`).

A chain is named by a *config*: a list of ``(stage name, parameters)``, one per stage, for instance
``[("digital_sum", {"threshold_flower": 2229, "mode": "patch7"})]``. :class:`StatPlotter` reads the statistics files of one or several folders and finds, for a
config, the file whose stored chain has the same stages with the SAME parameters: every parameter the file stores must be in the config with the same value
(only ``id``, ``ring_weights`` and ``kernel_weights`` may be left out). In a report, a config that names no file is listed as skipped (the reference config must name one). A ``"uuid"``
parameter in a config pins one run instead (:meth:`StatPlotter.pinned_uuid`).

The files store no threshold and no rate. A chain is read at the threshold you choose, with one of two arguments (not both):

* ``target_rate_hz``: the threshold that gives this NSB rate, found from the NSB scores of the file;
* ``score_threshold``: this threshold.

With neither, a chain is read at the threshold it was described with (the one of its stored chain). A chain that stored no score cannot be read at another
threshold: the decisions stored in the file are used, with a warning.

What it gives:

* the report, :meth:`StatPlotter.generateReport`: one HTML page of interactive figures (and a PDF printed from it), see the documentation page "Reports".
  The figures are made by :mod:`triggerkit.Statistics.report` (Plotly), which asks this class for every number;
* the numbers themselves: :meth:`StatPlotter.find_score_threshold_for_target_rate`, :meth:`StatPlotter.get_trigger_rate_curve`,
  :meth:`StatPlotter.getEfficiencyVsTriggerRateCurves`, :meth:`StatPlotter.compute_efficiency_absolute`, :meth:`StatPlotter.compute_efficiency_ratio`.

numpy and h5py only (no TensorFlow, no matplotlib); the report also needs plotly.
"""

from __future__ import annotations

import os
import json
import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import colorsys

import numpy as np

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
from .chains import PLOTTER_FOLD as _FOLD_UNSET  # noqa: E402  (the same sentinel as Chain.fold, defined where it has no dependency)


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
    """The statistics files of one or several folders, and the numbers and the report that compare the chains they hold (see the module docstring).

    Parameters
    ----------
    base_reference_config : config
        The chain every ratio is taken against, and whose events give the default ranges of the figures. ``ValueError`` when no file of the folders holds it.
    stat_folder : str or list of str
        Folder(s) of the statistics files (``*.h5``, ``*.hdf5``). A file that cannot be read is skipped with a message.
    allow_h5 : bool
        ``False`` reads no file (the reference config is then not found).
    float_atol, float_rtol : float
        Tolerances used to compare the numbers of a config with those stored in a file.
    fold : str or None
        The fold that is read (a file holds several: rotations, NSB conditions, ...). ``None``: all the folds together.
        In a report, a ``(config, fold)`` entry reads one chain under another fold.
    """

    def __init__(
        self,
        base_reference_config: ConfigType = [("digital_sum", {"threshold_flower": 2229, "mode": "patch7"})],
        stat_folder: Union[str, List[str]] = "output_gamma",
        allow_h5: bool = True,
        float_atol: float = 1e-6,
        float_rtol: float = 1e-5,
        fold: Optional[str] = None,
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

        # the binning and the threshold the efficiencies are computed with (set by the report before each figure)
        self.metrics = "n_pe"
        self.x_range = None
        self.nbins = 50
        self.target_rate_hz = None
        self.score_threshold = None
        # The first eight: blue, orange, aqua, yellow, magenta, green, violet, red. The ORDER matters: neighbours stay apart for the three common
        # colour-vision deficiencies (worst neighbouring pair: CIE delta E 11.8). The four after them are only reached by a ninth chain and more.
        self._distinct_plot_palette = [
            "#257DE0",
            "#F47230",
            "#00B894",
            "#F2A600",
            "#EE7FAC",
            "#008A17",
            "#6A4CE2",
            "#EC4647",
            "#6C7C32",
            "#778AAE",
            "#862A16",
            "#750D86",
        ]

        self._roc_auc_cache: Dict[Any, float] = {}
        self._score_threshold_cache: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
        self._score_rate_cache: Dict[Tuple[str, float, str], float] = {}
        # (path, fold) -> stored NSB rate; the file is immutable once written
        self._fold_rate_cache: Dict[Tuple[str, str], Optional[float]] = {}
        # (path, fold, binning) -> n_pe histogram of the gamma events (sanity check)
        self._npe_hist_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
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
        return self._rgb_to_hex(colorsys.hsv_to_rgb(hue, 0.68, 0.88))

    @staticmethod
    def _hex_to_rgb(color: str) -> Tuple[float, float, float]:
        """``"#RRGGBB"`` as three numbers between 0 and 1."""
        value = color.lstrip("#")
        return tuple(int(value[k:k + 2], 16) / 255.0 for k in (0, 2, 4))

    @staticmethod
    def _rgb_to_hex(rgb) -> str:
        return "#" + "".join(f"{int(round(max(0.0, min(1.0, float(c))) * 255.0)):02x}" for c in rgb)

    def _get_config_plot_color(self, config: ConfigType) -> str:
        config_key = self._config_color_key(config)
        if config_key in self._active_plot_colors:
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
        r, g, b = self._hex_to_rgb(base_hex)
        if delta >= 0:
            r, g, b = (r + (1.0 - r) * delta, g + (1.0 - g) * delta, b + (1.0 - b) * delta)
        else:
            f = -delta
            r, g, b = (r * (1.0 - f), g * (1.0 - f), b * (1.0 - f))
        return self._rgb_to_hex((r, g, b))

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
    # What the report says about a chain
    # ----------------------------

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
                kind = {"max": "TDmax", "or": "TDor", "msb_or": "TDmsbor"}.get(params.get("neighbor_reduce"), "TD")      # TDSCAN-max / -or: the max / the OR of each ring instead of its sum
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
                if params.get("neighbor_reduce") in ("max", "or", "msb_or"):
                    parts.append(f"neighbor_reduce={params.get('neighbor_reduce')}")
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


    # Colours of the report figures: one surface (the page of the PDF), near-black text, grey for what is not data.

    # Where a legend may sit inside the axes, in the order they are tried.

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

    def generateReport(self, configs: List[Any], output_dir: str = "stat_report", **options) -> str:
        """Write the report that compares ``configs`` under ``output_dir`` and return the path of ``report.html``: one page of interactive figures (a
        click on a legend entry hides its curve, the wheel zooms), each figure also alone in ``figures/<name>.html``, and ``report.pdf`` printed from the
        page when the machine has a Chromium. Every option is described in :func:`triggerkit.Statistics.report.generate_report`, which this runs.
        """
        from triggerkit.Statistics.report import generate_report
        return generate_report(self, configs, output_dir=output_dir, **options)

    def generate_report(self, *args, **kwargs) -> str:
        """Alias of :meth:`generateReport`."""
        return self.generateReport(*args, **kwargs)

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
                kind = {"max": "tdmax", "or": "tdor", "msb_or": "tdmsbor"}.get(params.get("neighbor_reduce"), "td")
                label += f"{kind} e{eps_xy}/{eps_t}{id_txt}{pad_txt}{quantize_txt}{quantize_step_txt}; "
            elif st == "dbscan":
                label += f"db eps={params.get('eps'):.2f} min={params.get('min_points')} t={params.get('time_norm'):.2f}; "
            elif st == "baselinesubstractor" or st == "fadc":
                label += "fadc; "
            elif st == "digital_sum":
                # label += f"DS{params.get('threshold_flower')} {params.get('mode')}; "
                # sometime threhsold is missing in params
                if params.get("threshold_flower") is not None:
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
        return f"{rate_hz / 1e3:.1f} kHz"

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

    # show the difference relation between the energy distribution and the n_pe distribution for the base configuration (av envent can be high energy but low n_pe or vice versa, because it can be far from the telescope or close to the edge of the camera, etc)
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
