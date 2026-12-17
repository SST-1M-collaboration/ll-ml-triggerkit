"""The statistics report: the figures that compare trigger chains, written as an interactive HTML page.

``generate_report(plotter, ...)`` is what ``StatPlotter.generateReport`` runs. The numbers come from the ``StatPlotter`` (thresholds at a
target NSB rate, efficiencies with Wilson errors, ratios, rate curves, folds); the figures are made by ``figures`` and the page by
``html_report``. A figure is only drawn when the chains can be compared: same number of events and same n_pe distribution in every file
(``StatPlotter.sanity_check_configs``).
"""

import html
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import figures
from .chains import Chain, FpgaTiming
from .html_report import HtmlReport, export_svg, print_pdf
from .metrics import count_fired, roc_curve
from .StatPlotter import (compute_ratio_with_errors, EA_DEFAULT_A_GEN_M2, EA_DEFAULT_EMAX_TEV, EA_DEFAULT_EMIN_TEV, EA_DEFAULT_SLOPE, PRE_THRESHOLD_SCORE_DATASET, _FOLD_UNSET)

ConfigType = List[Tuple[str, Dict[str, Any]]]
Item = Tuple[ConfigType, str, Any]          # (config, label, fold)

GROUP_RATES = "NSB rate and threshold"
GROUP_GAMMA = "Gamma efficiency"
GROUP_PARTICLES = "Protons and muons"
GROUP_SAMPLE = "The sample"
GROUP_FOLDS = "Cross-validation"
GROUP_CHAINS = "One chain at a time"

_BINNED_HOVER = "<b>%{y:.3f}</b>  (-%{customdata[0]:.3f} / +%{customdata[1]:.3f})"


def _thin(x: np.ndarray, y: np.ndarray, max_points: Optional[int], keep_ends: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """At most about ``max_points`` points of a long curve: evenly spaced ones, plus the first and last ``keep_ends`` (the tail of a rate curve
    is made of a few NSB events: each of its steps is kept)."""
    if max_points is None or x.size <= max_points:
        return x, y
    index = np.unique(np.concatenate([np.linspace(0, x.size - 1, int(max_points), dtype=int), np.arange(min(keep_ends, x.size)),
                                      np.arange(max(x.size - keep_ends, 0), x.size)]))
    return x[index], y[index]


class _Report:
    """One run of the report: the options, the chains, and one method per figure."""

    def __init__(self, plotter, target_rate_hz: Optional[float]):
        self.p = plotter
        self.target_rate_hz = target_rate_hz
        self.page: Optional[HtmlReport] = None
        self.skipped: List[str] = []

    # ------------------------------------------------------------------ helpers
    def _dash(self) -> str:
        return figures.DASH[self.p._get_fold_plot_linestyle()]

    def _named(self, label: str, rate: float) -> str:
        return f"{label}; {self.p._rate_suffix(rate)}"

    def _comparable(self, items: Sequence[Item]) -> bool:
        if not self.p.sanity_check_configs([cfg for cfg, _label, _fold in items]):
            print("Sanity check failed: configurations have different number of events or n_pe distributions.")
            return False
        print("Sanity check passed: all configurations have consistent number of events and n_pe distributions.")
        return True

    def _reference_text(self) -> str:
        return self.p._generate_title_config_text(self.p.base_reference_config, result=self.p.base_config_result, target_rate_hz=self.target_rate_hz,
                                                  score_threshold=None, include_threshold=True)

    def _target_key(self) -> Optional[Dict[str, Any]]:
        if self.target_rate_hz is None or float(self.target_rate_hz) <= 0.0:
            return None
        return figures.legend_key(f"target rate {float(self.target_rate_hz) / 1e3:g} kHz", color=figures.MUTED, dash="dash")

    # ------------------------------------------------------------------ efficiency against n_pe or energy
    def _set_binning(self, metric: str, x_range, bins: int) -> None:
        p = self.p
        p.x_range, p.metrics, p.nbins = x_range, p._normalize_metric_name(metric), int(bins)
        p.target_rate_hz, p.score_threshold = self.target_rate_hz, None

    def absolute(self, items: Sequence[Item], title: str, *, metrics: str, x_range, y_range, bins: int, **_ignored) -> Optional[figures.Figure]:
        """Efficiency of every chain against n_pe or energy, with Wilson error bars. The legend gives the NSB rate and the AUC of each chain."""
        p = self.p
        self._set_binning(metrics, x_range, bins)
        subtitle = p._format_counts_line()
        traces = []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None:
                continue
            stats = p._compute_efficiency_absolute_stats(result, target_rate_hz=self.target_rate_hz, score_threshold=None)
            rate = float(stats["trigger_strategy"].get("trigger_rate_hz", 0.0))
            auc = p._config_roc_auc(result)
            name = self._named(label, rate) + (f"; AUC {auc * 100.0:.1f} %" if np.isfinite(auc) else "; AUC n/a")
            traces.append(figures.curve(stats["bin_centers"], stats["efficiency"], name, p._get_config_plot_color(cfg), err=(stats["err_low"], stats["err_high"]),
                                        dash=self._dash(), hover=_BINNED_HOVER, custom=np.column_stack([stats["err_low"], stats["err_high"]]).tolist()))
        if not traces:
            return None
        layout = figures.layout(title, subtitle, hover="x unified",
                                x=figures.axis(p._metric_xlabel(p.metrics), log=True, limits=(max(x_range[0], 1e-3), x_range[1]) if x_range is not None else None),
                                y=figures.axis("Efficiency", limits=y_range))
        return figures.figure(traces, layout)

    def at_fpga_rate(self, timed: Sequence[Tuple[Item, FpgaTiming]], title: str, *, output_rate_hz: float, metrics: str, x_range, y_range,
                     bins: int) -> Tuple[Optional[figures.Figure], List[List[str]]]:
        """Efficiency against n_pe (or energy) of the chains with an FPGA timing, each fed with as many NSB windows as it can take and with its
        threshold lowered until its output is ``output_rate_hz`` (no pre-trigger; a hypothetical case, the CNNs cannot look at every window).

        Input: ``min(f_max, 1 / window)`` NSB windows per second, ``window`` being the time one NSB event of the statistics stands for (a design faster
        than that, the TDSCAN, sees every window). Share of the windows it may let through: ``output_rate_hz / input``. Threshold: the one that lets that
        share of the NSB windows of the statistics through, i.e. the threshold of the NSB rate ``share / window`` of the statistics. Returns the figure
        and the rows of its table."""
        p = self.p
        self._set_binning(metrics, x_range, bins)
        traces, rows = [], []

        def hz(value: float) -> str:                  # from tens of Hz to hundreds of MHz (a streaming design: one event per clock)
            for unit, scale in (("MHz", 1e6), ("kHz", 1e3)):
                if value >= scale:
                    return f"{value / scale:.1f} {unit}"
            return f"{value:.0f} Hz"
        for (cfg, label, fold), timing in timed:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                continue
            window = float(p._nsb_window_sec(result))
            nsb = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
            f_max = timing.max_rate_hz
            input_hz = min(f_max, 1.0 / window)
            share = min(float(output_rate_hz) / input_hz, 1.0)
            stats_rate = share / window                                   # the NSB rate of the statistics that lets this share through
            _thresholds, rates = p._get_result_trigger_rate_curve(result)
            highest = float(np.nanmax(rates)) if rates.size else 0.0
            lowest = 1.0 / (max(nsb.size, 1) * window)                    # one NSB window of the sample
            note = " (above the highest rate measured)" if stats_rate > highest else " (below one NSB window of the sample)" if stats_rate < lowest else ""
            stats = p._compute_efficiency_absolute_stats(result, target_rate_hz=min(stats_rate, highest), score_threshold=None)
            strategy = stats["trigger_strategy"]
            threshold = strategy.get("score_threshold")
            comparison = result.get("threshold_comparison", "gt")
            passed = float(count_fired(nsb, np.array([float(threshold)]), comparison)[0]) / nsb.size if nsb.size and threshold is not None else float("nan")
            output = input_hz * passed
            name = f"{label}; in {hz(input_hz)}, {100.0 * passed:.3g} % pass, out {hz(output)}"
            traces.append(figures.curve(stats["bin_centers"], stats["efficiency"], name, p._get_config_plot_color(cfg), err=(stats["err_low"], stats["err_high"]),
                                        dash=self._dash(), hover=_BINNED_HOVER, custom=np.column_stack([stats["err_low"], stats["err_high"]]).tolist()))
            gammas = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma")
            fired = (f"{100.0 * float(count_fired(gammas, np.array([float(threshold)]), comparison)[0]) / gammas.size:.1f} %"
                     if gammas.size and threshold is not None and np.isfinite(float(threshold)) else "n/a")
            latency = "n/a" if timing.latency_cycles is None else f"{timing.latency_cycles} ({timing.latency_us:.2f} µs)"
            rows.append([label, f"{timing.clock_ns:g} ns", str(int(timing.interval_cycles)), latency, hz(f_max), hz(input_hz),
                         f"{100.0 * passed:.3g} %", hz(stats_rate) + note, hz(output), fired, timing.source or "-"])
        if not traces:
            return None, rows
        subtitle = (f"pure NSB in at min(f_max, one window per {window * 1e9:g} ns), threshold lowered to {hz(float(output_rate_hz))} out; "
                    "no pre-trigger (hypothetical)")
        if len(traces) == 1:                 # one curve has no legend: its name and rates go in the subtitle
            subtitle = f"{traces[0]['name']}<br>{subtitle}"
        layout = figures.layout(title, subtitle, hover="x unified", title_gap=14 + (18 if len(traces) == 1 else 0),       # two lines of subtitle
                                x=figures.axis(p._metric_xlabel(p.metrics), log=True, limits=(max(x_range[0], 1e-3), x_range[1]) if x_range is not None else None),
                                y=figures.axis("Efficiency", limits=y_range))
        return figures.figure(traces, layout), rows

    def ratio(self, items: Sequence[Item], title: str, *, metrics: str, x_range, y_range, bins: int, view_x_range=None, **_ignored) -> Optional[figures.Figure]:
        """Efficiency of every chain divided by the efficiency of the reference chain, at the same NSB rate, against n_pe or energy.
        ``view_x_range``: the part of the axis shown at first; the bins are those of ``x_range``."""
        p = self.p
        self._set_binning(metrics, x_range, bins)
        subtitle = f"Reference: {self._reference_text()}  ·  {p._format_counts_line()}"
        traces = []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None:
                continue
            model = p.compute_efficiency_ratio(result, base_target_rate_hz=self.target_rate_hz, base_score_threshold=None,
                                               compare_target_rate_hz=self.target_rate_hz, compare_score_threshold=None)
            rate = float(p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz, score_threshold=None).get("trigger_rate_hz", 0.0))
            traces.append(figures.curve(model["bin_centers"], model["efficiency"], self._named(label, rate), p._get_config_plot_color(cfg),
                                        err=(model["err_low"], model["err_high"]), dash=self._dash(), hover=_BINNED_HOVER,
                                        custom=np.column_stack([model["err_low"], model["err_high"]]).tolist()))
        if not traces:
            return None
        shown = view_x_range if view_x_range is not None else x_range
        layout = figures.layout(title, subtitle, hover="x unified",
                                x=figures.axis(p._metric_xlabel(p.metrics), log=True, limits=(max(shown[0], 1e-3), shown[1]) if shown is not None else None),
                                y=figures.axis("Efficiency ratio", limits=y_range), shapes=[figures.line_y(1.0)])
        return figures.figure(traces, layout)

    # ------------------------------------------------------------------ NSB rate, threshold
    def _rate_curve(self, cfg, max_points: Optional[int]):
        """``(result, thresholds, rates)`` of a chain, thinned, or None when it stored no score."""
        result = self.p.get_results(cfg)
        if result is None or not result.get("has_pre_threshold_score", False):
            return None
        thresholds, rates_hz = self.p.get_trigger_rate_curve(to_compare_config=cfg)
        if thresholds.size == 0:
            return None
        thresholds, rates_hz = _thin(np.asarray(thresholds, dtype=np.float64), np.asarray(rates_hz, dtype=np.float64), max_points)
        return result, thresholds, rates_hz

    def trigger_rate_vs_threshold(self, items: Sequence[Item], title: str, *, max_points: Optional[int] = 3_000, threshold_lines: bool = True,
                                  **_ignored) -> Optional[figures.Figure]:
        """NSB rate against the threshold of every chain (a staircase), the target rate as a horizontal line, and for each chain the
        threshold that gives it as a dotted vertical line of its colour."""
        p = self.p
        traces, shapes = [], []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            found = self._rate_curve(cfg, max_points)
            if found is None:
                continue
            result, thresholds, rates_hz = found
            strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
            color = p._get_config_plot_color(cfg)
            keep = rates_hz > 0
            traces.append(figures.curve(thresholds[keep], rates_hz[keep], self._named(label, float(strategy.get("trigger_rate_hz", 0.0))), color, dash=self._dash(),
                                        markers=False, step=True, hover="threshold %{x:.6g}<br><b>%{y:.4s}Hz</b>"))
            threshold = strategy.get("score_threshold")
            if self.target_rate_hz is not None and threshold_lines and threshold is not None and np.isfinite(threshold):
                shapes.append(figures.line_x(float(threshold), color=color, dash="dot", width=1.2))
        if not traces:
            return None
        if self.target_rate_hz is not None:
            shapes.append(figures.line_y(float(self.target_rate_hz)))
            traces.append(self._target_key())
        layout = figures.layout(title, x=figures.axis("Threshold"), y=figures.axis("NSB trigger rate", log=True, rate=True), shapes=shapes)
        return figures.figure(traces, layout)

    def trigger_rate_vs_threshold_normalized(self, items: Sequence[Item], title: str, *, max_points: Optional[int] = 3_000, **_ignored) -> Optional[figures.Figure]:
        """The same staircases with the threshold of each chain brought to [0, 1]: (threshold - smallest) / (largest - smallest), over the
        thresholds its NSB scores give. 0 is then the threshold every NSB window passes and 1 the one none passes, whatever the scale and the
        sign of the scores (a CNN gives negative ones), so the SHAPES of all the chains sit on one axis.

        With a target rate, the legend gives the rate of each chain at that target and a dotted line marks its threshold, as in the figure
        that is not normalised. Without one, both are read at the threshold the chain was described with.
        """
        p = self.p
        traces, shapes = [], []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            found = self._rate_curve(cfg, max_points)
            if found is None:
                continue
            result, thresholds, rates_hz = found
            finite = np.isfinite(thresholds) & (np.abs(thresholds) < np.finfo(np.float32).max)      # a +inf NSB score (a diverged model) gives a +inf threshold
            thresholds, rates_hz = thresholds[finite], rates_hz[finite]
            if thresholds.size < 2:
                continue
            smallest, largest = float(np.min(thresholds)), float(np.max(thresholds))
            if not largest > smallest:
                print(f"Config {cfg}: one threshold only ({smallest}), cannot normalize.")
                continue
            if self.target_rate_hz is not None:
                strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
            else:
                reference = result.get("reference_threshold")
                # the rate of THIS fold at the threshold the file was described with (the rate stored in the file is the same for every fold)
                strategy = p._resolve_trigger_strategy(result, score_threshold=float(reference)) if reference is not None else p._resolve_trigger_strategy(result)
            color = p._get_config_plot_color(cfg)
            keep = rates_hz > 0
            traces.append(figures.curve((thresholds[keep] - smallest) / (largest - smallest), rates_hz[keep], self._named(label, float(strategy.get("trigger_rate_hz", 0.0))),
                                        color, dash=self._dash(), markers=False, step=True, hover="normalised threshold %{x:.4f}<br><b>%{y:.4s}Hz</b>"))
            threshold = strategy.get("score_threshold")
            if threshold is not None and np.isfinite(threshold):
                shapes.append(figures.line_x((float(threshold) - smallest) / (largest - smallest), color=color, dash="dot", width=1.2))
        if not traces:
            return None
        if self.target_rate_hz is not None:
            shapes.append(figures.line_y(float(self.target_rate_hz)))
            traces.append(self._target_key())
        layout = figures.layout(title, "threshold of each chain: 0 = its smallest (every NSB window passes), 1 = its largest (none passes)",
                                x=figures.axis("(threshold − smallest) / (largest − smallest), per chain", limits=(-0.02, 1.02)),
                                y=figures.axis("NSB trigger rate", log=True, rate=True), shapes=shapes)
        return figures.figure(traces, layout)

    def efficiency_vs_trigger_rate(self, items: Sequence[Item], title: str, *, max_points: Optional[int] = 3_000, **_ignored) -> Optional[figures.Figure]:
        """Gamma efficiency (triggered / gammas read) of every chain against the NSB rate, with a dot at the target rate."""
        p = self.p
        p.target_rate_hz, p.score_threshold = self.target_rate_hz, None
        subtitle = p._format_counts_line()
        traces = []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                continue
            data = p.getEfficiencyVsTriggerRateCurves(to_compare_config=cfg, metric="energy", metric_bins=None, max_points=max_points)
            strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
            marker_rate = float(strategy.get("trigger_rate_hz", float("nan")))
            thresholds, rates_hz = np.asarray(data["thresholds"], dtype=np.float64), np.asarray(data["rates_hz"], dtype=np.float64)
            efficiency = np.asarray(data["efficiency"], dtype=np.float64)
            keep = np.isfinite(rates_hz) & (rates_hz > 0.0) & np.isfinite(efficiency)
            if not np.any(keep):
                continue
            name = self._named(label, marker_rate) if np.isfinite(marker_rate) else label
            color = p._get_config_plot_color(cfg)
            traces.append(figures.curve(rates_hz[keep][::-1], efficiency[keep][::-1], name, color, dash=self._dash(), markers=False, group=name,
                                        hover="%{x:.4s}Hz<br><b>%{y:.4f}</b>"))
            threshold = strategy.get("score_threshold")
            if self.target_rate_hz is not None and threshold is not None and thresholds.size and np.isfinite(marker_rate) and marker_rate > 0.0:
                at = int(np.argmin(np.abs(thresholds - float(threshold))))
                if np.isfinite(efficiency[at]):
                    dot = figures.curve([marker_rate], [efficiency[at]], name, color, lines=False, group=name, in_legend=False, hover="%{x:.4s}Hz<br><b>%{y:.4f}</b>")
                    dot["marker"].update(size=9, line={"color": figures.SURFACE, "width": 1.5})
                    traces.append(dot)
        if not traces:
            return None
        shapes = []
        if self._target_key() is not None:
            shapes.append(figures.line_x(float(self.target_rate_hz)))
            traces.append(self._target_key())
        layout = figures.layout(title, subtitle, x=figures.axis("NSB trigger rate", log=True, rate=True), y=figures.axis("Gamma efficiency", limits=(0.0, 1.05)), shapes=shapes)
        return figures.figure(traces, layout)

    # ------------------------------------------------------------------ effective area
    def _effective_area_state(self, emin_tev, emax_tev, nbins, expected_N, expected_slope, A_gen_m2=EA_DEFAULT_A_GEN_M2):
        p = self.p
        p.target_rate_hz, p.score_threshold = self.target_rate_hz, None
        return p._prepare_effective_area_state(emin_tev=emin_tev, emax_tev=emax_tev, nbins=nbins, A_gen_m2=A_gen_m2, expected_N=expected_N,
                                               expected_slope=expected_slope)

    def effective_area_counts(self, items: Sequence[Item], title: str, *, emin_tev, emax_tev, nbins, expected_slope, expected_N=None, **_ignored) -> Optional[figures.Figure]:
        """Events per energy bin: the showers thrown (the power law of the simulation), the gammas read, and the gammas each chain triggers."""
        p = self.p
        x_values, expected_thrown, base_all, base_trig = self._effective_area_state(emin_tev, emax_tev, nbins, expected_N, expected_slope)
        subtitle = "Number of simulated and triggered events  ·  " + p._format_counts_line()
        hover = "<b>%{y:.4g}</b>"
        traces = [figures.curve(x_values, expected_thrown, "Showers thrown (power law)", figures.MUTED, dash="dash", markers=False, hover=hover),
                  figures.curve(x_values, base_all, "Gammas read (reference file)", figures.INK, dash="dot", markers=False, hover=hover)]
        drawn_reference = False
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None:
                continue
            drawn_reference = drawn_reference or p._is_base_config(result=result)
            trig = p._gamma_trigger_hist(result, bins=p._ea_bins, target_rate_hz=self.target_rate_hz, score_threshold=None)
            rate = float(p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz, score_threshold=None).get("trigger_rate_hz", 0.0))
            traces.append(figures.curve(x_values, trig, "Triggered: " + self._named(label, rate), p._get_config_plot_color(cfg), dash=self._dash(), markers=False, hover=hover))
        if not drawn_reference:
            traces.append(figures.curve(x_values, base_trig, "Triggered: reference chain", figures.AXIS, dash="dash", markers=False, hover=hover))
        layout = figures.layout(title, subtitle, hover="x unified", x=figures.axis("Energy (TeV)", log=True, limits=(emin_tev, emax_tev)),
                                y=figures.axis("Events per bin", log=True))
        return figures.figure(traces, layout)

    def effective_area(self, items: Sequence[Item], title: str, *, emin_tev, emax_tev, nbins, expected_slope, A_gen_m2, expected_N=None, **_ignored) -> Optional[figures.Figure]:
        """Trigger effective area of every chain against the energy: A_gen x triggered / thrown, the thrown showers spread as the power law
        of the simulation. The error bar is sqrt(triggered) / thrown x A_gen."""
        p = self.p
        x_values, _thrown, _base_all, base_trig = self._effective_area_state(emin_tev, emax_tev, nbins, expected_N, expected_slope, A_gen_m2)
        subtitle = "Trigger effective collection area  ·  " + p._format_counts_line()
        hover = "<b>%{y:.4g}</b> ± %{customdata[0]:.3g}"
        traces, drawn_reference = [], False
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None:
                continue
            drawn_reference = drawn_reference or p._is_base_config(result=result)
            thrown = p._effective_area_denominator_hist(result=result, use_base_thrown=True, use_theoretical_thrown=True)
            trig = p._gamma_trigger_hist(result, bins=p._ea_bins, target_rate_hz=self.target_rate_hz, score_threshold=None)
            rate = float(p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz, score_threshold=None).get("trigger_rate_hz", 0.0))
            aeff, sigma = p._aeff_from_hist(trig, thrown, A_gen_m2)
            aeff = np.where(aeff > 0, aeff, np.nan)                 # an empty bin has no place on a logarithmic axis
            traces.append(figures.curve(x_values, aeff, self._named(label, rate), p._get_config_plot_color(cfg), err=(sigma, sigma), dash=self._dash(),
                                        hover=hover, custom=np.column_stack([sigma]).tolist()))
        if not drawn_reference:
            thrown = p._effective_area_denominator_hist(result=p.base_config_result, use_base_thrown=True, use_theoretical_thrown=True)
            aeff, sigma = p._aeff_from_hist(base_trig, thrown, A_gen_m2)
            traces.insert(0, figures.curve(x_values, np.where(aeff > 0, aeff, np.nan), "Reference chain", figures.MUTED, err=(sigma, sigma), hover=hover,
                                           custom=np.column_stack([sigma]).tolist()))
        if not traces:
            return None
        layout = figures.layout(title, subtitle, hover="x unified", x=figures.axis("Energy (TeV)", log=True, limits=(emin_tev, emax_tev)),
                                y=figures.axis("Effective area (m²)" if A_gen_m2 != 1.0 else "Effective area (units of A_gen)", log=True))
        return figures.figure(traces, layout)

    # ------------------------------------------------------------------ the sample, one chain at a time
    def distribution(self, metric: str, x_range, bins: int, title: str, kind: str = "gamma") -> Optional[figures.Figure]:
        """Histogram of ``metric`` over all the ``kind`` events of the reference file (whatever the trigger does)."""
        p = self.p
        p._apply_fold_override()          # the whole sample: back to the default fold
        metric = p._normalize_metric_name(metric)
        try:
            values = p._collect_metric_values(p.base_config_result, metric, kind=kind)
        except KeyError:
            return None
        if values.size == 0:
            return None
        edges = p._make_log_bins(x_range[0], x_range[1], int(bins))
        counts = np.histogram(values, bins=edges)[0]
        bars = {"type": "bar", "x": figures.numbers(0.5 * (edges[:-1] + edges[1:])), "y": figures.numbers(counts), "width": figures.numbers(np.diff(edges)),
                "marker": {"color": figures.PALETTE[0], "line": {"color": figures.SURFACE, "width": 1}}, "hovertemplate": "<b>%{y}</b> events<extra></extra>"}
        layout = figures.layout(title, x=figures.axis(p._metric_xlabel(metric), log=True, limits=(max(x_range[0], 1e-3), x_range[1])), y=figures.axis("Number of events"),
                                bargap=0)
        return figures.figure([bars], layout, legend="none")

    def npe_vs_energy(self, energy_range, n_pe_range, title: str, e_bins: int = 60, npe_bins: int = 60) -> Optional[figures.Figure]:
        """Number of gammas of the reference file per cell of (energy, n_pe); the colour follows the logarithm of the count."""
        p = self.p
        p._apply_fold_override()
        e_edges = np.logspace(np.log10(max(energy_range[0], 1e-4)), np.log10(energy_range[1]), e_bins)
        npe_edges = np.logspace(np.log10(max(n_pe_range[0], 1e-3)), np.log10(n_pe_range[1]), npe_bins)
        try:
            counts = p._histogram2d_stream(p.base_config_result, "energy", "n_pe", kind="gamma", x_bins=e_edges, y_bins=npe_edges)
        except (KeyError, OSError, ValueError):
            return None
        if counts.size == 0 or float(np.nanmax(counts)) <= 0:
            return None
        cells = figures.heatmap(e_edges, npe_edges, counts, color_title="Number of events", log_color=True,
                                hover="E %{x:.3g} TeV<br>n_pe %{y:.3g}<br><b>%{customdata:.0f}</b> events<extra></extra>")
        layout = figures.layout(title, x=figures.axis("Energy (TeV)", log=True, limits=(float(e_edges[0]), float(e_edges[-1]))),
                                y=figures.axis("Number of Photoelectrons (n_pe)", log=True, limits=(float(npe_edges[0]), float(npe_edges[-1]))))
        return figures.figure([cells], layout, legend="none")

    def roc(self, items: Sequence[Item], title: str, max_points: int = 2_000) -> Optional[figures.Figure]:
        """Gamma efficiency against the NSB acceptance for every threshold of every chain (the area under a curve is its AUC)."""
        p = self.p
        traces = []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                continue
            gamma = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma")
            nsb = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb")
            if gamma.size == 0 or nsb.size == 0:
                continue
            fpr, tpr = _thin(*(np.asarray(a, dtype=np.float64) for a in roc_curve(gamma, nsb)), max_points)
            auc = p._config_roc_auc(result)
            traces.append(figures.curve(fpr, tpr, label + (f"; AUC {auc * 100.0:.1f} %" if np.isfinite(auc) else ""), p._get_config_plot_color(cfg), dash=self._dash(),
                                        markers=False, hover="NSB %{x:.4f}<br>gamma <b>%{y:.4f}</b>"))
        if not traces:
            return None
        traces.append(figures.curve([0.0, 1.0], [0.0, 1.0], "random", figures.MUTED, dash="dash", markers=False, width=1.0))
        traces[-1]["hoverinfo"] = "skip"
        layout = figures.layout(title, x=figures.axis("NSB acceptance (false positive rate)", limits=(0.0, 1.0)),
                                y=figures.axis("Gamma efficiency (true positive rate)", limits=(0.0, 1.02)))
        return figures.figure(traces, layout)

    def efficiency_vs_impact_distance(self, items: Sequence[Item], r_range, bins: int, title: str) -> Optional[figures.Figure]:
        """Gamma efficiency (triggered / gammas read) of every chain at the target rate, against the distance of the core to the telescope."""
        p = self.p
        edges = np.linspace(r_range[0], r_range[1], int(bins) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        traces = []
        for cfg, label, fold in items:
            p._apply_fold_override(fold)
            result = p.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                continue
            strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
            tau = strategy.get("score_threshold")
            if tau is None:
                continue
            try:
                r, score = p._gamma_impact_columns(result)
            except (KeyError, OSError, ValueError):
                continue
            if r.size == 0:
                continue
            trig = p._score_trigger_mask(score, float(tau), comparison=result.get("threshold_comparison", "gt"))
            inside = (r >= edges[0]) & (r <= edges[-1])
            eff, err = p._efficiency_from_counts(np.histogram(r[inside], bins=edges)[0], np.histogram(r[inside & trig], bins=edges)[0])
            traces.append(figures.curve(centers, eff, self._named(label, float(strategy.get("trigger_rate_hz", 0.0))), p._get_config_plot_color(cfg), err=(err[0], err[1]),
                                        dash=self._dash(), hover=_BINNED_HOVER, custom=np.column_stack([err[0], err[1]]).tolist()))
        if not traces:
            return None
        layout = figures.layout(title, self.p._format_counts_line(), hover="x unified", x=figures.axis("Impact distance (m)", limits=(float(edges[0]), float(edges[-1]))),
                                y=figures.axis("Trigger efficiency", limits=(0.0, 1.05)))
        return figures.figure(traces, layout)

    def score_quantizer(self, cfg, label: str) -> Optional[figures.Figure]:
        """The transfer function of the score quantizer of a chain: the code given to each 8-bit input, a dot at each edge."""
        edges = self.p._config_score_quantizer_edges(cfg)
        try:
            edges = [float(edge) for edge in (edges or [])]
        except (TypeError, ValueError):
            return None
        if not edges:
            return None
        color = self.p._get_config_plot_color(cfg)
        stairs = figures.curve([0.0] + edges + [255.0], [0] + list(range(1, len(edges) + 1)) + [len(edges)], "code", color, markers=False, step=True,
                               hover="input %{x:.0f}<br>code <b>%{y}</b>")
        dots = figures.curve(edges, list(range(1, len(edges) + 1)), "edge", color, lines=False, hover="edge %{x:g}<br>code <b>%{y}</b>")
        layout = figures.layout("Score quantizer transfer function", label, x=figures.axis("Input (8-bit score)", limits=(0.0, 255.0)),
                                y=figures.axis("Output (quantized code)", limits=(-0.5, len(edges) + 0.5)))
        return figures.figure([stairs, dots], layout, legend="none")

    def score_distribution(self, cfg, label: str, bins: int = 200) -> Optional[figures.Figure]:
        """Histograms of the score of a chain before its threshold, for the gammas and for the NSB, and the threshold at the target rate."""
        p = self.p
        result = p.get_results(cfg)
        if result is None or not result.get("has_pre_threshold_score", False):
            return None
        gamma = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="gamma", drop_gated_out=True)
        nsb = p._collect_metric_values(result, PRE_THRESHOLD_SCORE_DATASET, kind="nsb", drop_gated_out=True)
        if gamma.size == 0 and nsb.size == 0:
            return None
        every = np.concatenate([a for a in (gamma, nsb) if a.size > 0])
        low, high = float(np.min(every)), float(np.max(every))
        if np.isclose(low, high):
            high = low + 1.0
        edges = np.linspace(low, high, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        traces = []
        for name, scores, color in (("Gamma", gamma, figures.PALETTE[5]), ("NSB", nsb, figures.PALETTE[7])):
            if scores.size:
                counts = np.histogram(scores, bins=edges)[0].astype(np.float64)
                trace = figures.curve(centers, np.where(counts > 0, counts, np.nan), name, color, markers=False, hover="score %{x:.4g}<br><b>%{y:.0f}</b> events")
                trace["line"]["shape"] = "hvh"
                trace["connectgaps"] = False
                traces.append(trace)
        strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
        tau, rate = strategy.get("score_threshold"), float(strategy.get("trigger_rate_hz", float("nan")))
        shapes = []
        if tau is not None and np.isfinite(tau):
            shapes.append(figures.line_x(float(tau), color=figures.INK))
            traces.append(figures.legend_key(f"threshold {float(tau):.6g}", color=figures.INK, dash="dash"))
        auc = p._config_roc_auc(result)
        subtitle = f"{label}; {p._rate_suffix(rate)}" + (f"; AUC {auc * 100.0:.1f} %" if np.isfinite(auc) else "")
        layout = figures.layout("Pre-threshold score distribution", subtitle, x=figures.axis("Pre-threshold score"), y=figures.axis("Events per bin", log=True), shapes=shapes)
        return figures.figure(traces, layout)

    def efficiency_map(self, cfg, label: str, energy_range, r_range, e_bins: int = 25, r_bins: int = 20) -> Optional[figures.Figure]:
        """Gamma efficiency of a chain at the target rate per cell of (energy, impact distance)."""
        p = self.p
        result = p.get_results(cfg)
        if result is None or not result.get("has_pre_threshold_score", False):
            return None
        strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
        tau = strategy.get("score_threshold")
        if tau is None:
            return None
        try:
            r, score, energy = p._gamma_impact_columns(result, with_energy=True)
        except (KeyError, OSError, ValueError):
            return None
        if r.size == 0:
            return None
        trig = p._score_trigger_mask(score, float(tau), comparison=result.get("threshold_comparison", "gt"))
        e_edges = np.logspace(np.log10(max(energy_range[0], 1e-4)), np.log10(energy_range[1]), e_bins + 1)
        r_edges = np.linspace(r_range[0], r_range[1], r_bins + 1)
        every = np.histogram2d(energy, r, bins=[e_edges, r_edges])[0]
        fired = np.histogram2d(energy[trig], r[trig], bins=[e_edges, r_edges])[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            eff = np.where(every > 0, fired / every, np.nan)
        if not np.isfinite(eff).any():
            return None
        cells = figures.heatmap(e_edges, r_edges, eff, color_title="Trigger efficiency", zmin=0.0, zmax=1.0,
                                hover="E %{x:.3g} TeV<br>r %{y:.0f} m<br><b>%{z:.3f}</b><extra></extra>")
        layout = figures.layout("Trigger efficiency map (energy × impact distance)", f"{label}; {p._rate_suffix(strategy.get('trigger_rate_hz', 0.0))}",
                                x=figures.axis("Energy (TeV)", log=True, limits=(float(e_edges[0]), float(e_edges[-1]))),
                                y=figures.axis("Impact distance (m)", limits=(float(r_edges[0]), float(r_edges[-1]))))
        return figures.figure([cells], layout, legend="none")

    # ------------------------------------------------------------------ gammas, protons, muons side by side
    PARTICLES = ("gamma", "proton", "muon")
    PARTICLE_DASH = {"gamma": "solid", "proton": "dash", "muon": "dot"}
    METRIC_LABEL = {"energy": ("Energy (TeV)", "energy"), "n_pe": ("n_pe (photo-electrons)", "n_pe")}
    MIN_EVENTS_PER_BIN = 20           # a bin with fewer events than that is noise, not an efficiency

    def _scored(self, item: Item):
        """The result of a chain under its fold, or None when it stored no score."""
        self.p._apply_fold_override(item[2])
        result = self.p.get_results(item[0])
        return None if result is None or not result.get("has_pre_threshold_score", False) else result

    def _paneled(self, title: str, subtitle: str, particles: Sequence[str], x_axes, y_axes, traces, shapes) -> figures.Figure:
        cells = figures.panels(len(particles))
        layout = figures.panel_layout(figures.layout(title, subtitle, height=470, shapes=shapes, title_gap=40), cells, x_axes, y_axes, particles)
        return figures.figure(traces, layout, legend="below")

    def particle_efficiency_vs_rate(self, items: Sequence[Item], title: str) -> Optional[figures.Figure]:
        """Triggered / simulated showers against the NSB rate, one panel per particle, each with its own scale (the muons trigger thirty times
        more often than the gammas). A dot marks the target rate."""
        p = self.p
        cells = dict(zip(self.PARTICLES, figures.panels(len(self.PARTICLES))))
        traces, shapes, seen = [], [], []
        for item in items:
            result = self._scored(item)
            if result is None:
                continue
            cfg, label, _fold = item
            thresholds, rates = p._get_result_trigger_rate_curve(result)
            keep = (rates >= 1e3) & (rates <= 2e6)        # below ~1 kHz the NSB sample holds a handful of triggers: flat noise
            color = p._get_config_plot_color(cfg)
            tau = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz).get("score_threshold") if self.target_rate_hz is not None else None
            finite = np.isfinite(thresholds) & (np.abs(thresholds) < np.finfo(np.float32).max)      # a +inf score gives a +inf threshold, which np.interp turns into NaN
            for particle in self.PARTICLES:
                eff = p._particle_efficiency_at(result, particle, thresholds)
                if eff is None:
                    continue
                axes = cells[particle][:2]
                x_thin, y_thin = _thin(rates[keep][::-1], eff[keep][::-1], 1_500)
                traces.append(figures.curve(x_thin, y_thin, label, color, markers=False, group=label, in_legend=label not in seen, axes=axes,
                                            hover="%{x:.4s}Hz<br><b>%{y:.3%}</b>"))
                seen.append(label)
                if tau is not None and np.isfinite(tau) and finite.any():
                    dot = figures.curve([float(np.interp(tau, thresholds[finite], rates[finite]))], [p._particle_efficiency_at(result, particle, np.array([tau]))[0]],
                                        label, color, lines=False, group=label, in_legend=False, axes=axes, hover="%{x:.4s}Hz<br><b>%{y:.3%}</b>")
                    dot["marker"].update(size=9, line={"color": figures.SURFACE, "width": 1.5})
                    traces.append(dot)
        if not traces:
            return None
        drawn = [particle for particle in self.PARTICLES if any(trace["xaxis"] == cells[particle][0] for trace in traces)]
        if self.target_rate_hz is not None:
            shapes = [figures.line_x(float(self.target_rate_hz), axes=cells[particle][:2]) for particle in drawn]
        x_axes = [figures.axis("NSB trigger rate", log=True, rate=True, limits=(1e3, 2e6)) for _ in self.PARTICLES]
        y_axes = [dict(figures.axis("Triggered / simulated showers" if index == 0 else "", percent=True), rangemode="tozero") for index in range(len(self.PARTICLES))]
        subtitle = "dots and dashed line: the target rate" if self.target_rate_hz is not None else ""
        return self._paneled(title, subtitle, self.PARTICLES, x_axes, y_axes, traces, shapes)

    def particle_efficiency_vs_metric(self, items: Sequence[Item], title: str, metric: str, x_range, n_bins: int = 30) -> Optional[figures.Figure]:
        """Triggered / events read at the target rate against the energy or n_pe, one panel per particle."""
        p = self.p
        x_label, _name = self.METRIC_LABEL[metric]
        cells = dict(zip(self.PARTICLES, figures.panels(len(self.PARTICLES))))
        traces, seen, limits = [], [], {}
        for particle in self.PARTICLES:
            for item in items:
                result = self._scored(item)
                if result is None:
                    continue
                stats = p._particle_energy_stats(result, particle, self.target_rate_hz, n_bins=n_bins, metric=metric, x_range=x_range)
                if stats is None:
                    continue
                ok = stats["all_h"] >= self.MIN_EVENTS_PER_BIN
                label = item[1]
                traces.append(figures.curve(stats["bin_centers"][ok], stats["efficiency"][ok], label, p._get_config_plot_color(item[0]),
                                            err=(stats["err_low"][ok], stats["err_high"][ok]), group=label, in_legend=label not in seen, axes=cells[particle][:2],
                                            hover=_BINNED_HOVER, custom=np.column_stack([stats["err_low"][ok], stats["err_high"][ok]]).tolist()))
                seen.append(label)
                limits[particle] = (float(stats["binning"][0]), float(stats["binning"][-1]))
        if not traces:
            return None
        x_axes = [figures.axis(x_label, log=True, limits=limits.get(particle)) for particle in self.PARTICLES]
        y_axes = [figures.axis("Triggered / events in the files" if index == 0 else "", limits=(0.0, 1.05)) for index in range(len(self.PARTICLES))]
        return self._paneled(title, self._at_target(), self.PARTICLES, x_axes, y_axes, traces, [])

    def _at_target(self) -> str:
        return f"at {float(self.target_rate_hz) / 1e3:g} kHz of NSB" if self.target_rate_hz is not None else ""

    def particle_ratio_vs_metric(self, items: Sequence[Item], title: str, metric: str, x_range) -> Optional[figures.Figure]:
        """Efficiency of every chain over the reference chain's at the target rate, against the energy or n_pe, one panel per particle."""
        p = self.p
        x_label, _name = self.METRIC_LABEL[metric]
        base = p._base_plot_item(items)
        others = [item for item in items if item is not base]
        if base is None or not others:
            return None
        cells = dict(zip(self.PARTICLES, figures.panels(len(self.PARTICLES))))
        traces, shapes, seen, limits = [], [], [], {}
        for particle in self.PARTICLES:
            base_result = self._scored(base)
            base_stats = None if base_result is None else p._particle_energy_stats(base_result, particle, self.target_rate_hz, metric=metric, x_range=x_range)
            if base_stats is None:
                continue
            shapes.append(figures.line_y(1.0, axes=cells[particle][:2]))
            limits[particle] = (float(base_stats["binning"][0]), float(base_stats["binning"][-1]))
            for item in others:
                result = self._scored(item)
                if result is None:
                    continue
                stats = p._particle_energy_stats(result, particle, self.target_rate_hz, metric=metric, x_range=x_range)
                if stats is None:
                    continue
                ratio = compute_ratio_with_errors(base_stats, stats)
                ok = (base_stats["all_h"] >= self.MIN_EVENTS_PER_BIN) & np.isfinite(ratio["efficiency"])
                label = item[1]
                traces.append(figures.curve(ratio["bin_centers"][ok], ratio["efficiency"][ok], label, p._get_config_plot_color(item[0]),
                                            err=(ratio["err_low"][ok], ratio["err_high"][ok]), group=label, in_legend=label not in seen, axes=cells[particle][:2],
                                            hover=_BINNED_HOVER, custom=np.column_stack([ratio["err_low"][ok], ratio["err_high"][ok]]).tolist()))
                seen.append(label)
        if not traces:
            return None
        x_axes = [figures.axis(x_label, log=True, limits=limits.get(particle)) for particle in self.PARTICLES]
        y_axes = [figures.axis(f"Efficiency / efficiency of {base[1]}" if index == 0 else "") for index in range(len(self.PARTICLES))]
        subtitle = "  ·  ".join(part for part in (f"Reference (dashed line at 1): {base[1]}", self._at_target()) if part)
        return self._paneled(title, subtitle, self.PARTICLES, x_axes, y_axes, traces, shapes)

    def particle_ratio_vs_rate(self, items: Sequence[Item], title: str) -> Optional[figures.Figure]:
        """Efficiency of every chain over the reference chain's AT THE SAME NSB rate, against that rate: the colour is the chain, the line
        style the particle."""
        p = self.p
        base = p._base_plot_item(items)
        others = [item for item in items if item is not base]
        if base is None or not others:
            return None
        grid = np.geomspace(1e3, 2e6, 80)

        def on_grid(item, particle):
            result = self._scored(item)
            if result is None:
                return None
            thresholds, rates = p._get_result_trigger_rate_curve(result)
            eff = p._particle_efficiency_at(result, particle, thresholds)
            if eff is None:
                return None
            order = np.argsort(rates, kind="stable")
            return np.interp(grid, rates[order], eff[order])

        traces, seen, particles = [], [], []
        for item in others:
            color = p._get_config_plot_color(item[0])
            for particle in self.PARTICLES:
                base_eff, eff = on_grid(base, particle), on_grid(item, particle)
                if base_eff is None or eff is None:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(base_eff > 0, eff / base_eff, np.nan)
                traces.append(figures.curve(grid, ratio, item[1], color, dash=self.PARTICLE_DASH[particle], markers=False, group=item[1], in_legend=item[1] not in seen,
                                            hover=f"{particle} %{{x:.4s}}Hz<br><b>%{{y:.3f}}</b>"))
                seen.append(item[1])
                if particle not in particles:
                    particles.append(particle)
        if not traces:
            return None
        traces.extend(figures.legend_key(particle, dash=self.PARTICLE_DASH[particle]) for particle in particles)
        shapes = [figures.line_y(1.0)] + ([figures.line_x(float(self.target_rate_hz), dash="dashdot")] if self.target_rate_hz is not None else [])
        layout = figures.layout(title, f"Reference: {base[1]}", x=figures.axis("NSB trigger rate", log=True, rate=True, limits=(1e3, 2e6)),
                                y=figures.axis(f"Efficiency / efficiency of {base[1]}"), shapes=shapes)
        return figures.figure(traces, layout)

    # ------------------------------------------------------------------ cross-validation
    def cross_validation(self, row, n_sigma: float, title: str) -> Optional[figures.Figure]:
        """One run under every fold: its AUC (the gamma efficiency for a file without scores) and its NSB rate at a frozen threshold, with
        their errors. Dashed line: fold 0. Grey band: fold 0 +- ``n_sigma`` times the errors of fold 0 and of the fold added in quadrature."""
        label, folds = row
        names = [fold["fold"] for fold in folds]
        has_auc = bool(np.isfinite([fold.get("auc", np.nan) for fold in folds]).any())
        first = ("auc", "auc_err", "AUC (gamma vs NSB)", "Separation power (AUC), threshold-free") if has_auc else \
            ("eff", "eff_err", "Gamma efficiency", "Gamma efficiency (no per-event score stored)")
        cells = figures.panels(2, gap=0.09)
        traces, shapes, y_axes = [], [], []
        color = figures.PALETTE[0]
        for (x_name, y_name, _domain), (key, err, y_label, _sub) in zip(cells, (first, ("rate_hz", "rate_err", "NSB rate (Hz)", "NSB rate (frozen threshold)"))):
            reference = folds[0]
            values, errors = [fold[key] for fold in folds], [fold[err] for fold in folds]
            combined = [float(np.hypot(reference[err], fold[err])) for fold in folds]
            for sign, fill in ((-1.0, None), (1.0, "tonexty")):
                band = {"type": "scatter", "mode": "lines", "x": names, "y": figures.numbers([reference[key] + sign * n_sigma * c for c in combined]),
                        "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False, "xaxis": x_name, "yaxis": y_name}
                if fill:
                    band.update(fill=fill, fillcolor="rgba(95,95,95,0.10)")
                traces.append(band)
            traces.append({"type": "scatter", "mode": "lines+markers", "x": names, "y": figures.numbers(values), "name": label, "showlegend": False,
                           "line": {"color": color, "width": 2}, "marker": {"color": color, "size": 6}, "xaxis": x_name, "yaxis": y_name,
                           "error_y": {"type": "data", "array": figures.numbers(errors), "color": color, "thickness": 1.1, "width": 3},
                           "customdata": figures.numbers(errors), "hovertemplate": "%{x}<br><b>%{y:.6g}</b> ± %{customdata:.3g}<extra></extra>"})
            shapes.append(figures.line_y(float(reference[key]), axes=(x_name, y_name)))
            y_axes.append(figures.axis(y_label))
        subtitle = f"{label}  ·  dashed: fold 0  ·  band: ±{n_sigma:g}σ (fold 0 ⊕ fold)"
        layout = figures.panel_layout(figures.layout(title, subtitle, height=520, shapes=shapes, title_gap=40), cells,
                                      [figures.axis("", categories=names) for _ in cells], y_axes, [first[3], "NSB rate (frozen threshold)"])
        return figures.figure(traces, layout, legend="none")

    def cross_validation_all(self, rows, n_sigma: float, title: str) -> Optional[figures.Figure]:
        """Every run on one pair of panels: the deviation of each fold from the run's own fold 0, divided by the combined error of the two.
        Every run then lives on the same axis and one band of +-``n_sigma`` serves all of them. The runs are shifted a little along the
        fold axis so that their points do not hide each other."""
        names: List[str] = []
        for _label, folds in rows:
            for fold in folds:
                if fold["fold"] not in names:
                    names.append(fold["fold"])
        cells = figures.panels(2, gap=0.09)
        traces, shapes, x_axes, y_axes = [], [], [], []
        for (x_name, y_name, _domain), (key, err, y_label) in zip(cells, (("auc", "auc_err", "(AUC − AUC fold 0) / σ"), ("rate_hz", "rate_err", "(rate − rate fold 0) / σ"))):
            shapes.extend([figures.band_y(-n_sigma, n_sigma, axes=(x_name, y_name)), figures.line_y(0.0, axes=(x_name, y_name))])
            for index, (label, folds) in enumerate(rows):
                k, e = key, err
                if key == "auc" and not np.isfinite([fold.get("auc", np.nan) for fold in folds]).any():
                    k, e = "eff", "eff_err"          # a file stored without per-event scores
                reference = folds[0]
                x = [names.index(fold["fold"]) + (index - (len(rows) - 1) / 2) * 0.1 for fold in folds]
                z = [(fold[k] - reference[k]) / max(float(np.hypot(reference[e], fold[e])), 1e-12) if fold is not reference else 0.0 for fold in folds]
                trace = figures.curve(x, z, label, self.p._color_for_palette_index(index), width=1.2, group=label, in_legend=x_name == "x", axes=(x_name, y_name),
                                      hover="%{customdata[0]}<br><b>%{y:.2f}</b> σ", custom=[[fold["fold"]] for fold in folds])
                traces.append(trace)
            ticks = dict(figures.axis(""), tickmode="array", tickvals=list(range(len(names))), ticktext=names, tickangle=-35, range=[-0.6, len(names) - 0.4])
            x_axes.append(ticks)
            y_axes.append(figures.axis(y_label))
        layout = figures.panel_layout(figures.layout(title, f"grey band: ±{n_sigma:g}σ", height=540, shapes=shapes, title_gap=40), cells,
                                      x_axes, y_axes, ["Separation power (AUC)", "NSB rate (frozen threshold)"])
        return figures.figure(traces, layout, legend="below")

    # ------------------------------------------------------------------ gate
    def gate_share(self, items: Sequence[Item], gate_configs, x_range, nbins: int, min_triggered: int, notes: List[str], metric: str, title: str) -> Optional[figures.Figure]:
        """Share of the gammas each chain triggers that also pass a gate (a stats file whose score is a per-event pass or fail), against
        ``metric`` (top), and its difference with the reference chain (bottom). Colour: the chain; line style: the gate. A bin with fewer
        than ``min_triggered`` triggered gammas is not drawn. What cannot be drawn is described in ``notes``."""
        p = self.p
        bins = p._make_log_bins(x_range[0], x_range[1], nbins)
        centers = np.sqrt(bins[:-1] * bins[1:])
        dashes = ["solid", "dash", "dot", "dashdot"]
        base_cfg = p.base_reference_config
        base_cache: Dict[Any, Any] = {}

        def share_of(cfg, gate_result, gate_tau):
            result = p.get_results(cfg)
            if result is None or not result.get("has_pre_threshold_score", False):
                return None
            strategy = p._resolve_trigger_strategy(result, target_rate_hz=self.target_rate_hz)
            tau = strategy.get("score_threshold")
            if tau is None:
                return None
            trig_h, both_h = p._gate_share_counts(result, gate_result, tau, gate_tau, bins, metric=metric)
            eff, err = p._efficiency_from_counts(trig_h, both_h)
            low = trig_h < int(min_triggered)
            eff[low] = np.nan
            err[:, low] = np.nan
            return eff, err, strategy

        curves, reported = [], set()
        for index, (gate_cfg, gate_label) in enumerate(gate_configs):
            gate_result = p.get_results(gate_cfg)
            if gate_result is None:
                notes.append(f"Gate share: {gate_label}: configuration not found in stat folder")
                continue
            if not gate_result.get("has_pre_threshold_score", False):
                notes.append(f"Gate share: {gate_label}: no '{PRE_THRESHOLD_SCORE_DATASET}' dataset")
                continue
            gate_tau = p._resolve_trigger_strategy(gate_result).get("score_threshold")
            if gate_tau is None:
                notes.append(f"Gate share: {gate_label}: no threshold stored in the file")
                continue
            for cfg, label, fold in items:
                p._apply_fold_override(fold)
                try:
                    out = share_of(cfg, gate_result, gate_tau)
                    key = (index, p._fold_filter)
                    if key not in base_cache:
                        base_cache[key] = share_of(base_cfg, gate_result, gate_tau)
                except (KeyError, ValueError) as error:
                    reason = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
                    if (index, reason) not in reported:
                        reported.add((index, reason))
                        notes.append(f"Gate share: {gate_label}: {label}: {reason}")
                    continue
                if out is None:
                    continue
                eff, err, strategy = out
                base = base_cache.get((index, p._fold_filter))
                curves.append({"eff": eff, "err": err, "dash": dashes[index % len(dashes)], "color": p._get_config_plot_color(cfg), "gate": gate_label,
                               "label": self._named(label, float(strategy.get("trigger_rate_hz", 0.0))), "delta": None if base is None or cfg == base_cfg else eff - base[0]})
        if not curves:
            return None
        gates = list(dict.fromkeys(curve["gate"] for curve in curves))
        traces = []
        for curve in curves:
            name = curve["label"] if len(gates) == 1 else f"{curve['label']} — {curve['gate']}"       # several gates: the line style tells them apart
            traces.append(figures.curve(centers, 100 * curve["eff"], name, curve["color"], err=(100 * curve["err"][0], 100 * curve["err"][1]), dash=curve["dash"], group=name,
                                        hover="<b>%{y:.1f} %</b>"))
            if curve["delta"] is not None:
                traces.append(figures.curve(centers, 100 * curve["delta"], name, curve["color"], dash=curve["dash"], group=name, in_legend=False, axes=("x", "y2"),
                                            hover="<b>%{y:+.1f}</b> points"))
        x_label = p._metric_xlabel(metric)
        layout = figures.layout(title, f"gate: {gates[0]}" if len(gates) == 1 else "", height=680, hover="x unified", shapes=[figures.line_y(0.0, axes=("x", "y2"))],
                                x=dict(figures.axis(x_label, log=True, limits=(x_range[0], x_range[1])), anchor="y2"),
                                y=dict(figures.axis("Triggered gammas passing the gate (%)", limits=(0.0, 100.0)), domain=[0.36, 1.0]),
                                yaxis2=dict(figures.axis("Share − reference share (points)"), domain=[0.0, 0.28], anchor="x"))
        return figures.figure(traces, layout, legend="below")

    COMBINED = {"absolute": absolute, "ratio": ratio, "trigger_rate_vs_threshold": trigger_rate_vs_threshold,
                "trigger_rate_vs_threshold_normalized": trigger_rate_vs_threshold_normalized, "efficiency_vs_trigger_rate": efficiency_vs_trigger_rate,
                "effective_area_counts": effective_area_counts, "effective_area": effective_area}

    def combined(self, plot_type: str, items: Sequence[Item], title: str, **options) -> Optional[figures.Figure]:
        """The figure ``plot_type`` of the chains ``items``, or None when they cannot be compared or have nothing to draw."""
        if not self._comparable(items):
            return None
        return self.COMBINED[plot_type](self, items, title, **options)


def generate_report(
    plotter,
    configs: List[Any],
    output_dir: str = "stat_report",
    title: str = "StatPlotter Report",
    target_rate_hz: Optional[float] = None,
    include_base_config: bool = False,
    legend_overrides: Optional[List[Optional[str]]] = None,
    generate_pdf: bool = True,
    pdf_name: str = "report.pdf",
    html_name: str = "report.html",
    save_svg: bool = True,
    individual_rate_scan_max_points: int = 6_000,
    effective_area_emin_tev: float = EA_DEFAULT_EMIN_TEV,
    effective_area_emax_tev: float = EA_DEFAULT_EMAX_TEV,
    effective_area_expected_N: Optional[float] = None,
    effective_area_expected_slope: float = EA_DEFAULT_SLOPE,
    effective_area_a_gen_m2: float = EA_DEFAULT_A_GEN_M2,
    effective_area_nbins: int = 50,
    n_pe_x_range: Tuple[float, float] = (20, 350),
    n_pe_absolute_y_range: Tuple[float, float] = (0.0, 1.05),
    n_pe_ratio_y_range: Tuple[float, float] = (0.6, 2.05),
    n_pe_ratio_x_view: Optional[Tuple[float, float]] = (20, 150),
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
    fpga_output_rate_hz: Optional[float] = None,
) -> str:
    """Write the report that compares ``configs`` under ``output_dir`` and return the path of ``report.html`` (``StatPlotter.generateReport`` runs this).

    Written: ``report.html`` (one file, plotly.js included), ``figures/<name>.html`` (each figure alone, they share ``figures/plotly.min.js``),
    ``figures/<name>.svg`` (``save_svg``) and ``report.pdf`` (``generate_pdf``). The SVG and the PDF are drawn by a headless Chromium: without one
    on the machine a line says so and the HTML report is written all the same.

    ``configs``: the chains, each a config (a list of ``(stage, parameters)``) or ``(config, fold)`` to read it under another fold of its file.
    A config that names no file is listed under "Skipped items". ``legend_overrides``: one label per config (``None`` keeps the automatic one).
    ``include_base_config``: add the reference chain of the plotter when it is not in ``configs``.

    ``target_rate_hz``: the NSB rate every chain is moved to before it is compared (its threshold is read from its own NSB scores); ``None``
    reads each chain at the threshold it was described with.

    ``common_folds_only``: drop every fold that is missing from one file or ran a different sample there (``StatPlotter.check_common_folds``);
    what was dropped is printed and listed under "Skipped items". With several folds left (an NSB condition per fold), every figure that
    compares chains is made once per fold, then once with all of them, the colour of a chain lighter or darker with the fold.

    ``n_pe_x_range``, ``n_pe_bins``, ``energy_x_range``, ``energy_bins``: the logarithmic bins of the efficiency figures; ``*_y_range``: their
    vertical axes. ``n_pe_ratio_x_view``: the part of the n_pe axis "Efficiency Ratio vs Npe" shows at first (default 20 to 150: above it every
    ratio is 1); its bins are still those of ``n_pe_x_range``, ``None`` shows the whole range. ``impact_distance_range``: default 0 to the 99th
    percentile of the gammas.

    ``effective_area_*``: the effective area is ``A_gen x triggered / thrown`` per energy bin, the thrown showers spread as ``E^-slope`` over
    ``[emin, emax]``, which must be the generation range, slope and area of the simulation. The number thrown is read from the file;
    ``effective_area_expected_N`` replaces it. A file that does not give it, with no ``effective_area_expected_N``, gets no effective area.

    ``cross_validation``: one figure per chain whose file holds folds (its AUC and its NSB rate under every fold, ``cross_validation_n_sigma``
    the half-width of the band), and one with every chain in sigma. ``cross_validation_condition``: only the folds of that condition.

    ``gate_configs``: optional list of ``(config, label)``. Each config is a stats file whose score is a per-event pass or fail (valid Hillas
    parameters, ...), holding the same events in the same order as the chains. Two figures then show the share of the triggered gammas that
    also pass each gate, against n_pe and against the energy (``gate_min_triggered``: a bin with fewer triggered gammas is not drawn).

    The chains given as ``Chain(..., fpga=FpgaTiming(...))`` (:mod:`triggerkit.Statistics.chains`) get one more section when ``fpga_output_rate_hz`` is
    given (the trigger rate the output can send): a hypothetical case without pre-trigger, each chain fed with pure NSB at the rate its implementation
    can take, ``min(f_max, 1 / window)``, and its threshold lowered until its output is ``fpga_output_rate_hz``.

    ``individual_rate_scan_max_points``: the points kept of the rate-against-threshold scan of one chain (both ends of the curve are always kept).
    """
    p = plotter
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    try:
        # An entry is a config (a LIST of (stage, params)) or ``(config, fold)``: the same chain under another fold of its file.
        # An entry can also be a Chain (config, fold, label, FPGA timing). Its label fills legend_overrides.
        chains = list(configs)
        if any(isinstance(c, Chain) for c in chains):
            if legend_overrides is not None:
                raise ValueError("give the labels either in the Chain entries or in legend_overrides, not both")
            legend_overrides = [c.label if isinstance(c, Chain) else None for c in chains]
        timings: List[Optional[FpgaTiming]] = [c.fpga if isinstance(c, Chain) else None for c in chains]
        configs = [(c.config, c.fold) if isinstance(c, Chain) else (c, _FOLD_UNSET) if isinstance(c, list) else tuple(c) for c in chains]
        legend_overrides = list(legend_overrides) if legend_overrides is not None else None
        if include_base_config and not any(cfg == p.base_reference_config for cfg, _fold in configs):
            configs = [(p.base_reference_config, _FOLD_UNSET)] + configs
            timings = [None] + timings
            if legend_overrides is not None:
                legend_overrides = [None] + legend_overrides
        if not configs:
            raise ValueError("generateReport requires at least one configuration.")
        if legend_overrides is not None and len(legend_overrides) != len(configs):
            p._warn_once("legend-overrides-length", f"legend_overrides has {len(legend_overrides)} entries but {len(configs)} configs were provided; "
                                                    "extra/missing entries fall back to auto labels.")

        run = _Report(p, target_rate_hz)
        skipped = run.skipped
        descriptions: List[Tuple[ConfigType, str, str, str, Any]] = []        # (config, label, slug, short name, fold)
        timed: List[Tuple[Item, FpgaTiming]] = []                               # the chains with an FPGA timing
        for index, (cfg, fold) in enumerate(configs):
            label = p._report_config_label(cfg, index=index)
            short_name = p._report_config_short_name(cfg, index=index)
            if legend_overrides is not None and index < len(legend_overrides) and legend_overrides[index]:
                short_name = str(legend_overrides[index])
            if p.get_results(cfg) is None:
                skipped.append(f"{label}: configuration not found in stat folder")
                continue
            descriptions.append((cfg, label, p._report_config_slug(cfg, index), short_name, fold))
            if timings[index] is not None:
                timed.append(((cfg, short_name, fold), timings[index]))

        # Keep only the folds every chain can be compared on (present in each file, same events).
        if common_folds_only and descriptions:
            dropped, messages = p.check_common_folds([(cfg, fold) for cfg, _l, _s, _n, fold in descriptions])
            for message in messages:
                print(f"[generateReport] {message}")
                skipped.append(message)
            if dropped:
                descriptions = [d for d in descriptions if (p._default_fold if d[4] is _FOLD_UNSET else d[4]) not in dropped]
                timed = [t for t in timed if (p._default_fold if t[0][2] is _FOLD_UNSET else t[0][2]) not in dropped]
                if not descriptions:
                    raise ValueError("No fold is common to every configuration: " + "; ".join(messages))
        if not descriptions:
            raise ValueError("None of the requested configurations were found in the stat folder.")

        page = HtmlReport(title)
        run.page = page
        page.facts.append(("Stat folder", str(p.stat_folder)))
        page.facts.append(("Reference chain", str(p.base_reference_config)))
        if target_rate_hz is not None:
            page.facts.append(("Target NSB rate", f"{float(target_rate_hz) / 1e3:g} kHz"))
        for cfg, _label, slug, short_name, fold in descriptions:
            file_name = os.path.basename(str((p.get_results(cfg) or {}).get("_filename") or slug))
            origin = f"file {file_name}" + (f", fold {fold}" if fold not in (_FOLD_UNSET, None) else "")
            page.chains.append((short_name, origin, list(p._report_chain_lines(cfg))))

        items: List[Item] = [(cfg, short_name, fold) for cfg, _label, _slug, short_name, fold in descriptions]
        # More than one fold (an NSB condition per fold): every combined figure is made once per condition, then once with all of them, the
        # colour of a chain lighter or darker with the condition.
        fold_order: List[Any] = []
        for _cfg, _label, fold in items:
            if fold not in fold_order:
                fold_order.append(fold)

        def add(group: str, section_title: str, name: str, fig: Optional[figures.Figure]) -> bool:
            if fig is None:
                return False
            page.add_figure(group, section_title, name, fig)
            return True

        def add_combined(group: str, section_title: str, name: str, plot_type: str, **options) -> None:
            if len(fold_order) <= 1:
                if not add(group, section_title, name, run.combined(plot_type, items, section_title, **options)):
                    skipped.append(f"{section_title}: not drawn (configs failed the sanity check or had no data)")
                return
            for fold in fold_order:
                condition = "default" if fold is _FOLD_UNSET else str(fold)
                panel_title = f"{section_title} — {condition}"
                panel_items = [item for item in items if item[2] == fold or (item[2] is _FOLD_UNSET and fold is _FOLD_UNSET)]
                if not add(group, panel_title, f"{name}__{condition}", run.combined(plot_type, panel_items, panel_title, **options)):
                    skipped.append(f"{panel_title}: not drawn (configs failed the sanity check or had no data)")
            overlay_title = f"{section_title} — all conditions overlaid"
            p._shade_by_fold_active = True
            try:
                add(group, overlay_title, f"{name}__overlay", run.combined(plot_type, items, overlay_title, **options))
            finally:
                p._shade_by_fold_active = False

        add_combined(GROUP_RATES, "NSB Trigger Rate vs Threshold", "nsb_trigger_rate_vs_threshold_all", "trigger_rate_vs_threshold")
        add_combined(GROUP_RATES, "NSB Trigger Rate vs Threshold (Normalized)", "nsb_trigger_rate_vs_threshold_normalized", "trigger_rate_vs_threshold_normalized")
        add_combined(GROUP_GAMMA, "Gamma Efficiency vs NSB Trigger Rate", "gamma_efficiency_vs_rate_all", "efficiency_vs_trigger_rate")

        area_options: Dict[str, Any] = {"emin_tev": effective_area_emin_tev, "emax_tev": effective_area_emax_tev, "expected_slope": effective_area_expected_slope,
                                        "nbins": effective_area_nbins}
        if effective_area_expected_N is not None:
            area_options["expected_N"] = effective_area_expected_N
        if effective_area_expected_N is None and p._gamma_simulated_total(p.base_config_result) is None:
            skipped.append("Effective Area: not drawn (the stats file does not say how many gamma showers were simulated: give effective_area_expected_N)")
        else:
            add_combined(GROUP_GAMMA, "Effective Area Counts", "effective_area_counts", "effective_area_counts", **area_options)
            add_combined(GROUP_GAMMA, "Effective Area", "effective_area", "effective_area", A_gen_m2=effective_area_a_gen_m2, **area_options)

        add_combined(GROUP_GAMMA, "Absolute Efficiency vs Npe", "absolute_efficiency_npe", "absolute", metrics="n_pe", x_range=n_pe_x_range,
                     y_range=n_pe_absolute_y_range, bins=n_pe_bins)
        add_combined(GROUP_GAMMA, "Efficiency Ratio vs Npe", "ratio_efficiency_npe", "ratio", metrics="n_pe", x_range=n_pe_x_range, y_range=n_pe_ratio_y_range,
                     bins=n_pe_bins, view_x_range=n_pe_ratio_x_view)      # the bins are those of the absolute figure; only the part shown changes
        if timed and fpga_output_rate_hz is None:
            skipped.append("Efficiency under the FPGA limits: not drawn (give fpga_output_rate_hz, the trigger rate the output can send)")
        elif timed:        # the chains given with an FPGA timing (Chain(..., fpga=FpgaTiming(...))): fed at their f_max, threshold lowered to the output rate
            section = "Absolute Efficiency vs Npe under the FPGA Limits"
            fig, rows = run.at_fpga_rate(timed, "Efficiency vs Npe, each chain fed at its maximum rate, output limited", output_rate_hz=float(fpga_output_rate_hz),
                                         metrics="n_pe", x_range=n_pe_x_range, y_range=n_pe_absolute_y_range, bins=n_pe_bins)
            if add(GROUP_GAMMA, section, "absolute_efficiency_npe_fpga_rate", fig):
                head = ["Chain", "Clock", "Interval (cycles)", "Latency (cycles)", "f_max = 1 / (interval x clock)", "NSB windows in", "Share let through",
                        "Same threshold as the NSB rate of the statistics", "Trigger rate out", "Gammas fired / read", "Source of the timing"]
                table = ("<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
                         + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows) + "</tbody></table>"
                         + "<p>A hypothetical case, no pre-trigger: each chain is fed with pure NSB, as many windows per second as its implementation can take "
                           "(f_max; the latency does not limit it), at most one per NSB window of the statistics (a streaming design such as the TDSCAN sees "
                           "every window). Its threshold is then lowered until its output reaches the output rate: it may let through the share output / input "
                           "of the windows. A chain with a lower f_max sees fewer windows, so it can keep a lower threshold. In the FPGA the CNNs sit behind a "
                           "pre-trigger; that cascade needs statistics of the CNN on the noise the pre-trigger lets through.</p>")
                page.add_text(GROUP_GAMMA, "FPGA timing of the chains", "fpga_timing_table", table)
            else:
                skipped.append(f"{section}: not drawn (no chain with an FPGA timing has scores)")
        add_combined(GROUP_GAMMA, "Absolute Efficiency vs Energy", "absolute_efficiency_energy", "absolute", metrics="energy", x_range=energy_x_range,
                     y_range=energy_absolute_y_range, bins=energy_bins)
        add_combined(GROUP_GAMMA, "Efficiency Ratio vs Energy", "ratio_efficiency_energy", "ratio", metrics="energy", x_range=energy_x_range,
                     y_range=energy_ratio_y_range, bins=energy_bins)

        # The same four figures (absolute / ratio, against n_pe / energy) for the other showers.
        for kind in ("proton", "muon"):
            if not p.base_config_result.get(f"num_events_{kind}", 0):
                continue
            p._report_kind = kind
            try:
                ranges = {"n_pe": p._kind_range(kind, "n_pe", n_pe_x_range), "energy": p._kind_range(kind, "energy", energy_x_range)}
                for what, plot_type, y_npe, y_energy in (("Absolute Efficiency", "absolute", n_pe_absolute_y_range, energy_absolute_y_range),
                                                          ("Efficiency Ratio", "ratio", n_pe_ratio_y_range, energy_ratio_y_range)):
                    for metric, label, y_range, nbins in (("n_pe", "Npe", y_npe, n_pe_bins), ("energy", "Energy", y_energy, energy_bins)):
                        add_combined(GROUP_PARTICLES, f"{kind.capitalize()}: {what} vs {label}",
                                     f"{plot_type}_efficiency_{'npe' if metric == 'n_pe' else 'energy'}_{kind}", plot_type, metrics=metric,
                                     x_range=ranges[metric], y_range=y_range, bins=nbins)
            finally:
                p._report_kind = "gamma"

        # The whole sample of the reference file, whatever the trigger does.
        add(GROUP_SAMPLE, "Npe Distribution (all gamma events)", "distribution_npe", run.distribution("n_pe", n_pe_x_range, n_pe_bins, "Npe distribution (all gamma events)"))
        add(GROUP_SAMPLE, "Energy Distribution (all gamma events)", "distribution_energy",
            run.distribution("energy", energy_x_range, energy_bins, "Energy distribution (all gamma events)"))
        add(GROUP_SAMPLE, "n_pe vs Energy (all gamma events)", "npe_vs_energy", run.npe_vs_energy(energy_x_range, n_pe_x_range, "n_pe vs energy (all gamma events)"))

        add(GROUP_GAMMA, "ROC Curve (gamma vs NSB)", "roc_curves", run.roc(items, "ROC curve (gamma vs NSB, pre-threshold score)"))
        if impact_distance_range is None:
            impact_distance_range = p._auto_impact_distance_range()
        add(GROUP_GAMMA, "Gamma Efficiency vs Impact Distance", "efficiency_vs_impact_distance",
            run.efficiency_vs_impact_distance(items, impact_distance_range, impact_distance_bins, "Gamma trigger efficiency vs impact distance"))

        # Per-fold leakage: one row per chain (a chain plotted under several conditions is one run), only for files that hold folds.
        if cross_validation:
            seen_chains: set = set()
            cv_configs, cv_labels = [], []
            for cfg, _label, _slug, short_name, _fold in descriptions:
                key = p._config_color_key(cfg)
                if key not in seen_chains:
                    seen_chains.add(key)
                    cv_configs.append(cfg)
                    cv_labels.append(short_name)
            rows = p._resolve_cv_rows(cv_configs, cv_labels, condition=cross_validation_condition)
            for index, row in enumerate(rows):
                name = f"cross_validation_{index + 1}" if len(rows) > 1 else "cross_validation"
                add(GROUP_FOLDS, f"Cross-Validation — {row[0]}", name, run.cross_validation(row, cross_validation_n_sigma, "Cross-validation: every fold of one run"))
            if len(rows) > 1:
                add(GROUP_FOLDS, "Cross-Validation — all runs (deviation from fold 0, in sigma)", "cross_validation_all",
                    run.cross_validation_all(rows, cross_validation_n_sigma, "Cross-validation: deviation of every fold from fold 0, in sigma"))

        # Protons and muons next to the gammas.
        add(GROUP_PARTICLES, "Efficiency of Gammas, Protons and Muons vs NSB Rate", "particle_efficiency_vs_rate",
            run.particle_efficiency_vs_rate(items, "Trigger efficiency vs NSB rate"))
        add(GROUP_PARTICLES, "Efficiency of Gammas, Protons and Muons vs Energy", "particle_efficiency_vs_energy",
            run.particle_efficiency_vs_metric(items, "Trigger efficiency vs energy", "energy", energy_x_range))
        add(GROUP_PARTICLES, "Efficiency of Gammas, Protons and Muons vs n_pe", "particle_efficiency_vs_npe",
            run.particle_efficiency_vs_metric(items, "Trigger efficiency vs n_pe", "n_pe", n_pe_x_range))
        add(GROUP_PARTICLES, "Efficiency Ratio to the Base Trigger vs NSB Rate (Gammas, Protons, Muons)", "particle_ratio_vs_rate",
            run.particle_ratio_vs_rate(items, "Efficiency ratio to the reference chain at equal NSB rate — gammas, protons, muons"))
        add(GROUP_PARTICLES, "Efficiency Ratio to the Base Trigger vs Energy (Gammas, Protons, Muons)", "particle_ratio_vs_energy",
            run.particle_ratio_vs_metric(items, "Efficiency ratio to the reference chain vs energy", "energy", energy_x_range))
        add(GROUP_PARTICLES, "Efficiency Ratio to the Base Trigger vs n_pe (Gammas, Protons, Muons)", "particle_ratio_vs_npe",
            run.particle_ratio_vs_metric(items, "Efficiency ratio to the reference chain vs n_pe", "n_pe", n_pe_x_range))

        # Share of the triggered gammas that also pass each gate (optional).
        if gate_configs:
            for entry in gate_configs:
                if not (isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], list) and isinstance(entry[1], str)):
                    raise ValueError("gate_configs must be a list of (config, label) pairs, e.g. [(CONFIG_VALID, 'valid Hillas')].")
            notes: List[str] = []
            for metric, suffix, name, x_range, nbins in (("n_pe", "npe", "Npe", n_pe_x_range, n_pe_bins), ("energy", "energy", "Energy", energy_x_range, energy_bins)):
                section = f"Share of Triggered Gammas Passing the Gate vs {name}"
                if not add(GROUP_GAMMA, section, f"gate_share_{suffix}",
                           run.gate_share(items, list(gate_configs), x_range, nbins, gate_min_triggered, notes, metric, f"Triggered gammas that pass the gate vs {name.lower()}")):
                    notes.append(f"Gate share vs {name}: not drawn (no gate could be read, see above)")
            skipped.extend(note for note in dict.fromkeys(notes) if note not in skipped)

        # One chain at a time: its score quantizer, the distribution of its score, its efficiency map, its own rate scan.
        for cfg, label, slug, short_name, fold in descriptions:
            p._apply_fold_override(fold)
            add(GROUP_CHAINS, f"Score Quantizer — {short_name}", f"score_quantizer_{slug}", run.score_quantizer(cfg, short_name))
            add(GROUP_CHAINS, f"Score Distribution — {short_name}", f"score_distribution_{slug}", run.score_distribution(cfg, short_name))
            add(GROUP_CHAINS, f"Efficiency Map (E × impact distance) — {short_name}", f"efficiency_map_{slug}",
                run.efficiency_map(cfg, short_name, energy_x_range, impact_distance_range))
            result = p.get_results(cfg)
            if result is None:
                continue
            if not result.get("has_pre_threshold_score", False):
                skipped.append(f"{label}: no '{PRE_THRESHOLD_SCORE_DATASET}' dataset, skipped individual trigger-rate plot")
                continue
            if not add(GROUP_CHAINS, f"NSB Trigger Rate vs Threshold — {short_name}", f"trigger_rate_vs_threshold_{slug}",
                       run.trigger_rate_vs_threshold([(cfg, short_name, fold)], f"NSB trigger rate vs threshold — {short_name}", max_points=individual_rate_scan_max_points)):
                skipped.append(f"{label}: failed to generate individual trigger-rate plot")

        page.skipped = list(dict.fromkeys(skipped))
        html_path = page.write(output_dir, html_name=html_name)
        if generate_pdf:
            print_pdf(html_path, os.path.join(output_dir, pdf_name))
        if save_svg:
            export_svg(html_path, os.path.join(output_dir, "figures"))
        return html_path
    finally:
        p._apply_fold_override()   # back to the constructor's fold
