"""The figures of the night report, as Plotly figures (``triggerkit.Statistics.figures``): nothing is written here.

Every function returns a list of blocks, in the order they go on the page: ``("figure", name, title, figure)`` or ``("text", name, title, html)``.
``name`` is the file name of the figure (without extension). The limits of the axes come from the data, not from a particular night.

What was one page of several panels in the PDF of the first versions is here one part of the report with one figure per panel: each can be
zoomed, its curves hidden, and put alone in a slide.
"""
import datetime as dt
import html

import numpy as np

from triggerkit.camera import sst1m
from triggerkit.FileIO import layout
from triggerkit.realdata import rates
from triggerkit.Statistics import figures as pf

COLOUR = {"p7": "#2166ac", "td": "#d6604d"}
NAME = {"p7": "patch7", "td": "TDSCAN"}
BOTH, P7_ONLY, TD_ONLY, QUIET = "#762a83", "#7aa6d1", "#eaa398", "#999999"
EPOCH = dt.datetime(2000, 1, 1)
WINDOWS_PER_S = 250e6 / 50        # normalised ROC: FP / 5 MHz = probability that a 50-sample readout window (200 ns at 250 MHz) fires on noise alone
GREEN, MAGENTA, GREY = "#1a7a3a", "#c71585", "#555555"
NSB_COLOUR = "#b8860b"


def _day(d):
    return (EPOCH + dt.timedelta(seconds=d["utc"][0])).strftime("%d/%m/%Y")


def _x(k, offset, T):
    return np.asarray(T, float) + (offset if k == "td" else 0.0)


def _figure(name, title, traces, figure_layout, legend="auto"):
    return ("figure", name, title, pf.figure(traces, figure_layout, legend=legend))


def _text(name, title, lines):
    """A block of text: ``lines`` are strings, or ``(string, True)`` for a line in bold."""
    out = []
    for line in lines:
        text, bold = line if isinstance(line, tuple) else (line, False)
        if not text:
            out.append("<br>")
        else:
            out.append(f"<p class=\"{'head' if bold else 'line'}\">{html.escape(text)}</p>")
    return ("text", name, title, "".join(out))


def _shade_x(x0, x1, axes=("x", "y")):
    """A grey band between two positions of the x axis, over the whole height of the axes."""
    return {"type": "rect", "xref": axes[0], "x0": x0, "x1": x1, "yref": f"{axes[1]} domain", "y0": 0, "y1": 1, "fillcolor": "rgba(95,95,95,0.13)",
            "line": {"width": 0}, "layer": "below"}


def _time_axis(lo, hi, title):
    axis = pf.axis(title)
    axis.update(type="date", tickformat="%H:%M", range=[pf.iso([lo], EPOCH)[0], pf.iso([hi], EPOCH)[0]])
    return axis


def _counts2d(a, b, bins):
    return np.histogram2d(a, b, bins=bins)[0]


def _density_steps(values, edges, name, colour, axes=("x", "y"), percent=False, dash="solid", width=2.0, in_legend=True, group=None):
    """The histogram of ``values`` as a staircase: its density, or with ``percent`` the share of the values in each bin (in %)."""
    counts = np.histogram(values, bins=edges)[0].astype(float)
    height = 100.0 * counts / max(len(values), 1) if percent else counts / max(counts.sum(), 1.0) / np.diff(edges)
    trace = pf.curve(0.5 * (edges[:-1] + edges[1:]), height, name, colour, markers=False, dash=dash, width=width, axes=axes, in_legend=in_legend, group=group,
                     hover="%{x:.4g}<br><b>%{y:.3g}</b>")
    trace["line"]["shape"] = "hvh"
    return trace


# ---------------------------------------------------------------- evolution
def evolution(A, d, camera_log=None, nsb_values=None, analysed=None):
    """Camera counters and recorded rate, trigger rates by class (x C, 10 s bins) and NSB during the whole acquisition (UTC). ``analysed`` = (start, end) of the analysed period (shaded)."""
    t = A["utc"]
    active = A["on7"] | A["ontd"]
    lo, hi = (t[active].min(), t[active].max()) if active.any() else (t.min(), t.max())
    lo, hi = lo - 180, hi + 180                                      # only the time around the periods where a trigger fires
    sec = t - lo
    edges = np.arange(0, hi - lo + 10, 10.0)
    mid = pf.iso(lo + edges[:-1] + 5, EPOCH)
    ped = layout.is_pedestal(A["event_type"])
    p7, td = A["p7_fpga"], A["td_fpga"]
    present = np.histogram(sec, edges)[0] > 0
    h = lambda m: np.where(present, np.histogram(sec[m], edges)[0] / 10.0, np.nan)
    C = d["c"]
    shapes = [_shade_x(*pf.iso(analysed, EPOCH))] if analysed is not None else []
    time_title = f"UTC time, {_day(d)} (file DATE + camera clock, aligned on the slow control: a few seconds of uncertainty" + ("; grey: analysed period)" if analysed is not None else ")")
    hover = "%{x|%H:%M:%S}<br><b>%{y:.4g}</b>"
    blocks = []

    traces = []
    if camera_log is not None:
        ct, queue, sent = camera_log
        keep = (ct >= lo) & (ct <= hi)
        traces.append(pf.curve(pf.iso(ct[keep], EPOCH), queue[keep], "camera counter: triggers put in the queue", pf.INK, markers=False, width=1.2, dates=True, hover=hover))
        traces.append(pf.curve(pf.iso(ct[keep], EPOCH), sent[keep], "DAQ: events sent (what the files hold)", "#808080", markers=False, width=1.2, dates=True, hover=hover))
    traces.append(pf.curve(mid, h(np.ones_like(ped)), "all events in the files (10 s)", "#333333", markers=False, width=1.0, dash="dash", dates=True, hover=hover))
    blocks.append(_figure("evolution_counters", "Camera counters and recorded events", traces,
                          pf.layout("Camera counters and recorded events", f"the DAQ writes part of the triggers (x{C:.2f} for the camera rate in the analysed period)",
                                    x=_time_axis(lo, hi, time_title), y=dict(pf.axis("Rate (Hz)"), rangemode="tozero"), shapes=shapes)))

    traces = []
    for m, name, col in ((p7, "patch7 fired", COLOUR["p7"]), (td, "TDSCAN fired", COLOUR["td"]), (p7 & td, "both", BOTH), (p7 & ~td, "patch7 only", P7_ONLY), (td & ~p7, "TDSCAN only", TD_ONLY)):
        traces.append(pf.curve(mid, C * h(m & ~ped), name + f" (x{C:.2f})", col, markers=False, width=2.0 if name in ("patch7 fired", "TDSCAN fired") else 1.2, dates=True, hover=hover))
    traces.append(pf.curve(mid, h(ped), "pedestal events (recorded, not corrected)", "#737373", markers=False, width=1.2, dates=True, hover=hover))
    blocks.append(_figure("evolution_rates", "Trigger rate during the acquisition", traces,
                          pf.layout("Trigger rate during the acquisition", f"analysed period: patch7 {d['thr']['p7']}, TDSCAN {d['thr']['td']}; 10 s bins, x{C:.2f} for the DAQ loss",
                                    x=_time_axis(lo, hi, time_title), y=dict(pf.axis("Trigger rate (Hz)"), rangemode="tozero"), shapes=shapes)))

    if nsb_values is not None and len(nsb_values):
        tn = A["nsb_utc"]
        order = np.argsort(tn)
        tn, nv = tn[order], np.asarray(nsb_values, float)[order]
        gap = np.flatnonzero(np.diff(tn) > 120) + 1                   # no line across a hole in the data
        tn, nv = np.insert(tn, gap, tn[gap - 1] + 1), np.insert(nv, gap, np.nan)
        inside = (tn >= lo) & (tn <= hi)
        trace = pf.curve(pf.iso(tn[inside], EPOCH), nv[inside], "NSB", NSB_COLOUR, width=1.0, size=4, dates=True, hover="%{x|%H:%M:%S}<br><b>%{y:.0f} MHz</b>")
        blocks.append(_figure("evolution_nsb", "Estimated NSB, camera mean", [trace],
                              pf.layout("Estimated NSB, camera mean", "pixel variance of the pedestal events, sst1mpipe nsb_tools model; extrapolated outside the range of its spline",
                                        x=_time_axis(lo, hi, time_title), y=pf.axis("NSB (MHz)"), shapes=shapes), legend="none"))
    else:
        blocks.append(_text("evolution_nsb", "Estimated NSB", ["NSB not estimated: no pedestal events"]))
    return blocks


# ---------------------------------------------------------------- noise + physics fits and ROC
def _pedestal_rate(d, f, k):
    """The pedestal windows as they are: thresholds, rate obtained by varying the threshold (rate = -ln(1 - fraction of windows above) / W) and its error."""
    n = d["n"]
    s = np.sort(d["ped"][k])
    T = np.arange(f["t0n"] - 40 if k == "p7" else f["t0n"] - 150, d["ped"][k].max(), 1.0 if k == "p7" else 4.0)
    kk = n - np.searchsorted(s, T, side="right")
    good = kk >= 5
    rate = -np.log1p(-kk / n) / rates.W
    err = np.where(kk > 0, rate / np.sqrt(np.maximum(kk, 1)), 0)
    step = 3 if k == "p7" else 1
    return T[good][::step], rate[good][::step], err[good][::step], float(rate[good].max())


def _threshold_axis(offset, lo, hi):
    return pf.axis(f"Absolute threshold (patch7: ADC; TDSCAN: register units {offset:+.0f}, native value in the hover)", limits=(lo, hi))


def _native(k, offset, T):
    """What the hover shows next to a point: the native threshold of its algorithm (the TDSCAN is drawn shifted by ``offset``)."""
    return [[float(v)] for v in np.asarray(T, float)]


_RATE_HOVER = "native threshold %{customdata[0]:.0f}<br><b>%{y:.4g} Hz</b>"


def noise_fit(F, d, offset):
    """The pedestal windows as they are, with the noise fit and its band. No subtraction."""
    traces, shapes, xs_lo, xs_hi, top = [], [], [], [], []
    for k in rates.KEYS:
        f, col = F[k], COLOUR[k]
        T, rate, err, highest = _pedestal_rate(d, f, k)
        traces.append(pf.curve(_x(k, offset, T), rate, f"{NAME[k]}: pedestal windows", col, lines=False, err=(err, err), size=4, opacity=0.8, custom=_native(k, offset, T), hover=_RATE_HOVER))
        top.append(highest)
        g = f["grid"]
        sel = g >= f["t0n"]
        traces += pf.band(_x(k, offset, g[sel]), f["Nlo"][sel], f["Nhi"][sel], col)
        traces.append(pf.curve(_x(k, offset, g[sel]), f["N"][sel], f"{NAME[k]}: noise fit (normal survival, above {f['t0n']:.0f})", col, markers=False, dash="dashdot", width=2.4,
                               custom=_native(k, offset, g[sel]), hover=_RATE_HOVER))
        for v in f["variants"].values():
            traces.append(pf.curve(_x(k, offset, g[sel]), v["N"][sel], "other tail shapes", col, markers=False, dash="dot", width=1.1, in_legend=False, custom=_native(k, offset, g[sel]), hover=_RATE_HOVER))
        shapes.append(pf.line_x(float(_x(k, offset, d["thr"][k])), color=col, dash="dot"))
        xs_lo.append(float(_x(k, offset, f["t0n"]))); xs_hi.append(float(_x(k, offset, d["thr"][k])))
    traces.append(pf.legend_key("other tail shapes (exp of a polynomial, order 3 and 4)", color=GREY, dash="dot"))
    traces.append(pf.legend_key("vertical dotted lines: thresholds set on the camera", color=GREY, dash="dot"))
    lay = pf.layout("Pedestal windows: trigger rate against threshold, with the noise fit", f"{d['n']} windows", x=_threshold_axis(offset, min(xs_lo) - 170, max(xs_hi) + 660),
                    y=pf.axis("Trigger rate of the pedestal windows (Hz)", log=True, limits=(0.3, 3 * max(top))), shapes=shapes)
    return [_figure("fits_noise", "Noise fit of the pedestal windows", traces, lay)]


def noise_physics(F, d, offset):
    """The whole tail of the pedestal windows (noise + physics), the triggered events, and the two fits."""
    span_eff = d["span"] / d["c"]
    traces, shapes, xs_lo, xs_hi, top = [], [], [], [], []
    for k in rates.KEYS:
        f, col = F[k], COLOUR[k]
        T, rate, err, highest = _pedestal_rate(d, f, k)
        traces.append(pf.curve(_x(k, offset, T), rate, f"{NAME[k]}: pedestal windows (noise + physics)", col, lines=False, err=(err, err), size=4, opacity=0.75, custom=_native(k, offset, T), hover=_RATE_HOVER))
        top.append(highest)
        tt, rt = rates.rate_curve(d["trig"][k], d["thr"][k], d["trig"][k].max(), 1 if k == "p7" else 4, span_eff)
        traces.append(pf.curve(_x(k, offset, tt), rt, f"{NAME[k]}: triggered events (x{d['c']:.2f})", col, markers=False, width=1.2, opacity=0.65, custom=_native(k, offset, tt), hover=_RATE_HOVER))
        g = f["grid"]
        sel = g >= f["t0n"]
        traces += pf.band(_x(k, offset, g[sel]), f["Nlo"][sel], f["Nhi"][sel], col)
        traces.append(pf.curve(_x(k, offset, g[sel]), f["N"][sel], f"{NAME[k]}: noise fit", col, markers=False, dash="dashdot", width=2.2, custom=_native(k, offset, g[sel]), hover=_RATE_HOVER))
        traces.append(pf.curve(_x(k, offset, g[sel]), f["P"][sel], "physics", pf.INK, markers=False, dash="dot", width=1.2, in_legend=False, custom=_native(k, offset, g[sel]), hover=_RATE_HOVER))
        traces.append(pf.curve(_x(k, offset, g[sel]), (f["N"] + f["P"])[sel], "noise + physics", col, markers=False, dash="dash", width=1.6, in_legend=False, custom=_native(k, offset, g[sel]), hover=_RATE_HOVER))
        shapes.append(pf.line_x(float(_x(k, offset, d["thr"][k])), color=col, dash="dot"))
        xs_lo.append(float(_x(k, offset, f["t0n"]))); xs_hi.append(float(_x(k, offset, d["thr"][k])))
    traces.append(pf.legend_key("physics (fit of the triggered events)", color=pf.INK, dash="dot"))
    traces.append(pf.legend_key("noise + physics", color=GREY, dash="dash"))
    lay = pf.layout("Noise + physics fit of the pedestal windows", f"{d['n']} windows: the pedestal tail is noise followed by a plateau of showers",
                    x=_threshold_axis(offset, min(xs_lo) - 170, max(xs_hi) + 660), y=pf.axis("Rate (Hz)", log=True, limits=(0.3, 3 * max(top))), shapes=shapes)
    return [_figure("noise_physics_fit", "Noise + physics fit of the pedestal windows", traces, lay)]


def physics_fit(F, d, offset):
    span_eff = d["span"] / d["c"]
    traces, shapes, lo, hi, top = [], [], [], [], []
    for k in rates.KEYS:
        f, col = F[k], COLOUR[k]
        tt, rt = rates.rate_curve(d["trig"][k], d["thr"][k], d["trig"][k].max(), 1 if k == "p7" else 4, span_eff)
        traces.append(pf.curve(_x(k, offset, tt), rt, f"{NAME[k]}: triggered events", col, markers=False, width=2.4, custom=_native(k, offset, tt), hover=_RATE_HOVER))
        g = f["grid"]
        sel = (g >= d["thr"][k] - 100) & (g <= rates.T1[k])
        traces += pf.band(_x(k, offset, g[sel]), f["Plo"][sel], f["Phi"][sel], col)
        inside = sel & (g >= f["t0p"])
        traces.append(pf.curve(_x(k, offset, g[inside]), f["P"][inside], f"{NAME[k]}: physics fit ({f['t0p']:.0f} to {rates.T1[k]:.0f})", pf.INK if k == "p7" else "#404040", markers=False,
                               dash="dashdot", width=1.8, custom=_native(k, offset, g[inside]), hover=_RATE_HOVER))
        outside = sel & ~inside
        traces.append(pf.curve(_x(k, offset, g[outside]), f["P"][outside], "extrapolation", col, markers=False, width=1.1, opacity=0.55, in_legend=False, custom=_native(k, offset, g[outside]), hover=_RATE_HOVER))
        shapes.append(pf.line_x(float(_x(k, offset, d["thr"][k])), color=col, dash="dot"))
        lo.append(float(_x(k, offset, d["thr"][k]))); hi.append(float(_x(k, offset, tt.max()))); top.append(float(rt.max()))
    lay = pf.layout("Physics fit of the triggered events", "thin line: extrapolation; vertical dotted lines: thresholds set on the camera", x=_threshold_axis(offset, min(lo) - 100, max(hi) + 50),
                    y=pf.axis(f"Trigger rate (Hz), x{d['c']:.2f} for the DAQ loss", log=True, limits=(0.1, max(top) * 1.5)), shapes=shapes)
    return [_figure("fits_physics", "Physics fit of the triggered events", traces, lay)]


def _camera_dot(x, y, name, colour, hover):
    dot = pf.curve([x], [y], name, colour, lines=False, hover=hover)
    dot["marker"].update(size=11, line={"color": pf.INK, "width": 1.2})
    return dot


def roc(F, d, norm=False, lin=False):
    """One point per threshold: FP against TP. ``norm``: FP divided by the number of windows per second and TP by the same physics rate for both algorithms."""
    g0, g1 = F["p7"]["fp_grid"][0], F["p7"]["fp_grid"][-1]
    common = max(F[k]["roc_main"][-1] for k in rates.KEYS)           # normalised ROC: the SAME physics rate for both algorithms (A_min is a property of the sky, not of the trigger): the larger TP at the end of the grid
    traces, ymin, ymax = [], [], []
    hover = "FP %{x:.4g}<br><b>TP %{y:.4g}</b>"
    for k in rates.KEYS:
        f, col = F[k], COLOUR[k]
        g, curve = f["fp_grid"], f["roc_main"]
        cam_fp, cam_tp = f["cam"]
        lo, hi = f["roc_main_band"]
        sx, sy = 1.0, 1.0
        if norm:
            lo, hi = lo / common, hi / common
            sx, sy = 1 / WINDOWS_PER_S, 1 / common
            curve = curve / common
        traces += pf.band(g * sx, lo, hi, col)
        inside = f["roc_measured"]
        traces.append(pf.curve(g[inside] * sx, curve[inside], NAME[k], col, markers=False, width=2.6, hover=hover))
        traces.append(pf.curve(g[~inside] * sx, curve[~inside], NAME[k] + " (physics fit)", col, markers=False, width=1.4, dash="dash", opacity=0.85, in_legend=False, hover=hover))
        for v in f["variants"].values():
            traces.append(pf.curve(g * sx, v["roc"] / (common if norm else 1.0), "other noise tail", col, markers=False, width=1.1, dash="dot", in_legend=False, hover=hover))
        traces.append(_camera_dot(cam_fp * sx, cam_tp * sy, f"{NAME[k]} at the camera threshold ({d['thr'][k]})", col, hover))
        ymin.append(float(np.nanmin(lo)))
        ymax.append(float(np.nanmax(hi)))
    traces += [pf.legend_key("solid: measured, TP = total rate − FP", color=GREY), pf.legend_key("dashed: below the camera threshold (nothing recorded): physics fit, rescaled to join", color=GREY, dash="dash"),
               pf.legend_key("dotted: other noise-tail shapes (exp of a polynomial, order 3 and 4)", color=GREY, dash="dot")]
    if norm:
        x_title = f"False positive rate: FP / {WINDOWS_PER_S / 1e6:.0f} MHz (one 50-sample window every 200 ns)"
        y_title = f"TP / {common:.0f} Hz (same scale for both algorithms)"
        if lin:
            x_axis, y_axis = dict(pf.axis(x_title, limits=(0.0, g1 / WINDOWS_PER_S)), exponentformat="power"), pf.axis(y_title, limits=(0.0, 1.05))
        else:
            x_axis = pf.axis(x_title, log=True, limits=(g0 / WINDOWS_PER_S, g1 / WINDOWS_PER_S))
            y_axis = pf.axis(y_title, log=True, limits=(max(0.05, 0.9 * min(ymin)), 1.05))
        title, name = f"Normalised ROC curve, patch7 and TDSCAN ({'linear' if lin else 'logarithmic'} axes)", "roc_normalised" + ("_linear" if lin else "")
    else:
        x_axis = pf.axis("Noise rate FP (Hz): pedestal windows, Gaussian-survival noise fit", log=True, limits=(g0, g1))
        y_axis = pf.axis(f"Physics rate TP (Hz) = total triggered rate (x{d['c']:.2f} DAQ factor) − FP", log=True, limits=(0.9 * max(min(ymin), 1e-3), 1.1 * max(ymax)))
        title, name = "Absolute ROC curve, patch7 and TDSCAN", "roc_absolute"
    return [_figure(name, title, traces, pf.layout(title, f"real data {_day(d)}; band: 16-84 % of 100 joint bootstraps", x=x_axis, y=y_axis), legend="below")]


def fit_notes(F, d):
    """What the fits and the ROC are, with the fitted values."""
    cam = f"the camera counted {d['camera_rate']:.0f} Hz of triggers, the files hold {d['nev'] / d['span']:.0f} Hz of events: triggered rates multiplied by C = {d['c']:.2f}" if d["camera_rate"] else \
        "no camera log: the rates are the RECORDED ones (the DAQ may have written only part of the triggers)"
    lines = [("Data", True),
             f"patch7 {d['thr']['p7']} + TDSCAN {d['thr']['td']} together; {d['span']:.0f} s recorded; {d['n']} pedestal windows of 42 samples (168 ns)",
             f"DAQ: {cam}", "",
             ("NSB: pedestal tail = noise + physics", True),
             "window fraction f(T) = 1 − (1 − f_N)(1 − f_P),  f_N = u · sf((T − μ)/σ) / sf((T_0N − μ)/σ) (normal survival),  f_P = 1 − exp(−P(T)·W),  W = 168 ns",
             "extended unbinned maximum likelihood on the 0.43 % highest windows (above T_0N), P(T) fixed (it models the plateau of showers)",
             "noise rate N(T) = −ln(1 − f_N) / W"]
    for k in rates.KEYS:
        f = F[k]; u, mu, sg = f["q"]
        lines.append(f"{NAME[k]}:  T_0N = {f['t0n']:.1f},  u = {u:.2e},  μ = {mu:.1f},  σ = {sg:.1f}")
    lines += ["", ("Physics: triggered events", True),
              "P(T) = R(>T_1) + R_in · (S(e) − S(E)) / (1 − S(E)),  S(e) = (1 + e/s)^(−α),  e = T − T_0P",
              "unbinned maximum likelihood on T_0P < T ≤ T_1 (T_1: patch7 1500, TDSCAN 4500)",
              "T_0P = first threshold where the fitted noise is below 5 % of the physics (iterated)"]
    for k in rates.KEYS:
        f = F[k]
        lines.append(f"{NAME[k]}:  T_0P = {f['t0p']:.0f},  {f['n_in']} events,  P(T_0P) = {f['r_in'] + f['pp'][2]:.1f} Hz,  α = {f['pp'][0]:.2f},  s = {f['pp'][1]:.0f}")
    lines += ["", ("ROC", True),
              "one point per threshold:  FP(T) = N(T),  TP(T) = R_total(T) − N(T) above the camera threshold (no physics model)",
              "below it: the physics fit P(T), rescaled to join, in dashes;  band: 16-84 % of 100 joint bootstraps"]
    for k in rates.KEYS:
        f = F[k]
        lines.append(f"{NAME[k]} at the camera threshold {d['thr'][k]}:  FP = {f['cam'][0]:.1f} Hz,  TP = total − FP = {f['cam'][1]:.1f} Hz")
    lines += ["", ("Limits", True),
              "the DAQ factor C is taken from the camera counter, assumed the same for every event",
              "the noise is fitted on the 0.43 % highest pedestal windows (about 3000): the extrapolation to the thresholds has a band",
              "TP is the physics seen in this run (mostly hadrons), not a gamma efficiency",
              "the FP at a camera threshold extrapolates the noise tail across the knee: it depends on its shape",
              "FP at the camera threshold (normal survival | order 3 | order 4):"]
    for k in rates.KEYS:
        lines.append(f"    {NAME[k]}: {F[k]['cam'][0]:.1f} | " + " | ".join(f"{F[k]['variants'][o]['fp']:.1f}" if o in F[k]["variants"] else "-" for o in rates.VARIANT_ORDERS) + " Hz")
    return [_text("fits_notes", "What the fits and the ROC are", lines)]


def roc_difference(F, d):
    """ROC with TP = measured total rate - FP (no physics model) against TP = physics fit, and the ratio of the two."""
    traces, ratios, seen = [], [], []
    hover = "FP %{x:.4g} Hz<br><b>%{y:.4g}</b>"
    fp_max = max(F[k]["N"][np.argmin(np.abs(F[k]["grid"] - d["thr"][k]))] for k in rates.KEYS) * 3
    for k in rates.KEYS:
        f, col = F[k], COLOUR[k]
        g, fpg = f["grid"], f["fp_grid"]
        thr = d["thr"][k]

        def curve(N, tot):
            return rates._measured_roc(fpg, N, tot, g, thr)
        cen = curve(f["N"], f["total"])
        boots = np.array([curve(n_, t_) for n_, t_ in zip(f["boots_N"], f["boots_tot"])])
        lo, hi = np.nanpercentile(boots, 16, axis=0), np.nanpercentile(boots, 84, axis=0)
        traces += pf.band(fpg, lo, hi, col, opacity=0.22)
        seen += [np.asarray(values, float)[np.asarray(fpg) <= fp_max] for values in (lo, hi, cen, f["roc_c"])]
        traces.append(pf.curve(fpg, cen, f"{NAME[k]}: TP = total − FP", col, markers=False, width=2.6, hover=hover))
        traces.append(pf.curve(fpg, f["roc_c"], f"{NAME[k]}: TP = physics fit", col, markers=False, width=1.6, dash="dash", hover=hover))
        i = int(np.argmin(np.abs(g - thr)))
        traces.append(_camera_dot(f["N"][i], f["total"][i] - f["N"][i], f"{NAME[k]} at the camera threshold ({thr})", col, hover))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios.append(pf.curve(fpg, cen / f["roc_c"], NAME[k], col, markers=False, width=2.4, hover=hover))
    limits = (float(F["p7"]["fp_grid"][0]), float(fp_max))
    shown = np.concatenate(seen)
    shown = shown[np.isfinite(shown) & (shown > 0)]
    tp_limits = (0.9 * float(shown.min()), 1.1 * float(shown.max())) if len(shown) else None
    sub = "band: 16-84 % of 100 joint bootstraps; the curve stops at the camera threshold"
    return [_figure("roc_total_minus_fp", "Absolute ROC: TP = measured total rate − FP, against TP = physics fit", traces,
                    pf.layout("Absolute ROC: TP = measured total rate − FP, against TP = physics fit", sub, x=pf.axis("Noise rate FP (Hz): pedestal windows, noise + physics fit", log=True, limits=limits),
                              y=pf.axis("Physics rate TP (Hz)", log=True, limits=tp_limits)), legend="below"),
            _figure("roc_total_minus_fp_ratio", "Ratio of the two definitions of TP", ratios,
                    pf.layout("Ratio of the two definitions of TP", "TP (total − FP) / TP (physics fit)", x=pf.axis("Noise rate FP (Hz)", log=True, limits=limits), y=pf.axis("Ratio"), shapes=[pf.line_y(1.0)]))]


# ---------------------------------------------------------------- patch7 against TDSCAN
def comparison_note(x, d, equal):
    """What the "equal trigger rate" set is, and what the rates of these figures are."""
    lines = []
    if equal:
        lines.append(f"Equal trigger rate: patch7 threshold raised to {x['thr7_eff']} (camera: {d['thr']['p7']}): {int(x['p7_fpga'].sum())} events, just above the {int(x['td_fpga'].sum())} of the TDSCAN ({d['thr']['td']}).")
    lines.append(f"Rates here = recorded events per second; the camera rate is x{d['c']:.2f}.")
    return lines


def _score_map(x, sc, st, bins, title, subtitle, name, thr7, thr_td, annotate_quiet=False):
    counts = _counts2d(sc, st, bins)
    cells = pf.heatmap(bins[0], bins[1], counts, color_title="Events", log_color=True, hover="patch7 %{x:.0f}<br>TDSCAN %{y:.0f}<br><b>%{customdata:.0f}</b> events<extra></extra>")
    notes = []
    if annotate_quiet and x["quiet"].any():
        notes.append(pf.note(f"pedestal events (recorded at regular intervals,<br>not triggered; {int(x['quiet'].sum())} events)", float(np.median(sc[x["quiet"]])), float(np.median(st[x["quiet"]])),
                             arrow=True, shift=(170, 0)))
    lay = pf.layout(title, subtitle, x=pf.axis("Largest patch7 cluster sum of the event", limits=(float(bins[0][0]), float(bins[0][-1]))),
                    y=pf.axis("Largest TDSCAN score of the event (register units)", limits=(float(bins[1][0]), float(bins[1][-1]))),
                    shapes=[pf.line_x(float(thr7), color=pf.INK), pf.line_y(float(thr_td), color=pf.INK)], annotations=notes)
    return _figure(name, title, [cells], lay, legend="none")


def overview(x, d, equal=False):
    """patch7 against TDSCAN on the same events: who fired, the two scores, rate curves with the TDSCAN shifted, light per class."""
    suffix = "_tr_equi" if equal else ""
    span, thr7, thr_td = d["span"], x["thr7_eff"], d["thr"]["td"]
    p7, td = x["p7_fpga"], x["td_fpga"]
    classes = [("patch7 only", p7 & ~td, COLOUR["p7"]), ("both", p7 & td, BOTH), ("TDSCAN only", td & ~p7, COLOUR["td"]), ("neither (pedestals)", x["quiet"], QUIET)]
    blocks = [_text("patch7_vs_tdscan_note" + suffix, "What is compared", comparison_note(x, d, equal))]

    fired = classes[:3]
    values = [c[1].sum() / span for c in fired]
    bar = pf.bars([c[0] for c in fired], values, [c[2] for c in fired], text=[f"{v:.0f} Hz<br>{int(c[1].sum())} events" for v, c in zip(values, fired)], hover="%{x}<br><b>%{y:.1f} Hz</b><extra></extra>")
    blocks.append(_figure("patch7_vs_tdscan_which" + suffix, "Which trigger fired", [bar],
                          pf.layout("Which trigger fired", f"patch7 = {thr7}, TDSCAN = {thr_td}, {span:.0f} s of data", x=pf.axis(""), y=pf.axis("Recorded events per second", limits=(0.0, max(values) * 1.25))), legend="none"))

    sc, st = x["p7_max"], x["td_max"]
    blocks.append(_score_map(x, sc, st, [np.linspace(0, max(1500, thr7 * 3), 150), np.linspace(0, st.max(), 150)], "The two scores of every recorded event", "dashed: the thresholds",
                             "patch7_vs_tdscan_scores" + suffix, thr7, thr_td, annotate_quiet=True))

    t7, r7 = rates.rate_curve(sc, thr7, sc.max(), 1, span)
    tt, rt = rates.rate_curve(st, thr_td, st.max(), 4, span)
    k7, kr7 = rates.rate_knee(t7, r7)
    kt, krt = rates.rate_knee(tt, rt)
    offset = k7 - kt
    lo = min(thr7, thr_td + offset)
    hover = "native threshold %{customdata[0]:.0f}<br><b>%{y:.4g} Hz</b>"
    traces = [pf.curve(t7, r7, "patch7 (ADC)", COLOUR["p7"], markers=False, custom=[[v] for v in t7], hover=hover),
              pf.curve(tt + offset, rt, f"TDSCAN (register units {offset:+.0f})", COLOUR["td"], markers=False, custom=[[v] for v in tt], hover=hover),
              pf.curve([k7], [kr7], "inflection point", pf.INK, lines=False, size=9, hover="inflection point<br>patch7 %{x:.0f} ADC"),
              pf.legend_key("recorded threshold, patch7", color=COLOUR["p7"], dash="dot"), pf.legend_key("recorded threshold, TDSCAN", color=COLOUR["td"], dash="dot")]
    shapes = [_shade_x(-400, float(lo)), pf.line_x(float(k7), color=GREY), pf.line_x(float(thr7), color=COLOUR["p7"], dash="dot", width=1.4), pf.line_x(float(thr_td + offset), color=COLOUR["td"], dash="dot", width=1.4)]
    notes = [pf.note(f"inflection point<br>patch7 {k7:.0f} ADC ({kr7:.0f} Hz)<br>TDSCAN {kt:.0f} reg. units ({krt:.0f} Hz)", float(k7), float(np.log10(max(kr7, 1e-9))), arrow=True, shift=(70, 55)),
             pf.note("no data below the<br>recorded thresholds", float(lo) - 20, 0.04, anchor="right", color=GREY, size=11)]
    notes[1].update(yref="y domain")
    blocks.append(_figure("patch7_vs_tdscan_rates" + suffix, "Rate if the threshold were higher", traces,
                          pf.layout("Rate if the threshold were higher (complete), absolute scale, TDSCAN shifted", "the two curves are aligned at their inflection point",
                                    x=pf.axis(f"Absolute threshold (patch7: ADC; TDSCAN: register units {offset:+.0f})", limits=(-400.0, float(max(t7.max(), (tt + offset).max())) * 1.02)),
                                    y=pf.axis("Trigger rate (Hz)", log=True, limits=(0.1, float(max(r7.max(), rt.max())) * 2)), shapes=shapes, annotations=notes)))

    total = x["trace_sum"]
    edges = np.linspace(np.percentile(total, 0.5), np.percentile(total, 99.5), 70)
    traces = [_density_steps(total[mask], edges, f"{name} ({int(mask.sum())})", colour) for name, mask, colour in classes if mask.any()]
    blocks.append(_figure("patch7_vs_tdscan_light" + suffix, "How much light there is in the events of each class", traces,
                          pf.layout("How much light there is in the events of each class", x=pf.axis("Sum of the whole trigger trace (all patches, all samples; ADC)"), y=dict(pf.axis("Share of the events (density)"), exponentformat="power"))))
    return blocks


def overview2(x, d, equal=False):
    """Agreement of the two algorithms at equal trigger rate, camera maps of the triggers, noise tail of the pedestals, full range of the scores."""
    suffix = "_tr_equi" if equal else ""
    span, thr7, thr_td = d["span"], x["thr7_eff"], d["thr"]["td"]
    p7, td = x["p7_fpga"], x["td_fpga"]
    centre = sst1m.patch_positions()
    blocks = []
    r_hi = max(3.0, td.sum() / span)
    rates_hz = np.logspace(np.log10(min(2, r_hi / 2)), np.log10(r_hi), 25)

    def agreement(o7, ot):
        out = []
        for r in rates_hz:
            n = max(1, int(round(r * span)))
            a, b = np.zeros(len(p7), bool), np.zeros(len(p7), bool)
            a[o7[:n]] = True; b[ot[:n]] = True
            out.append((a & b).sum() / (a | b).sum())
        return 100 * np.array(out)
    hot = int(np.argmax(np.bincount(x["td_patch"][td], minlength=432)))
    distance = np.hypot(*(centre - centre[hot]).T)
    near = distance <= 3 * np.sort(distance)[1] * 1.01
    s7, st = np.where(near[x["p7_patch"]], -1, x["p7_max"]), np.where(near[x["td_patch"]], -1, x["td_max"])
    hover = "%{x:.3g} Hz<br><b>%{y:.1f} %</b>"
    traces = [pf.curve(rates_hz, agreement(np.argsort(-x["p7_max"]), np.argsort(-x["td_max"])), "events fired by both / events fired by either", BOTH, hover=hover),
              pf.curve(rates_hz, agreement(np.argsort(-s7), np.argsort(-st)), f"same, without the {int(near.sum())} patches of the hot spot (patch {hot})", "#1b7837", dash="dash", hover=hover)]
    blocks.append(_figure("patch7_vs_tdscan_agreement" + suffix, "Same rate for patch7 and TDSCAN: how many events do they share?", traces,
                          pf.layout("Same rate for patch7 and TDSCAN: how many events do they share?", f"operating points: patch7 {p7.sum() / span:.0f} Hz, TDSCAN {td.sum() / span:.0f} Hz",
                                    x=pf.axis("Trigger rate of each algorithm (Hz); each threshold is set to give this rate", log=True, limits=(float(rates_hz[0]) * 0.9, float(rates_hz[-1]) * 1.1)),
                                    y=pf.axis("Agreement (%)", limits=(0.0, 105.0)), shapes=[pf.line_y(100.0, dash="solid", width=0.8)])))

    counts = {"patch7": np.bincount(x["p7_patch"][p7], minlength=432), "TDSCAN": np.bincount(x["td_patch"][td], minlength=432)}
    vmax = max(c.max() for c in counts.values())
    cells = pf.panels(2, gap=0.06)
    traces, x_axes, y_axes, titles = [], [], [], []
    for (x_name, y_name, _domain), (name, c) in zip(cells, counts.items()):
        traces.append(pf.camera_map(centre[:, 0], centre[:, 1], c, color_title="Triggers", vmax=vmax, axes=(x_name, y_name), name=name, show_scale=x_name == "x2", size=10.0))
        traces[-1]["marker"]["line"] = {"color": pf.AXIS, "width": 0.7}          # a patch that never fires is as light as the page: its outline shows it
        x_axes.append(dict(pf.axis(""), showticklabels=False, showgrid=False, ticks="", showline=False))
        y_axes.append(dict(pf.axis(""), showticklabels=False, showgrid=False, ticks="", showline=False, scaleanchor=x_name, scaleratio=1))
        titles.append(f"{name}: {int(c.sum())} triggers")
    lay = pf.panel_layout(pf.layout("Patch of the largest score, on the camera", "one dot per patch, coloured by its number of triggers (same scale for both)", height=560, title_gap=40), cells, x_axes, y_axes, titles)
    blocks.append(_figure("patch7_vs_tdscan_camera" + suffix, "Where on the camera each algorithm fires", traces, lay, legend="none"))

    ped = x["quiet"]
    traces = []
    for name, key, thr, colour in (("patch7", "p7_max", thr7, COLOUR["p7"]), ("TDSCAN", "td_max", thr_td, COLOUR["td"])):
        grid = np.linspace(0.45, 1.0, 60) * thr
        share = np.array([(x[key][ped] > g).mean() for g in grid]) if ped.any() else np.full(len(grid), np.nan)
        traces.append(pf.curve(grid / thr, np.where(share > 0, share, np.nan), f"{name} (threshold {thr})", colour, markers=False, hover="%{x:.3f} of the threshold<br><b>%{y:.3g}</b>"))
    blocks.append(_figure("patch7_vs_tdscan_noise_tail" + suffix, "Noise only (pedestal events)", traces,
                          pf.layout("Noise only (pedestal events): share whose largest score exceeds a fraction of the threshold", x=pf.axis("Score / threshold set on the camera", limits=(0.44, 1.01)),
                                    y=pf.axis(f"Share of the {int(ped.sum())} pedestal events above", log=True))))

    blocks.append(_score_map(x, x["p7_max"], x["td_max"], [np.linspace(0, max(x["p7_max"].max(), 1), 200), np.linspace(0, x["td_max"].max(), 200)], "Full range of the two scores", "dashed: the thresholds",
                             "patch7_vs_tdscan_full_range" + suffix, thr7, thr_td))
    return blocks


# ---------------------------------------------------------------- the saved flag against the recomputed one
def flag_check(x, d):
    """Does ``event_type`` 5 mean 'both algorithms fired at the same time'? The two algorithms are recomputed from the recorded traces with the thresholds set on the camera; per event the samples at which
    any patch is above its threshold, on the FPGA time axis (the TDSCAN output at sample t is our score at t - 2, so its samples 0 and 1 are unknown)."""
    from triggerkit.realdata import reader
    ns, lag = reader.PROFILE_SAMPLES, reader.LAG
    thr7, thr_td = d["thr"]["p7"], d["thr"]["td"]
    et = x["event_type"]
    p = x["p7_prof"] > thr7
    q = np.zeros_like(p)
    q[:, lag:] = x["td_prof"][:, :ns - lag] > thr_td
    hp, hq = p.any(1), q.any(1)
    first = lambda a: np.where(a.any(1), a.argmax(1), -1)
    fp, fq = first(p), first(q)
    hand = 1 * hp + 4 * hq
    both = hp & hq
    delay = fq - fp
    top = max(len(et), 10)
    blue, red, green = COLOUR["p7"], COLOUR["td"], "#1b7837"
    count_text = lambda n: [f"{v}" if v else "" for v in n]
    blocks = [_text("flag_check_note", "What is checked", [
        f"Does event_type 5 mean 'simultaneous'?  {_day(d)}, camera thresholds patch7 {thr7} / TDSCAN {thr_td}, {len(et)} events.",
        "A: the readout window is aligned on the first trigger, so the peak is by design; only the delay between the two algorithms carries information.",
        "B: type 5 appears only when both first cross at the same sample; one sample (4 ns) apart, the recorded flag keeps only the first one.",
        "C: recomputed flag = 1 if patch7 and/or 4 if TDSCAN is above its threshold anywhere in the window (5 = both); pedestals (8) = neither above threshold (computed 0, shown as 8 to match the saved "
        "flag); in orange: both fired in the window but the saved flag is 1 or 4.",
        "D, E: grey = TDSCAN slices 0-1, unknown (its output at t is our score at t − 2); logarithmic axis, zeros drawn at 0.5."])]

    mode = int(np.bincount(fp[hp]).argmax()) if hp.any() else 9
    xs = np.arange(max(0, mode - 2), mode + 7)
    traces = []
    for arr, h, c, lab in ((fp, hp, blue, "patch7"), (fq, hq, red, "TDSCAN")):
        n = np.array([(arr[h] == s).sum() for s in xs])
        traces.append(pf.bars(xs.tolist(), np.where(n > 0, n, np.nan), c, name=f"{lab} ({int(h.sum())} events)", text=count_text(n), hover="sample %{x}<br><b>%{y}</b> events"))
    blocks.append(_figure("flag_check_first_crossing", "A. Where each algorithm fires first", traces,
                          pf.layout("A. Where each algorithm fires first", x=dict(pf.axis("Sample of the first crossing above threshold (FPGA time)"), dtick=1), y=pf.axis("Events", log=True, limits=(0.8, 3 * top)),
                                    barmode="group")))

    ds = np.arange(-3, 4)
    traces = []
    for e, c in ((4, red), (5, green), (1, blue)):
        m = both & (et == e)
        n = np.array([(np.clip(delay[m], -3, 3) == v).sum() for v in ds])
        traces.append(pf.bars(ds.tolist(), np.where(n > 0, n, np.nan), c, name=f"recorded type {e}  (n={int(m.sum())})", text=count_text(n), hover="delay %{x}<br><b>%{y}</b> events"))
    delay_axis = dict(pf.axis("First crossing TDSCAN − first crossing patch7 (samples of 4 ns)"), tickmode="array", tickvals=ds.tolist(), ticktext=["≤ −3", "−2", "−1", "0", "+1", "+2", "≥ +3"])
    blocks.append(_figure("flag_check_delay", "B. Delay between the two algorithms", traces,
                          pf.layout("B. Delay between the two algorithms", f"{int(both.sum())} events where both fire", x=delay_axis, y=pf.axis("Events", log=True, limits=(0.8, 3 * max(both.sum(), 10))), barmode="group")))

    types, cols = (1, 4, 5, 8), (1, 4, 5, 0)
    names = {1: "patch7 (1)", 4: "TDSCAN (4)", 5: "both (5)", 8: "pedestals (8)"}
    mat = np.array([[int(((et == e) & (hand == v)).sum()) for v in cols] for e in types])
    col_names, row_names = [names[c if c else 8] for c in cols], [names[e] for e in types]
    cells = {"type": "heatmap", "x": col_names, "y": row_names, "z": [pf.numbers(row) for row in np.log10(mat + 1)], "colorscale": pf.SCALE, "showscale": False,
             "zmin": 0.0, "zmax": float(np.log10(mat.max() + 1) * 1.25), "customdata": mat.tolist(), "hovertemplate": "saved %{y}<br>recomputed %{x}<br><b>%{customdata}</b> events<extra></extra>"}
    notes = []
    for i, e in enumerate(types):
        for j, c in enumerate(cols):
            v = int(mat[i, j])
            wrong = bool(v) and (e, c) in ((1, 5), (4, 5))
            notes.append({"text": (f"<b>{v}</b>" if wrong else f"{v}") if v else "–", "x": col_names[j], "y": row_names[i], "xref": "x", "yref": "y", "showarrow": False,
                          "font": {"size": 15, "color": "#f47230" if wrong else ("#ffffff" if v > 0.6 * mat.max() else pf.INK)}})
    category = lambda title, values: dict(pf.axis(title), type="category", categoryorder="array", categoryarray=values, showgrid=False)
    blocks.append(_figure("flag_check_matrix", "C. Saved flag against recomputed flag", [cells],
                          pf.layout("C. Saved flag against recomputed flag", "number of events; orange: both fired in the window but the saved flag is 1 or 4", x=category("Recomputed flag", col_names),
                                    y=category("Saved flag (event_type)", row_names), annotations=notes), legend="none"))

    sl = np.arange(ns)
    for name, title, n7, nt in (("flag_check_first_slice", f"D. First crossing above threshold, over the {ns} time slices", np.bincount(fp[hp], minlength=ns), np.bincount(fq[hq], minlength=ns)),
                                ("flag_check_every_slice", "E. Every time slice above threshold (an event can count several)", p.sum(0), q.sum(0))):
        traces = []
        for counts, colour, label, dash in ((n7, blue, "patch7", "dash"), (nt, red, "TDSCAN", "solid")):
            trace = pf.curve(sl, np.maximum(counts, 0.5), label, colour, markers=False, dash=dash, hover="slice %{x}<br><b>%{y:.0f}</b> events")
            trace["line"]["shape"] = "hvh"
            traces.append(trace)
        blocks.append(_figure(name, title, traces, pf.layout(title, "grey: TDSCAN slices unknown", x=pf.axis("Time slice (FPGA time)", limits=(-0.5, ns - 0.5)), y=pf.axis("Events", log=True, limits=(0.8, 3 * top)),
                                                           shapes=[_shade_x(-0.5, lag - 0.5)])))
    return blocks


# ---------------------------------------------------------------- the triggering triplet around the first crossing
def trigger_profile(data, d):
    """The traces of the triggering triplet, TDSCAN only against patch7 only, aligned on the first crossing of the camera threshold (FPGA time). ``data['td']`` / ``data['p7']`` = lists of the dicts of
    :func:`triggerkit.realdata.reader.extract_file`."""
    from triggerkit.realdata import reader
    off = np.arange(*reader.WINDOW)
    style = {"td": ("TDSCAN only", "#2e75d6"), "p7": ("patch7 only", "#e8751a")}
    arr = {k: {f: np.array([r[f] for r in v], float) for f in ("trig", "nb_best", "nb_mean", "all_mean", "centre", "n_above")} for k, v in data.items() if len(v)}
    n = {k: len(v) for k, v in data.items()}
    blocks = [_text("trigger_profile_note", "What is compared", [
        f"Real data {_day(d)} (NSB-dominated, FPGA trigger traces): TDSCAN only against patch7 only, same measurements ({n.get('td', 0)} and {n.get('p7', 0)} events, a random sample of each class).",
        "Every trace is aligned on the first crossing of the camera threshold (sample 0)."])]
    if not arr:
        return blocks

    ybins = np.arange(0, 258, 2.0)
    x_edges = np.append(off, off[-1] + 1) - 0.5
    cells = pf.panels(2, gap=0.07)
    traces, shapes, titles = [], [], []
    for (x_name, y_name, _domain), k in zip(cells, ("td", "p7")):
        titles.append(f"Triggering triplet — {style[k][0]}")
        shapes.append(pf.line_x(0.0, axes=(x_name, y_name)))
        if k in arr:
            t = arr[k]["trig"]
            share = np.array([np.histogram(t[np.isfinite(t[:, i]), i], ybins)[0] / max(np.isfinite(t[:, i]).sum(), 1) for i in range(len(off))])
            traces.append(pf.heatmap(x_edges, ybins, share, log_color=True, shared_scale=True, axes=(x_name, y_name), hover="sample %{x:.0f}<br>%{y:.0f} ADC<br><b>%{customdata:.3g}</b> of the events<extra></extra>"))
    lay = pf.panel_layout(pf.layout("Intensity of the triggering triplet, sample by sample", "share of the events in each cell (logarithmic colour)", height=520, title_gap=40, shapes=shapes,
                                    coloraxis=pf.color_axis("Fraction of events per sample", low=1e-4, high=1.0, log_color=True)), cells,
                          [pf.axis("Sample − first crossing", limits=(float(x_edges[0]), float(x_edges[-1]))) for _ in cells],
                          [pf.axis("Triplet intensity (ADC)" if index == 0 else "", limits=(0.0, 260.0)) for index in range(2)], titles)
    blocks.append(_figure("trigger_profile_maps", "Intensity of the triggering triplet around the trigger", traces, lay, legend="none"))

    def lines(lo, hi, wide):
        out = []
        for k in ("td", "p7"):
            if k not in arr:
                continue
            name, c = style[k]
            short = name.split(" ")[0]
            m = (off >= lo) & (off <= hi)
            t = arr[k]["trig"][:, m]
            out += pf.band(off[m], np.nanpercentile(t, 16, 0), np.nanpercentile(t, 84, 0), c, opacity=0.13)
            out.append(pf.curve(off[m], np.nanmean(t, 0), f"{short}: triggering triplet", c, markers=not wide, width=2.4, hover="sample %{x}<br><b>%{y:.1f} ADC</b>"))
            out.append(pf.curve(off[m], np.nanmean(arr[k]["nb_best"][:, m], 0), f"{short}: brightest neighbour", c, markers=not wide, dash="dash", width=1.6, size=4, hover="sample %{x}<br><b>%{y:.1f} ADC</b>"))
            out.append(pf.curve(off[m], np.nanmean(arr[k]["nb_mean"][:, m], 0), f"{short}: mean of the 6 neighbours", c, markers=False, dash="dot", width=1.5, hover="sample %{x}<br><b>%{y:.1f} ADC</b>"))
        if wide:
            out.append(pf.curve(off, np.nanmean(next(iter(arr.values()))["all_mean"], 0), "all triplets (mean)", "#737373", markers=False, width=1.4, hover="sample %{x}<br><b>%{y:.1f} ADC</b>"))
        return out
    blocks.append(_figure("trigger_profile_mean_zoom", "Mean traces, −8 to +10 samples", lines(-8, 10, False),
                          pf.layout("Mean traces, −8 to +10 samples", "band: 16-84 % of the events", x=pf.axis("Sample − first crossing"), y=pf.axis("Intensity (ADC)"), shapes=[pf.line_x(0.0)])))
    blocks.append(_figure("trigger_profile_mean", "Mean traces around the trigger", lines(off[0], off[-1], True),
                          pf.layout("Mean traces around the trigger", "band: 16-84 % of the events", x=pf.axis("Sample − first crossing"), y=pf.axis("Intensity (ADC)"), shapes=[pf.line_x(0.0)])))

    bins = np.arange(0, 262, 4.0)
    traces = []
    for k in ("td", "p7"):
        if k in arr:
            name, c = style[k]
            thr = d["thr"][k]
            label = f"{name} > {thr}/128 ({len(arr[k]['trig'])} ev)" if k == "td" else f"{name} > {thr} ({len(arr[k]['trig'])} ev)"
            triplet = _density_steps(np.nanmax(arr[k]["trig"], 1), bins, label, c, group=label)
            neighbour = _density_steps(np.nanmax(arr[k]["nb_best"], 1), bins, label, c, dash="dash", width=1.4, in_legend=False, group=label)
            for trace in (triplet, neighbour):
                trace["y"] = [v if v else None for v in trace["y"]]          # an empty bin has no place on a logarithmic axis
            traces += [triplet, neighbour]
    traces += [pf.legend_key("solid: triggering triplet", color=GREY), pf.legend_key("dashed: brightest neighbour", color=GREY, dash="dash")]
    blocks.append(_figure("trigger_profile_max", "Largest value of the trace over the window", traces,
                          pf.layout("Largest value of the trace over the window", x=pf.axis("Maximum over the window (ADC)"), y=pf.axis("Density", log=True))))

    histograms = (("trigger_profile_brightest", "Where is the triggering triplet brightest?", "Sample of the triggering triplet's maximum − first crossing", np.arange(-12.5, 21.5), False,
                   lambda k: off[np.nanargmax(np.where(np.isfinite(arr[k]["trig"]), arr[k]["trig"], -1), 1)], lambda k, v: style[k][0]),
                  ("trigger_profile_centre", "How much of the trigger is the centre triplet?", "Centre contribution / score at the first crossing", np.linspace(0, 1.6, 80), False,
                   lambda k: arr[k]["centre"][np.isfinite(arr[k]["centre"])], lambda k, v: f"{style[k][0]} (median {np.median(v):.2f})"),
                  ("trigger_profile_local", "How local is the trigger?", "Patches above threshold at the first crossing", np.arange(0.5, 9.5), True,
                   lambda k: arr[k]["n_above"], lambda k, v: style[k][0]))
    for name, title, x_title, edges, log_y, values_of, label_of in histograms:
        traces = []
        for k in ("td", "p7"):
            if k in arr:
                values = values_of(k)
                trace = _density_steps(values, edges, label_of(k, values), style[k][1], percent=True)
                if log_y:
                    trace["y"] = [v if v else None for v in trace["y"]]
                traces.append(trace)
        blocks.append(_figure(name, title, traces, pf.layout(title, x=pf.axis(x_title), y=pf.axis("Events (%)", log=log_y))))
    return blocks


# ---------------------------------------------------------------- the two scores of every event
def _rate_of(score, thr, span):
    """The trigger rate each score would give as a threshold (0.5 event for the scores under the recorded threshold: they sit on the edge of the plane)."""
    s = np.sort(score)
    return np.maximum(len(s) - np.searchsorted(s, np.maximum(score, thr), side="right"), 0.5) / span


def _score_plane(x, d, rate, n_fine=(150, 150)):
    """The two scores of the events of ``x`` as a plane: in score units, or with ``rate`` as log10 of the rate each score would give as a threshold.
    Returns ``(sc, st, bins, x axis, y axis, lines of the plane, x label, y label)``."""
    span, thr7, thr_td = d["span"], x["thr7_eff"], d["thr"]["td"]
    if rate:
        sc, st = np.log10(_rate_of(x["p7_max"], thr7, span)), np.log10(_rate_of(x["td_max"], thr_td, span))
        top = float(np.log10(max((x["p7_max"] > thr7).sum(), (x["td_max"] > thr_td).sum()) / span))
        bins = [np.linspace(np.log10(0.02), top + 0.02, 70)] * 2
        lim = [top + 0.1, float(np.log10(0.02))]                          # the highest rates (the most common events) on the left and at the bottom
        ticks = [t for t in (100, 30, 10, 3, 1, 0.3, 0.1, 0.03) if np.log10(t) <= top + 0.1]
        def axis(title, sparse=False):
            shown = [t for t in ticks if not sparse or t in (100, 10, 1, 0.1)]         # narrow panels: the decades only
            return dict(pf.axis(title), range=lim, tickmode="array", tickvals=[float(np.log10(t)) for t in shown], ticktext=[f"{t:g}" for t in shown], tickangle=0)
        labels = ("patch7: trigger rate if its score were the threshold (Hz)", "TDSCAN: trigger rate if its score were the threshold (Hz)")
        marks = lambda axes: [{"type": "line", "xref": axes[0], "yref": axes[1], "x0": lim[0], "y0": lim[0], "x1": lim[1], "y1": lim[1], "line": {"color": pf.INK, "width": 1, "dash": "dash"}}]
    else:
        sc, st = x["p7_max"], x["td_max"]
        bins = [np.linspace(0, max(1500, 3 * thr7), n_fine[0]), np.linspace(0, st.max(), n_fine[1])]
        axis = lambda title, sparse=False: dict(pf.axis(title), tickangle=0, **({"nticks": 4} if sparse else {}))
        labels = ("Largest patch7 cluster sum of the event", "Largest TDSCAN score (register units)")
        marks = lambda axes: [pf.line_x(float(thr7), color=pf.INK, axes=axes), pf.line_y(float(thr_td), color=pf.INK, axes=axes)]
    return sc, st, bins, axis, labels, marks


def _plane_row(name, title, subtitle, x, d, rate, masks, vmax=None):
    """One figure: the plane of the two scores for several sets of events, side by side, with one colour scale (events per cell, logarithmic)."""
    sc, st, bins, axis, labels, marks = _score_plane(x, d, rate)
    every = _counts2d(sc, st, bins)
    vmax = vmax or float((every[:-1, :-1] if rate else every).max())
    cells = pf.panels(len(masks), gap=0.07)
    traces, shapes, x_axes, y_axes, titles = [], [], [], [], []
    sparse = len(masks) >= 4
    for index, ((x_name, y_name, _domain), (label, mask)) in enumerate(zip(cells, masks)):
        traces.append(pf.heatmap(bins[0], bins[1], _counts2d(sc[mask], st[mask], bins), log_color=True, shared_scale=True, axes=(x_name, y_name), hover="<b>%{customdata:.0f}</b> events<extra></extra>"))
        shapes += marks((x_name, y_name))
        x_axes.append(axis(labels[0] if index == len(masks) // 2 else "", sparse))
        y_axes.append(axis(labels[1] if index == 0 else ""))
        if not rate:
            x_axes[-1]["range"] = [float(bins[0][0]), float(bins[0][-1])]
            y_axes[-1]["range"] = [float(bins[1][0]), float(bins[1][-1])]
        head, _, detail = label.partition("|")                              # "name|what": the name in bold, then "what: N events" under it
        titles.append(f"{head}<br>{detail + ': ' if detail else ''}{int(mask.sum())} events")
    lay = pf.panel_layout(pf.layout(title, subtitle, height=540, title_gap=58, shapes=shapes, coloraxis=pf.color_axis("Events per cell", low=1.0, high=max(vmax, 1.0), log_color=True)),
                          cells, x_axes, y_axes, titles)
    return _figure(name, title, traces, lay, legend="none")


def scores_matrix(x, d):
    """The plane of the two scores of the recorded events, in score units and in trigger rate (the rate each score would give as a threshold); all events, triggered events, pedestal events.
    ``x`` is the equal-rate set of :func:`triggerkit.realdata.period.equalise`."""
    span, thr7, thr_td = d["span"], x["thr7_eff"], d["thr"]["td"]
    ped = layout.is_pedestal(x["event_type"])
    masks = (("All recorded events", np.ones(len(ped), bool)), ("Triggered events (no pedestals)", ~ped), ("Pedestal events", x["quiet"]))
    return [_text("scores_matrix_note", "What is shown", [
                f"The two scores of the recorded events, real data {_day(d)}, at equal trigger rate: patch7 {thr7}, TDSCAN {thr_td}. Rates are complete above the recorded thresholds; duration {span:.0f} s."]),
            _plane_row("scores_matrix", "The two scores of the recorded events, in score units", "dashed: the thresholds", x, d, False, masks),
            _plane_row("scores_matrix_rate", "The two scores of the recorded events, as trigger rates",
                       "dashed diagonal: same rarity for both; the events below the recorded thresholds sit on the left and bottom edges", x, d, True, masks)]


# ---------------------------------------------------------------- the emulation against the FPGA (chain A and chain B)
def chain_validation(x, d, algo, chain, example, nsb=None, nsb_utc=None):
    """The emulation against the FPGA decision for one algorithm: ``chain`` 'A' (recorded trigger traces -> our trigger) or 'B' (raw pixels -> our FADC -> our trigger).
    ``example`` = ``(recorded, mine)`` of one event (:func:`triggerkit.realdata.reader.example_event`). Only the events at the operating thresholds."""
    name, color = NAME[algo], GREEN if chain == "A" else MAGENTA
    base = f"chain_{chain}_{'tdscan' if algo == 'td' else 'patch7'}"
    thr = d["thr"][algo]
    unit = 128 if algo == "td" else 1
    fpga = x[algo + "_fpga"]
    score = x[algo + "_max" + ("B" if chain == "B" else "")]
    ours = score > thr
    files = np.unique(x["file"])
    off = d["offset_mean"]
    big = np.abs(off) > 20
    recorded, mine = example
    used = recorded if chain == "A" else mine
    px, py = (sst1m.patch_positions() * 10).T                            # mm
    what = "score" if algo == "td" else "cluster sum"
    if chain == "A":
        steps = ["raw waveforms and baselines (R0)  →  FPGA FADC  →  trigger traces recorded by the FPGA  →  our " + name + "  →  compared to the FPGA " + name + " output",
                 "What the camera does (the first two steps) is not redone: we start from the FADC output as it was recorded."]
    else:
        steps = ["raw waveforms and baselines (R0)  →  our FADC (baseline, sum of 3 pixels)  →  recomputed trigger traces  →  our " + name + "  →  compared to the FPGA " + name + " output",
                 f"We redo everything ourselves from the raw waveforms: the FADC, then the {name}."]
    blocks = [_text(base + "_note", f"Chain {chain}", [(f"Chain {chain}: start from the {'trigger traces recorded by the FPGA, redo the ' + name if chain == 'A' else 'raw waveforms (R0), redo the FADC then the ' + name}"
                                                        f"  —  {_day(d)}, {len(files)} files", True)] + steps)]

    rows = [(int(fpga[x["file"] == f].sum()), int((ours & fpga)[x["file"] == f].sum()), int((ours & ~fpga)[x["file"] == f].sum())) for f in files]
    eff = [100 * r[1] / max(r[0], 1) for r in rows]
    bar = pf.bars([int(f) for f in files], eff, color, hover="file %{x}<br><b>%{y:.1f} %</b>: %{customdata}<extra></extra>")
    bar["customdata"] = [f"{r[1]} of {r[0]}" for r in rows]
    blocks.append(_figure(base + "_found", "Do we find the events where the FPGA fired?", [bar],
                          pf.layout("Do we find the events where the FPGA fired?",
                                    f"total {sum(r[1] for r in rows)} of {sum(r[0] for r in rows)}; extra triggers that the FPGA did not fire: {sum(r[2] for r in rows)}",
                                    x=pf.axis("File of the acquisition (index)"), y=pf.axis("FPGA trigger decisions found again (%)", limits=(0.0, 110.0))), legend="none"))

    top = score.max() * 1.05
    t = np.linspace(0, top, 400)
    found = 100 * (ours & fpga).sum() / max(fpga.sum(), 1)
    share = np.array([100 * (score[fpga] > v).mean() for v in t]) if fpga.any() else np.full(len(t), np.nan)
    traces = [pf.curve(t / unit, share, f"events where the FPGA fired ({int(fpga.sum())})", "#d73027", markers=False, width=2.6, hover="threshold %{x:.4g}<br><b>%{y:.1f} %</b>"),
              pf.curve([thr / unit], [found], f"at the threshold set on the camera ({thr / unit:g}): {found:.1f} %", pf.INK, lines=False, size=9, hover="<b>%{y:.1f} %</b>")]
    blocks.append(_figure(base + "_share", "Share of the FPGA-triggered events that would fire, depending on the threshold", traces,
                          pf.layout("Share of the FPGA-triggered events that would fire, depending on the threshold", f"a patch fires when its {what} is above the threshold",
                                    x=pf.axis(f"{name} threshold ({'score = register / 128' if algo == 'td' else 'cluster sum'})", limits=(0.0, float(top / unit))),
                                    y=pf.axis(f"Events with a {what} above the threshold (%)", limits=(-3.0, 110.0)), shapes=[pf.line_x(float(thr / unit), color=GREY, dash="solid", width=4)])))

    ok = np.flatnonzero(~big)
    busy = int(ok[np.argmax(recorded[ok].max(axis=1))])
    shifted = int(np.flatnonzero(big)[np.argmax(off[big])]) if big.any() else int(ok[np.argsort(recorded[ok].max(axis=1))[-2]])
    cells = pf.panels(2, gap=0.08)
    traces, titles = [], []
    for index, ((x_name, y_name, _domain), (patch, label)) in enumerate(zip(cells, ((busy, f"patch {busy}: correct"), (shifted, f"patch {shifted}: {'shifted' if big.any() else 'correct'}")))):
        samples = np.arange(len(recorded[patch]))
        traces.append(pf.curve(samples, recorded[patch], "trace recorded by the FPGA", "#8fd19e", markers=False, width=5, axes=(x_name, y_name), in_legend=index == 0, group="recorded", hover="sample %{x}<br><b>%{y:.0f} ADC</b>"))
        traces.append(pf.curve(samples, used[patch], f"trace given to our {name}", color, markers=False, width=1.8, dash="dash", axes=(x_name, y_name), in_legend=index == 0, group="ours", hover="sample %{x}<br><b>%{y:.0f} ADC</b>"))
        titles.append(f"{label} (mean offset {off[patch]:.0f} ADC)")
    lay = pf.panel_layout(pf.layout("The trace given to our trigger, on one event", "two patches of one event of the acquisition", height=440, title_gap=40), cells,
                          [pf.axis("Sample (4 ns)") for _ in cells], [pf.axis("ADC" if index == 0 else "") for index in range(2)], titles)
    blocks.append(_figure(base + "_traces", "The trace given to our trigger, on one event", traces, lay, legend="below"))

    hidden = dict(showticklabels=False, showgrid=False, ticks="", showline=False)
    if chain == "A":
        dots = pf.curve(px, py, f"432 patches: the trace given to our {name} is the FPGA trace itself", "#cfd8e3", lines=False, size=9, hover="patch %{pointNumber}")
        traces, subtitle = [dots], "nowhere: the trace given to our trigger is the FPGA trace itself, on the 432 patches"
    else:
        same = pf.curve(px[~big], py[~big], f"{int((~big).sum())} patches: our FADC = FPGA trace", "#cfd8e3", lines=False, size=9, hover="our FADC = FPGA trace")
        traces = [same]
        if big.any():
            different = pf.camera_map(px[big], py[big], off[big], color_title="Mean (FPGA trace − ours) per patch (ADC)", size=12, vmax=float(max(off.max(), 1e-9)), name="shifted",
                                      hover="<b>%{marker.color:.0f} ADC</b><extra></extra>")
            different["marker"]["line"] = {"color": pf.INK, "width": 0.8}
            different.update(name=f"{int(big.sum())} patches: FPGA trace is larger than our FADC", showlegend=True)
            traces.append(different)
        subtitle = f"our FADC against the FPGA FADC: {int((~big).sum())} patches with the same trace, {int(big.sum())} where the FPGA trace is larger"
    lay = pf.layout(f"Camera front view: where the trace given to our {name} differs from the FPGA trace", subtitle, height=560, x=dict(pf.axis(""), **hidden),
                    y=dict(pf.axis(""), scaleanchor="x", scaleratio=1, **hidden))
    blocks.append(_figure(base + "_camera", f"Where the trace given to our {name} differs from the FPGA trace", traces, lay, legend="below"))

    t = x["utc"] - x["utc"].min()
    bin_s = 10.0
    edges = np.arange(0, t.max() + bin_s, bin_s)
    present = np.histogram(t, edges)[0] > 0
    rate = lambda m: np.where(present, np.histogram(t[m], edges)[0] / bin_s, np.nan)
    mid = edges[:-1] / 60
    traces = []
    for values, colour, label, dash, width in ((rate(fpga), "#d73027", "FPGA trigger rate", "solid", 2.4), (rate(ours), color, f"rate given by our {name}", "dash", 1.8)):
        trace = pf.curve(mid, values, label, colour, markers=False, dash=dash, width=width, hover="%{x:.1f} min<br><b>%{y:.1f} Hz</b>")
        trace.update(x=pf.numbers(mid), y=pf.numbers(values), connectgaps=False)          # the bins without an event stay as holes
        trace["line"]["shape"] = "hv"
        traces.append(trace)
    blocks.append(_figure(base + "_rate", "Trigger rate during the acquisition", traces,
                          pf.layout("Trigger rate during the acquisition", f"threshold {thr / unit:g}, recorded events per second, not corrected for the DAQ loss",
                                    x=pf.axis("Minutes since the first event of the analysed period"), y=dict(pf.axis("Recorded trigger rate (Hz)"), rangemode="tozero"))))
    if nsb is not None and len(nsb):
        tn = (np.asarray(nsb_utc, float) - x["utc"].min()) / 60
        keep = (tn >= mid.min() - 1) & (tn <= mid.max() + 1)
        blocks.append(_figure(base + "_nsb", "Estimated NSB during the analysed period", [pf.curve(tn[keep], np.asarray(nsb, float)[keep], "NSB", NSB_COLOUR, lines=False, size=5, hover="%{x:.1f} min<br><b>%{y:.0f} MHz</b>")],
                              pf.layout("Estimated NSB, camera mean", "from the pixel variance, sst1mpipe nsb_tools model", height=340, x=pf.axis("Minutes since the first event of the analysed period"),
                                        y=dict(pf.axis("NSB (MHz)"), rangemode="tozero")), legend="none"))
    return blocks


# ---------------------------------------------------------------- the Hillas parameters of r0_dl1 as a judge
def _share(mask, in_dl1, accepted):
    n, k = int((mask & in_dl1).sum()), int((mask & accepted).sum())
    p = k / n if n else np.nan
    return k, n, p, (np.sqrt(p * (1 - p) / n) if n else np.nan)


def hillas_scores_matrix(x, d, flags, labels, rate=False, min_events=15):
    """The two scores of the recorded events: all the triggers, then the events with and without usable Hillas parameters, for each cleaning. ``x`` = equal-rate set; ``flags[cleaner] = (in_dl1, accepted)``."""
    suffix = "_rate" if rate else ""
    thr7, thr_td = x["thr7_eff"], d["thr"]["td"]
    cleaners = list(flags)
    quiet = x["quiet"]
    first = flags[cleaners[0]][0]
    sub = ("axes: trigger rate of each algorithm if the event's score were the threshold; dashed diagonal: same rarity for both" if rate else f"dashed: equal-rate thresholds, patch7 {thr7}, TDSCAN {thr_td}")
    blocks = [_text("scores_matrix_hillas_note" + suffix, "What is shown", [
        f"The two scores of the recorded events: all the triggers, then the Hillas parameters of r0_dl1 — real data {_day(d)}.",
        "Usable Hillas parameters: after the cleaning at least 5 pixels, finite intensity / length / width, intensity > 0. Same colour scale for all the count maps."])]
    blocks.append(_plane_row("scores_matrix_hillas_usable" + suffix, "All recorded events, and those with usable Hillas parameters", sub, x, d, rate,
                             [("All recorded events", np.ones(len(quiet), bool))] + [(f"{labels[c]}|usable", flags[c][1]) for c in cleaners]))
    blocks.append(_plane_row("scores_matrix_hillas_unusable" + suffix, "Events of the DL1 file, pedestals, and events WITHOUT usable Hillas parameters", sub, x, d, rate,
                             [("DL1 file|no pedestals", first), ("Pedestal events|neither fired", quiet)]
                             + [(f"{labels[c]}|NOT usable", first & ~flags[c][1]) for c in cleaners]))

    sc, st, fine, axis, axis_labels, marks = _score_plane(x, d, rate)
    if rate:
        coarse = [np.linspace(fine[0][0], fine[0][-1], 36)] * 2
    else:
        coarse = [np.linspace(thr7 * 0.8, max(1500, 3 * thr7), 53), np.linspace(thr_td * 0.8, st.max(), 49)]
    cells = pf.panels(len(cleaners), gap=0.08)
    traces, shapes, x_axes, y_axes, titles = [], [], [], [], []
    for index, ((x_name, y_name, _domain), c) in enumerate(zip(cells, cleaners)):
        n_all, n_ok = _counts2d(sc[first], st[first], coarse), _counts2d(sc[flags[c][1]], st[flags[c][1]], coarse)
        share = np.where(n_all >= min_events, n_ok / np.maximum(n_all, 1), np.nan)
        traces.append(pf.heatmap(coarse[0], coarse[1], share, shared_scale=True, axes=(x_name, y_name), hover="<b>%{z:.2f}</b> usable<extra></extra>"))
        shapes += marks((x_name, y_name))
        x_axes.append(axis(axis_labels[0]))
        y_axes.append(axis(axis_labels[1] if index == 0 else ""))
        if not rate:
            x_axes[-1]["range"] = [float(coarse[0][0]), float(coarse[0][-1])]
            y_axes[-1]["range"] = [float(coarse[1][0]), float(coarse[1][-1])]
        titles.append(labels[c])
    lay = pf.panel_layout(pf.layout("Share of the DL1 events with usable Hillas parameters", f"blank: fewer than {min_events} events in the cell; {sub}", height=520, title_gap=40, shapes=shapes,
                                    coloraxis=pf.color_axis("Share with usable Hillas parameters", low=0.0, high=1.0)), cells, x_axes, y_axes, titles)
    blocks.append(_figure("scores_matrix_hillas_share" + suffix, "Share of the DL1 events with usable Hillas parameters", traces, lay, legend="none"))
    return blocks


def hillas_matrix(x, d, flags, labels, survival):
    """N_valid / N_fired: the share of the events each algorithm fired that have usable Hillas parameters, per cleaning, and the same by class (patch7 only, both, TDSCAN only)."""
    p7, td = x["p7_fpga"], x["td_fpga"]
    cleaners = list(flags)
    sets = [("patch7", p7), ("TDSCAN", td)]
    exclusive = [("patch7 only", p7 & ~td, COLOUR["p7"]), ("both", p7 & td, BOTH), ("TDSCAN only", td & ~p7, COLOUR["td"])]
    table, errors = np.zeros((len(cleaners), 2)), np.zeros((len(cleaners), 2))
    for i, c in enumerate(cleaners):
        in_dl1, acc = flags[c]
        for j, (_name, mask) in enumerate(sets):
            _k, _n, table[i, j], errors[i, j] = _share(mask, in_dl1, acc)
    col_names = [f"patch7<br>threshold {x['thr7_eff']}<br>{int(p7.sum())} events", f"TDSCAN<br>threshold {d['thr']['td']}<br>{int(td.sum())} events"]
    row_names = [f"{labels[c]}<br>pedestals surviving: {100 * survival[c]:.1f} %" for c in cleaners]
    cells = {"type": "heatmap", "x": col_names, "y": row_names, "z": [pf.numbers(row) for row in table], "colorscale": pf.SCALE, "showscale": False, "zmin": 0.0,
             "zmax": float(max(1.0, np.nanmax(table) * 1.2)), "hovertemplate": "<b>%{z:.3f}</b><extra></extra>"}
    notes = [{"text": f"{100 * table[i, j]:.1f} %<br>± {100 * errors[i, j]:.1f}", "x": col_names[j], "y": row_names[i], "xref": "x", "yref": "y", "showarrow": False,
              "font": {"size": 16, "color": "#ffffff" if table[i, j] > 0.6 * cells["zmax"] else pf.INK}} for i in range(len(cleaners)) for j in range(2)]
    category = lambda values, side=None: dict(pf.axis(""), type="category", categoryorder="array", categoryarray=values, showgrid=False, **({"side": side} if side else {}))
    sub = f"patch7 threshold raised to {x['thr7_eff']}; the DBSCANs run on the image minus the mean pedestal charge"
    blocks = [_figure("hillas_matrix", "N_valid / N_fired: events with usable Hillas parameters among the events each algorithm fired", [cells],
                      pf.layout("N_valid / N_fired: usable Hillas parameters among the events each algorithm fired", sub, height=260 + 110 * len(cleaners), x=category(col_names), y=dict(category(row_names), autorange="reversed"),
                                annotations=notes), legend="none")]
    patterns = ("", "/", "x", ".")
    traces = []
    for i, c in enumerate(cleaners):
        in_dl1, acc = flags[c]
        values = [_share(mask, in_dl1, acc) for _name, mask, _colour in exclusive]
        bar = pf.bars([f"{name}<br>({int(m.sum())} events)" for name, m, _colour in exclusive], [100 * v[2] for v in values], [colour for _name, _m, colour in exclusive], name=labels[c],
                      text=[f"{100 * v[2]:.0f}" for v in values], err=[100 * v[3] for v in values], opacity=1.0 - 0.22 * i, hover=f"{labels[c]}<br><b>%{{y:.1f}} %</b><extra></extra>")
        bar["marker"]["pattern"] = {"shape": patterns[i % 4], "fgcolor": pf.INK, "size": 6}
        bar["showlegend"] = True
        traces.append(bar)
    blocks.append(_figure("hillas_matrix_by_class", "The same, by class of events", traces,
                          pf.layout("Usable Hillas parameters, by class of events", "one bar per cleaning (its pattern), coloured by the class", x=pf.axis(""), y=pf.axis("Events with usable Hillas parameters (%)"),
                                    barmode="group")))
    return blocks


def hillas_rate_curves(x, d, flags, labels):
    """For every threshold of each algorithm: the trigger rate and the rate of the triggers with usable Hillas parameters, and the share usable, per cleaning. Complete up to the lower
    of the two operating rates (every event above the camera threshold was recorded); pedestal events left out."""
    span = d["span"]
    real = ~layout.is_pedestal(x["event_type"])
    top = x["td_fpga"][real].sum() / span
    algos = (("patch7", x["p7_max"], COLOUR["p7"]), ("TDSCAN", x["td_max"], COLOUR["td"]))
    cleaners = list(flags)
    cells = pf.panels(len(cleaners), gap=0.08)
    usable, share, titles = [], [], []
    for index, ((x_name, y_name, _domain), c) in enumerate(zip(cells, cleaners)):
        axes = (x_name, y_name)
        acc = flags[c][1]
        for name, score, colour in algos:
            s, a = score[real], acc[real]
            order = np.argsort(-s)
            n = np.arange(1, len(s) + 1)
            keep = (n / span <= top) & (n / span >= 2)
            rate = n[keep] / span
            confirmed = np.cumsum(a[order])[keep] / span
            pick = np.unique(np.linspace(0, len(rate) - 1, min(len(rate), 1500)).astype(int)) if len(rate) else np.array([], int)
            usable.append(pf.curve(rate[pick], confirmed[pick], name, colour, markers=False, axes=axes, in_legend=index == 0, group=name, hover="%{x:.3g} Hz<br><b>%{y:.3g} Hz usable</b>"))
            frac = confirmed / rate
            err = np.sqrt(frac * (1 - frac) / n[keep])
            share += pf.band(rate[pick], 100 * (frac - err)[pick], 100 * (frac + err)[pick], colour, axes=axes, opacity=0.25)
            share.append(pf.curve(rate[pick], 100 * frac[pick], name, colour, markers=False, axes=axes, in_legend=index == 0, group=name, hover="%{x:.3g} Hz<br><b>%{y:.1f} %</b>"))
        usable.append(pf.curve([2, top], [2, top], "every trigger usable", GREY, markers=False, dash="dot", width=1.0, axes=axes, in_legend=index == 0, group="all"))
        titles.append(labels[c])
    sub = f"{span:.0f} s of data, recorded events per second; pedestal events left out"
    limits = (2.0, float(max(top, 2.1)))
    rate_axes = lambda: [pf.axis("Trigger rate of the algorithm (Hz)", log=True, limits=limits) for _ in cells]
    return [_figure("hillas_rate_curves", "Triggers with usable Hillas parameters, per second", usable,
                    pf.panel_layout(pf.layout("Triggers with usable Hillas parameters, per second", sub, height=500, title_gap=40), cells, rate_axes(),
                                    [pf.axis("Triggers with usable Hillas parameters (Hz)" if index == 0 else "", log=True, limits=limits) for index in range(len(cells))], titles), legend="below"),
            _figure("hillas_rate_share", "Share of the triggers with usable Hillas parameters", share,
                    pf.panel_layout(pf.layout("N_valid / N_fired as a function of the trigger rate", sub, height=500, title_gap=40), cells, rate_axes(),
                                    [pf.axis("N_valid / N_fired (%)" if index == 0 else "") for index in range(len(cells))], titles), legend="below")]
