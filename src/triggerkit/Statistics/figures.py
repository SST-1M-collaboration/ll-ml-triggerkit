"""The figures of the statistics report, as Plotly figures.

A figure is a plain dict ``{"data": [traces], "layout": {...}, "legend": mode}``: what ``Plotly.newPlot`` takes, plus where the legend goes
(``"auto"``: inside the axes at a place that covers no curve, under the axes when there is none, decided in the browser by
``html_report``; ``"below"``: always under the figure; ``"none"``). Nothing here reads a statistics file: the functions take numbers and
return a figure, so the look of every figure of the report is decided in this one module.

The look: one surface (the page of the report), near-black text, grey for everything that is not data, a solid light grid, thin lines and
small markers, Wilson error bars with caps, plain numbers on logarithmic axes (``20, 50, 100`` and ``10 kHz``).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SURFACE = "#fbfbf8"
INK = "#1f1f1f"
MUTED = "#5f5f5f"
AXIS = "#b9b9b4"
GRID = "#e7e6e1"
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"

# Blue, orange, aqua, yellow, magenta, green, violet, red. The ORDER matters: neighbours stay apart for the three common colour-vision
# deficiencies (worst neighbouring pair: CIE delta E 11.8). The four after them are only reached by a ninth chain and more.
PALETTE = ["#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647", "#6C7C32", "#778AAE", "#862A16", "#750D86"]

_SCALE_STOPS = ((0.0, "#eef4fb"), (0.25, "#b6d5f8"), (0.5, "#6aabf1"), (0.75, "#2370cd"), (1.0, "#0e3d7e"))      # one hue, light to dark: the maps

# matplotlib line styles (the names the plotter uses for folds and particles) as Plotly dashes
DASH = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}

Figure = Dict[str, Any]


def numbers(values, digits: int = 6) -> List[Optional[float]]:
    """``values`` as a JSON list: rounded to ``digits`` significant digits, ``None`` where it is not finite."""
    array = np.asarray(values, dtype=np.float64).ravel()
    out: List[Optional[float]] = []
    for value in array:
        out.append(float(f"{value:.{digits}g}") if np.isfinite(value) else None)
    return out


def _decades(low: float, high: float) -> List[float]:
    return [10.0 ** k for k in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)]


def _decade_text(value: float) -> str:
    """A power of ten as a tick label: the plain number when it is short, else 10 with its exponent."""
    if 1e-3 <= value <= 1e5:
        return f"{value:g}"
    return f"10<sup>{int(round(np.log10(value)))}</sup>"


def _rate_text(value: float) -> str:
    for unit, scale in (("MHz", 1e6), ("kHz", 1e3)):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} Hz"


def axis(title: str = "", *, log: bool = False, limits: Optional[Tuple[float, float]] = None, rate: bool = False, percent: bool = False,
         categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One axis. ``limits``: what is shown at first, in data units. ``log``: logarithmic, with plain tick labels. ``rate``: the values are Hz and
    the ticks read ``10 kHz``. ``percent``: the values are fractions and the ticks read ``25 %``."""
    out: Dict[str, Any] = {
        "title": {"text": title, "font": {"color": MUTED, "size": 14}}, "gridcolor": GRID, "linecolor": AXIS, "tickcolor": AXIS, "ticks": "outside",
        "tickfont": {"color": MUTED, "size": 12.5}, "zeroline": False, "showline": True, "automargin": True,
    }
    if log:
        out["type"] = "log"
        if limits is not None and min(limits) > 0:
            out["range"] = [float(np.log10(limits[0])), float(np.log10(limits[1]))]
        low, high = limits if limits is not None and min(limits) > 0 else (None, None)
        if rate:
            ticks = _decades(low or 1e-3, high or 1e9)       # without limits: every decade a rate can fall on, Plotly shows those in view
            out.update(tickmode="array", tickvals=ticks, ticktext=[_rate_text(t) for t in ticks])
        elif low is not None and high / low < 300:
            ticks = [m * d for d in _decades(low, high) for m in (1, 2, 3, 5, 7) if low * 0.999 <= m * d <= high * 1.001]
            out.update(tickmode="array", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
        elif low is not None:
            ticks = _decades(low, high)
            out.update(tickmode="array", tickvals=ticks, ticktext=[_decade_text(t) for t in ticks])
        else:
            ticks = _decades(1e-15, 1e15)                    # without limits: every decade, Plotly shows those in view
            out.update(tickmode="array", tickvals=ticks, ticktext=[_decade_text(t) for t in ticks])
    elif limits is not None:
        out["range"] = [float(limits[0]), float(limits[1])]
    if percent:
        out["tickformat"] = ".3~%"
    if categories is not None:
        out.update(type="category", categoryorder="array", categoryarray=list(categories), tickangle=-35)
    return out


def layout(title: str, subtitle: str = "", *, x: Optional[Dict[str, Any]] = None, y: Optional[Dict[str, Any]] = None, height: int = 540,
           hover: str = "closest", title_gap: int = 14, **extra) -> Dict[str, Any]:
    """The layout every figure starts from: title in bold on the left, ``subtitle`` in grey under it, the report colours. ``title_gap``: the
    pixels between the title block and the top of the axes (more for a figure whose panels have their own titles)."""
    heading: Dict[str, Any] = {"text": f"<b>{title}</b>", "x": 0.0, "xref": "paper", "xanchor": "left", "y": 1.0, "yref": "paper", "yanchor": "bottom",
                               "pad": {"b": title_gap + (22 if subtitle else 0)}, "font": {"size": 17}}       # the subtitle hangs under the title: room for it
    if subtitle:
        heading["subtitle"] = {"text": subtitle, "font": {"size": 13, "color": MUTED}}
    out: Dict[str, Any] = {
        "paper_bgcolor": SURFACE, "plot_bgcolor": SURFACE, "font": {"family": FONT, "size": 13.5, "color": INK},
        "title": heading,
        "margin": {"l": 70, "r": 24, "t": title_gap + (66 if subtitle else 42), "b": 62}, "height": height, "hovermode": hover,
        "hoverlabel": {"bgcolor": SURFACE, "bordercolor": AXIS, "font": {"size": 12.5, "color": INK}},
        "legend": {"bgcolor": "rgba(251,251,248,0.9)", "font": {"size": 12.5, "color": INK}, "itemclick": "toggle", "itemdoubleclick": "toggleothers", "tracegroupgap": 0},
    }
    if x is not None:
        out["xaxis"] = x
    if y is not None:
        out["yaxis"] = y
    out.update(extra)
    return out


def curve(x, y, name: str, color: str, *, err: Optional[Tuple[Any, Any]] = None, dash: str = "solid", markers: bool = True, lines: bool = True,
          width: float = 2.0, hover: Optional[str] = None, custom: Optional[Sequence[Sequence[Any]]] = None, group: Optional[str] = None,
          in_legend: bool = True, axes: Tuple[str, str] = ("x", "y"), step: bool = False, opacity: float = 1.0, size: float = 6.0,
          dates: bool = False) -> Dict[str, Any]:
    """One curve. ``err``: ``(low, high)``, the two sides of the vertical error bar (a Wilson interval), drawn with caps. Points that are not
    finite are left out (with ``dates`` they are kept as holes in the line, so that it does not run across a gap in time). ``group``: curves of one
    group are hidden together by a click on their legend entry. ``step``: a staircase. ``dates``: ``x`` is a list of ISO date strings."""
    y_values = np.asarray(y, dtype=np.float64).ravel()
    if dates:
        keep = np.ones(len(y_values), dtype=bool)
        x_out: List[Any] = list(x)
    else:
        x_values = np.asarray(x, dtype=np.float64).ravel()
        keep = np.isfinite(x_values) & np.isfinite(y_values)
        x_out = numbers(x_values[keep])
    mode = "+".join(part for part, on in (("lines", lines), ("markers", markers)) if on) or "markers"
    trace: Dict[str, Any] = {
        "type": "scatter", "mode": mode, "name": name, "x": x_out, "y": numbers(y_values[keep]),
        "line": {"color": color, "width": width, "dash": dash, **({"shape": "hv"} if step else {})}, "marker": {"color": color, "size": size},
        "showlegend": bool(in_legend), "xaxis": axes[0], "yaxis": axes[1],
    }
    if opacity != 1.0:
        trace["opacity"] = opacity
    if dates:
        trace["connectgaps"] = False
    if err is not None:
        low, high = (np.nan_to_num(np.asarray(side, dtype=np.float64).ravel()[keep], nan=0.0, posinf=0.0, neginf=0.0) for side in err)
        trace["error_y"] = {"type": "data", "symmetric": False, "array": numbers(high), "arrayminus": numbers(low), "color": color, "thickness": 1.1, "width": 3}
    if group is not None:
        trace["legendgroup"] = group
    if custom is not None:
        trace["customdata"] = [list(row) for row, ok in zip(custom, keep) if ok]
    if hover is not None:
        trace["hovertemplate"] = hover
    return trace


def line_x(value: float, *, color: str = MUTED, dash: str = "dash", width: float = 1.0, axes: Tuple[str, str] = ("x", "y")) -> Dict[str, Any]:
    """A vertical reference line over the whole height of the axes (a target rate, a threshold), drawn under the curves."""
    return {"type": "line", "xref": axes[0], "x0": float(value), "x1": float(value), "yref": f"{axes[1]} domain", "y0": 0, "y1": 1,
            "line": {"color": color, "width": width, "dash": dash}, "layer": "below"}


def line_y(value: float, *, color: str = MUTED, dash: str = "dash", width: float = 1.0, axes: Tuple[str, str] = ("x", "y")) -> Dict[str, Any]:
    """A horizontal reference line over the whole width of the axes, drawn under the curves."""
    return {"type": "line", "xref": f"{axes[0]} domain", "x0": 0, "x1": 1, "yref": axes[1], "y0": float(value), "y1": float(value),
            "line": {"color": color, "width": width, "dash": dash}, "layer": "below"}


def band_y(low: float, high: float, *, axes: Tuple[str, str] = ("x", "y")) -> Dict[str, Any]:
    """A grey horizontal band over the whole width of the axes (the +-n sigma band of the cross-validation)."""
    return {"type": "rect", "xref": f"{axes[0]} domain", "x0": 0, "x1": 1, "yref": axes[1], "y0": float(low), "y1": float(high),
            "fillcolor": "rgba(95,95,95,0.09)", "line": {"width": 0}, "layer": "below"}


def legend_key(name: str, *, color: str = INK, dash: str = "solid", group: Optional[str] = None, axes: Tuple[str, str] = ("x", "y")) -> Dict[str, Any]:
    """An entry of the legend that draws nothing (the key of a line style, of a reference line)."""
    trace = {"type": "scatter", "mode": "lines", "x": [None], "y": [None], "name": name, "line": {"color": color, "width": 2, "dash": dash},
             "hoverinfo": "skip", "xaxis": axes[0], "yaxis": axes[1]}
    if group is not None:
        trace["legendgroup"] = group
    return trace


def heatmap(x_edges, y_edges, values, *, color_title: str = "", zmin: Optional[float] = None, zmax: Optional[float] = None, log_color: bool = False,
            hover: Optional[str] = None, axes: Tuple[str, str] = ("x", "y"), shared_scale: bool = False) -> Dict[str, Any]:
    """A map of ``values`` (shape ``(len(x_edges) - 1, len(y_edges) - 1)``) on cells given by their edges. One hue, light to dark. ``log_color``:
    the colour follows log10 of the value (the colour bar is then labelled with the values themselves; ``zmax`` is then the largest VALUE of the
    scale). ``shared_scale``: the map takes the colour scale of the layout (:func:`color_axis`), one colour bar for several maps of a figure."""
    x_edges, y_edges = np.asarray(x_edges, dtype=np.float64), np.asarray(y_edges, dtype=np.float64)
    z = np.asarray(values, dtype=np.float64).T
    trace: Dict[str, Any] = {
        "type": "heatmap", "x": numbers(x_edges), "y": numbers(y_edges),      # one more value than cells: Plotly reads them as the edges of the cells
        "colorscale": [list(stop) for stop in _SCALE_STOPS], "hoverongaps": False,
        "colorbar": {"title": {"text": color_title, "side": "right", "font": {"color": MUTED}}, "outlinewidth": 0, "thickness": 14, "tickfont": {"color": MUTED}},
        "xaxis": axes[0], "yaxis": axes[1],
    }
    if shared_scale:
        del trace["colorscale"], trace["colorbar"]
        trace["coloraxis"] = "coloraxis"
    if log_color:
        with np.errstate(divide="ignore", invalid="ignore"):
            logged = np.where(z > 0, np.log10(z), np.nan)
        trace["z"] = [numbers(row) for row in logged]
        trace["customdata"] = [numbers(row) for row in z]
        finite = logged[np.isfinite(logged)]
        if finite.size and not shared_scale:
            ticks = list(range(int(np.floor(finite.min())), int(np.ceil(finite.max())) + 1))
            trace["colorbar"].update(tickmode="array", tickvals=ticks, ticktext=[f"{10.0 ** t:g}" for t in ticks])
            trace.update(zmin=0.0, zmax=float(np.log10(zmax)) if zmax else float(finite.max()))
        trace["hovertemplate"] = hover or "%{customdata:.4g}<extra></extra>"
    else:
        trace["z"] = [numbers(row) for row in z]
        if zmin is not None:
            trace["zmin"] = float(zmin)
        if zmax is not None:
            trace["zmax"] = float(zmax)
        if hover is not None:
            trace["hovertemplate"] = hover
    return trace


def panels(count: int, *, gap: float = 0.07) -> List[Tuple[str, str, Tuple[float, float]]]:
    """``count`` axes side by side: for each, the names of its x and y axes as a trace refers to them (``"x2"``, ``"y2"``) and the part of
    the width it takes. Use :func:`panel_layout` to put them in a layout."""
    width = (1.0 - gap * (count - 1)) / count
    out = []
    for index in range(count):
        suffix = "" if index == 0 else str(index + 1)
        start = index * (width + gap)
        out.append((f"x{suffix}", f"y{suffix}", (start, start + width)))
    return out


def panel_layout(base: Dict[str, Any], cells: List[Tuple[str, str, Tuple[float, float]]], x_axes: List[Dict[str, Any]], y_axes: List[Dict[str, Any]],
                 titles: Sequence[str]) -> Dict[str, Any]:
    """Put the axes of :func:`panels` in the layout ``base``: one x and one y axis per panel, and its title in bold above it (what follows a
    ``<br>`` in a title is written under it, in grey: give the layout a larger ``title_gap``)."""
    annotations = list(base.get("annotations", []))
    for (x_name, y_name, domain), x_axis, y_axis, title in zip(cells, x_axes, y_axes, titles):
        base[x_name.replace("x", "xaxis")] = dict(x_axis, domain=list(domain), anchor=y_name)
        base[y_name.replace("y", "yaxis")] = dict(y_axis, anchor=x_name)
        if title:
            head, _, rest = str(title).partition("<br>")
            text = f"<b>{head}</b>" + (f"<br><span style='color:{MUTED}'>{rest}</span>" if rest else "")
            annotations.append({"text": text, "align": "left", "xref": "paper", "yref": "paper", "x": domain[0], "y": 1.0, "xanchor": "left", "yanchor": "bottom",
                                "showarrow": False, "font": {"size": 13.5, "color": INK}})
    base["annotations"] = annotations
    return base


def figure(traces: List[Dict[str, Any]], figure_layout: Dict[str, Any], *, legend: str = "auto") -> Figure:
    """A figure of the report. ``legend``: ``"auto"`` (inside the axes where it covers nothing, else under them), ``"below"`` or ``"none"``."""
    if legend not in ("auto", "below", "none"):
        raise ValueError(f"legend must be 'auto', 'below' or 'none', not {legend!r}")
    named = sum(1 for trace in traces if trace.get("showlegend", True) and trace.get("type") != "heatmap")
    if legend == "none" or named < 2:
        figure_layout = dict(figure_layout, showlegend=False)
        legend = "none"
    return {"data": traces, "layout": figure_layout, "legend": legend}


def validate(fig: Figure) -> None:
    """Raise ``ValueError`` when Plotly does not know a property of ``fig`` (a typo in a trace or in the layout)."""
    import plotly.graph_objects as go
    go.Figure(data=fig["data"], layout=fig["layout"])


SCALE = [list(stop) for stop in _SCALE_STOPS]


def color_axis(title: str, *, low: float = 0.0, high: float = 1.0, log_color: bool = False) -> Dict[str, Any]:
    """The colour scale several maps of one figure share (``layout["coloraxis"]``; the maps are made with ``shared_scale=True``). ``log_color``:
    the maps hold log10 of their values, ``low`` and ``high`` are VALUES and the colour bar is labelled with values."""
    bar: Dict[str, Any] = {"title": {"text": title, "side": "right", "font": {"color": MUTED}}, "outlinewidth": 0, "thickness": 14, "tickfont": {"color": MUTED}}
    out: Dict[str, Any] = {"colorscale": SCALE, "colorbar": bar}
    if log_color:
        low_log, high_log = float(np.log10(max(low, 1e-12))), float(np.log10(max(high, 1e-12)))
        ticks = list(range(int(np.floor(low_log)), int(np.ceil(high_log)) + 1))
        bar.update(tickmode="array", tickvals=ticks, ticktext=[f"{10.0 ** t:g}" for t in ticks])
        out.update(cmin=low_log, cmax=high_log)
    else:
        out.update(cmin=float(low), cmax=float(high))
    return out


def band(x, low, high, color: str, *, axes: Tuple[str, str] = ("x", "y"), group: Optional[str] = None, opacity: float = 0.2) -> List[Dict[str, Any]]:
    """The area between two curves (a confidence band), in the colour of its curve, without a legend entry: two traces."""
    x_values, low_values, high_values = (np.asarray(a, dtype=np.float64).ravel() for a in (x, low, high))
    keep = np.isfinite(x_values) & np.isfinite(low_values) & np.isfinite(high_values)
    red, green, blue = (int(color.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4))
    base = {"type": "scatter", "mode": "lines", "x": numbers(x_values[keep]), "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False, "xaxis": axes[0], "yaxis": axes[1]}
    if group is not None:
        base["legendgroup"] = group
    return [dict(base, y=numbers(low_values[keep])), dict(base, y=numbers(high_values[keep]), fill="tonexty", fillcolor=f"rgba({red},{green},{blue},{opacity})")]


def bars(x, y, color, *, name: str = "", text: Optional[Sequence[str]] = None, width: Optional[float] = None, err: Optional[Sequence[float]] = None,
         axes: Tuple[str, str] = ("x", "y"), hover: Optional[str] = None, in_legend: bool = True, opacity: float = 1.0) -> Dict[str, Any]:
    """Bars. ``x``: numbers or names; ``color``: one colour or one per bar; ``text``: what is written above each bar; ``err``: an error bar."""
    trace: Dict[str, Any] = {"type": "bar", "x": list(x), "y": numbers(y), "name": name, "marker": {"color": color, "line": {"color": SURFACE, "width": 1}, "opacity": opacity},
                             "showlegend": bool(in_legend and name), "xaxis": axes[0], "yaxis": axes[1]}
    if text is not None:
        trace.update(text=list(text), textposition="outside", textfont={"color": INK, "size": 11.5}, cliponaxis=False)
    if width is not None:
        trace["width"] = float(width)
    if err is not None:
        trace["error_y"] = {"type": "data", "array": numbers(err), "color": INK, "thickness": 1.1, "width": 3}
    if hover is not None:
        trace["hovertemplate"] = hover
    return trace


def camera_map(x, y, values, *, color_title: str = "", size: float = 9.0, vmax: Optional[float] = None, axes: Tuple[str, str] = ("x", "y"), name: str = "",
               hover: str = "patch %{pointNumber}<br><b>%{marker.color:.4g}</b><extra></extra>", show_scale: bool = True) -> Dict[str, Any]:
    """One dot per patch of the camera at its position, coloured by ``values`` (one hue, light to dark)."""
    marker: Dict[str, Any] = {"color": numbers(values), "size": size, "colorscale": SCALE, "cmin": 0.0, "cmax": float(vmax if vmax is not None else max(np.nanmax(values), 1e-9)),
                              "showscale": bool(show_scale), "line": {"width": 0}}
    if show_scale:
        marker["colorbar"] = {"title": {"text": color_title, "side": "right", "font": {"color": MUTED}}, "outlinewidth": 0, "thickness": 14, "tickfont": {"color": MUTED}}
    return {"type": "scatter", "mode": "markers", "x": numbers(x), "y": numbers(y), "marker": marker, "name": name, "showlegend": False, "hovertemplate": hover,
            "xaxis": axes[0], "yaxis": axes[1]}


def note(text: str, x: float, y: float, *, axes: Tuple[str, str] = ("x", "y"), arrow: bool = False, shift: Tuple[float, float] = (0.0, 0.0), anchor: str = "left",
         color: str = INK, size: float = 12.0, paper: bool = False) -> Dict[str, Any]:
    """A line of text in a figure (``layout["annotations"]``), at a point of the data or, with ``paper``, at a fraction of the axes. ``arrow``: an
    arrow from the text, ``shift`` pixels away, to the point. On a logarithmic axis give log10 of the value (Plotly's rule for annotations)."""
    out: Dict[str, Any] = {"text": text, "x": x, "y": y, "xref": f"{axes[0]} domain" if paper else axes[0], "yref": f"{axes[1]} domain" if paper else axes[1],
                           "showarrow": bool(arrow), "xanchor": anchor, "font": {"size": size, "color": color}, "align": "left"}
    if arrow:
        out.update(ax=shift[0], ay=-shift[1], arrowhead=2, arrowwidth=1, arrowcolor=MUTED)
    else:
        out.update(xshift=shift[0], yshift=shift[1])
    return out


def iso(seconds, epoch) -> List[str]:
    """Seconds since ``epoch`` (a ``datetime``) as the ISO strings Plotly reads on a date axis."""
    import datetime as dt
    return [(epoch + dt.timedelta(seconds=float(value))).strftime("%Y-%m-%dT%H:%M:%S") for value in np.asarray(seconds, dtype=np.float64).ravel()]
