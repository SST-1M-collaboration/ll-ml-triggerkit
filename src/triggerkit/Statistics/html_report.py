"""The statistics report as one HTML page of interactive Plotly figures.

``HtmlReport`` collects the figures of ``triggerkit.Statistics.figures`` under section titles and writes:

* ``report.html``: ONE file that holds everything (plotly.js included), to open in a browser or to send to someone;
* ``figures/<name>.html``: every figure alone on a page that fills the window, to put in a slide with an ``<iframe>``; they share
  ``figures/plotly.min.js``;
* optionally ``report.pdf``: the page printed by a headless Chromium (:func:`print_pdf`), figures frozen as they first appear;
* optionally ``figures/<name>.svg``: every figure as a vector image, drawn by the same headless Chromium (:func:`export_svg`), for a slide
  or a paper. No PNG is written: the SVG is the image of a figure.

In a figure: a click on a legend entry hides or shows its curve, a double click keeps only that curve, the wheel or a drag zooms, a double
click on the axes resets the view, and the camera button saves the figure as SVG.

The page of one figure takes two words in its address, to choose the curves it STARTS with (they stay in the legend, a click brings them
back): ``figures/<name>.html?hide=HexCNN,TDSCAN-max`` hides the curves whose name holds one of these words, ``?show=PATCH7,TDSCAN`` shows
only those. One figure file then serves several slides.

The legend of a figure made with ``legend="auto"`` is placed in the browser, once the figure is drawn and its real size is known: at the
first of eight places inside the axes (corners, then middles of the sides) where its box covers no point of a curve, no error bar and no
reference line; under the axes when there is no such place. It is found again when the size of the figure changes (a window resized, a slide of a deck that is shown).
"""

import html
import json
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import figures

PLOTLY_CONFIG = {"responsive": True, "displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                 "toImageButtonOptions": {"format": "svg"}}

# Shared by the report page and by the pages of one figure. tkDraw(element): draw the figure whose JSON is in the <script> the element
# names, then place its legend.
_SCRIPT = r"""
function tkPlaceLegend(gd) {
  var fl = gd._fullLayout, mode = gd.getAttribute("data-legend");
  if (!fl || !fl.showlegend || !fl.legend || mode === "none" || gd._tkBusy) return Promise.resolve();
  var lw = fl.legend._width, lh = fl.legend._height, size = fl._size;
  // a figure that is hidden or not laid out yet (a slide that is not shown) has no size: the resize that shows it runs this again
  if (!lw || !lh || !size || size.w < 60 || size.h < 40) return Promise.resolve();
  var fit = gd.getAttribute("data-fit") === "window", extra = lh + 12, k;
  if (gd._tkBottom === undefined) {                 // the figure alone, before any legend was put under it
    gd._tkBottom = size.b; gd._tkHeight = fl.height; gd._tkBg = (gd.layout.legend || {}).bgcolor || "rgba(251,251,248,0.9)";
  }
  // W, H: the axes as they are when the legend is NOT under them (alone on a page, a legend under the axes has shrunk them)
  var W = size.w, H = size.h + (gd._tkBelow && fit ? gd._tkExtra : 0), ky = H / size.h;
  var update = null, pad = 8;
  if (mode === "auto" && fl.xaxis && fl.yaxis && lw + 2 * pad <= W && lh + 2 * pad <= H) {
    var xa = fl.xaxis, ya = fl.yaxis, pts = [];
    (gd.calcdata || []).forEach(function (cd) {
      var tr = cd[0] && cd[0].trace, prev = null;
      if (!tr || tr.visible !== true || tr.type !== "scatter" || tr.xaxis !== "x" || tr.yaxis !== "y") return;
      cd.forEach(function (p) {
        var q = [xa.c2p(p.x), ya.c2p(p.y) * ky];
        if (p.x == null || p.y == null || !isFinite(q[0]) || !isFinite(q[1])) { prev = null; return; }
        if (prev && tr.mode.indexOf("lines") >= 0) for (k = 1; k < 8; k++) pts.push([prev[0] + (q[0] - prev[0]) * k / 8, prev[1] + (q[1] - prev[1]) * k / 8]);
        pts.push(q);
        if (p.yh != null && isFinite(ya.c2p(p.yh))) pts.push([q[0], ya.c2p(p.yh) * ky]);
        if (p.ys != null && isFinite(ya.c2p(p.ys))) pts.push([q[0], ya.c2p(p.ys) * ky]);
        prev = q;
      });
    });
    (fl.shapes || []).forEach(function (s) {
      if (s.type !== "line") return;
      if (s.xref === "x" && s.x0 === s.x1) { var px = xa.d2p ? xa.d2p(s.x0) : xa.c2p(s.x0); for (k = 0; k <= 60; k++) pts.push([px, H * k / 60]); }
      if (s.yref === "y" && s.y0 === s.y1) { var py = (ya.d2p ? ya.d2p(s.y0) : ya.c2p(s.y0)) * ky; for (k = 0; k <= 60; k++) pts.push([W * k / 60, py]); }
    });
    var air = 6;
    var spots = [[pad, pad], [W - lw - pad, pad], [W - lw - pad, H - lh - pad], [pad, H - lh - pad], [W - lw - pad, (H - lh) / 2], [pad, (H - lh) / 2],
                 [(W - lw) / 2, pad], [(W - lw) / 2, H - lh - pad]];
    for (k = 0; k < spots.length && !update; k++) {
      var sx = spots[k][0], sy = spots[k][1];
      var covered = pts.some(function (p) { return p[0] > sx - air && p[0] < sx + lw + air && p[1] > sy - air && p[1] < sy + lh + air; });
      if (covered) continue;
      // anchored on the side it sits on: when the figure is resized the legend stays against that side
      var right = sx + lw / 2 > W / 2, low = sy + lh / 2 > H / 2;
      update = {"legend.x": (right ? sx + lw : sx) / W, "legend.xanchor": right ? "right" : "left",
                "legend.y": 1 - (low ? sy + lh : sy) / H, "legend.yanchor": low ? "bottom" : "top", "legend.bgcolor": gd._tkBg};
    }
  }
  var drop = 0, target = H;
  if (update) {
    if (gd._tkBelow) {                              // it was under the axes (drawn in a smaller frame): give the room back
      update["margin.b"] = gd._tkBottom;
      if (!fit) { update.height = gd._tkHeight; gd.style.height = update.height + "px"; }
    }
    gd._tkBelow = false;
  } else {
    // under the axes: `drop` pixels below them (the room their ticks and title take), in a bottom margin made taller by the height of the
    // legend. On the report page the figure grows by as much and the axes keep their size; alone on a page that fills the window the
    // figure cannot grow, so the axes shrink. (Left to itself Plotly pins a legend that does not fit to the bottom edge, over the axis title.)
    drop = gd._tkBottom + 6;
    update = {"legend.x": 0, "legend.xanchor": "left", "legend.yanchor": "top", "legend.bgcolor": "rgba(0,0,0,0)", "margin.b": gd._tkBottom + extra};
    if (!fit) {
      update.height = gd._tkHeight + extra;
      gd.style.height = update.height + "px";       // the element grows with its figure: the next section of the page stays under it
    } else {
      target = Math.max(H - extra, 40);
    }
    update["legend.y"] = -drop / target;
    gd._tkBelow = true; gd._tkExtra = extra;
  }
  gd._tkBusy = true;
  // legend.y is a fraction of the height of the axes: put the legend back `drop` pixels under them until that height no longer moves
  var settle = function (height, passes) {
    var now = gd._fullLayout._size;
    if (!drop || !now || passes <= 0 || Math.abs(now.h - height) <= 1) return;
    return Plotly.relayout(gd, {"legend.y": -drop / now.h}).then(function () { return settle(now.h, passes - 1); });
  };
  return Plotly.relayout(gd, update).then(function () { return settle(target, 5); }).then(function () { gd._tkBusy = false; });
}
function tkDraw(gd) {
  if (gd._tkDrawn) return gd._tkDrawn;
  var source = document.getElementById(gd.getAttribute("data-figure")).textContent;
  var fit = gd.getAttribute("data-fit") === "window", height = gd.style.height;
  var config = Object.assign({}, TK_CONFIG);
  config.toImageButtonOptions = {format: "svg", filename: gd.getAttribute("data-name")};
  // "?hide=HexCNN,TDSCAN-max": the curves whose name holds one of these words start hidden (still in the legend: a click shows them);
  // "?show=PATCH7,TDSCAN": only those start shown. Upper and lower case are the same.
  var query = new URLSearchParams(location.search);
  var words = function (key) { return (query.get(key) || "").toLowerCase().split(",").filter(function (w) { return w.length; }); };
  var hide = words("hide"), show = words("show");
  var render = function () {
    var fig = JSON.parse(source);
    if (fit) delete fig.layout.height;
    if (hide.length || show.length) fig.data.forEach(function (trace) {
      var name = (trace.name || "").toLowerCase(), has = function (w) { return name.indexOf(w) >= 0; };
      if (!name || trace.type === "heatmap") return;
      if (hide.some(has) || (show.length && !show.some(has))) trace.visible = "legendonly";
    });
    ["_tkBottom", "_tkHeight", "_tkBelow", "_tkExtra", "_tkBg"].forEach(function (key) { delete gd[key]; });
    gd.style.height = height;                       // a legend under the figure had made the element taller
    return Plotly.newPlot(gd, fig.data, fig.layout, config).then(function () { return tkPlaceLegend(gd); });
  };
  // A figure that has no size yet (the slide of a deck that is not shown) is NOT drawn: Plotly would measure every text as 0 pixel wide,
  // keep these measures, and later cut the names of the legend to one letter. It is drawn when it gets a size, and drawn again from the
  // start whenever that size changes (a window resized), so that the legend is placed for the size the reader sees.
  var visible = function () { return gd.clientWidth >= 60 && gd.clientHeight >= 40; };
  gd._tkDrawn = visible() ? render() : Promise.resolve();
  // The size is looked at every 0.4 s (a timer runs in every browser and in the headless Chromium that prints the report, where the
  // events of a resize do not always come). On the report page only the width counts: a legend under a figure changes its height.
  var last = visible() ? [gd.clientWidth, fit ? gd.clientHeight : 0] : [0, 0];
  setInterval(function () {
    var now = [gd.clientWidth, fit ? gd.clientHeight : 0];
    if (gd._tkBusy || !visible() || (Math.abs(now[0] - last[0]) < 3 && Math.abs(now[1] - last[1]) < 3)) return;
    last = now;
    gd._tkDrawn = gd._tkDrawn.then(render);
  }, 400);
  return gd._tkDrawn;
}
"""

_STYLE = f"""
  :root {{ --surface: {figures.SURFACE}; --ink: {figures.INK}; --muted: {figures.MUTED}; --axis: {figures.AXIS}; --grid: {figures.GRID}; }}
  html, body {{ margin: 0; background: var(--surface); color: var(--ink); font-family: {figures.FONT}; }}
"""

_REPORT_STYLE = _STYLE + """
  body { font-size: 15px; line-height: 1.5; }
  main { max-width: 1180px; margin: 0 auto; padding: 28px 22px 60px; }
  h1 { font-size: 26px; margin: 0 0 6px; }
  h2 { font-size: 20px; margin: 44px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--axis); }
  h3 { font-size: 15px; margin: 26px 0 0; color: var(--muted); font-weight: 600; }
  p.meta, li, td { color: var(--ink); }
  .meta { margin: 2px 0; color: var(--muted); }
  code { font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 12.5px; background: #f1f0ea; padding: 1px 4px; border-radius: 3px; overflow-wrap: anywhere; }
  ol.configs > li { margin: 10px 0; overflow-wrap: anywhere; }       /* a long file name wraps instead of leaving the page */
  ol.configs ul { margin: 4px 0 0; padding-left: 20px; color: var(--muted); font-size: 13.5px; }
  nav ol { columns: 2; column-gap: 40px; padding-left: 22px; font-size: 13.5px; }
  nav a { color: var(--ink); text-decoration: none; }
  nav a:hover { text-decoration: underline; }
  .figure { margin: 4px 0 0; }
  .text { margin: 6px 0 0; max-width: 1000px; }
  .text p { margin: 3px 0; }
  .text p.head { font-weight: 600; margin-top: 10px; }
  .text pre { font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 12.5px; background: #f1f0ea; padding: 8px 10px; border-radius: 3px; overflow-x: auto; }
  .plot { width: 100%; min-height: 300px; }
  .text table { border-collapse: collapse; font-size: 13px; margin: 8px 0; }
  .text th, .text td { border-bottom: 1px solid var(--axis); padding: 4px 10px; text-align: left; vertical-align: top; }
  .text th { color: var(--muted); font-weight: 600; }
  .hint { color: var(--muted); font-size: 12.5px; margin: 8px 0 0; }
  a.alone { font-size: 12px; color: var(--muted); margin-left: 8px; font-weight: 400; }
  @media print {
    @page { size: A4 landscape; margin: 10mm; }
    main { max-width: none; padding: 0; }
    section.figure-section { break-inside: avoid; break-after: page; }
    section.figure-section:last-of-type { break-after: auto; }
    section.figure-section > h3 { display: none; }                         /* the figure carries its own title */
    h2 { font-size: 15px; margin: 0 0 6px; padding-bottom: 3px; break-after: avoid; }     /* a section title and a tall figure on one page */
    nav, .hint, a.alone, .modebar-container { display: none !important; }
  }
"""

_FIGURE_STYLE = _STYLE + """
  html, body { height: 100%; }
  .plot { width: 100%; height: 100%; }
"""


def _plain(value: Any) -> Any:
    """``value`` with only what JSON holds: numpy numbers and arrays become Python numbers and lists, a number that is not finite becomes ``None``."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _json_script(element_id: str, payload: Any) -> str:
    """``payload`` as JSON in a ``<script>`` that the browser does not run ('<' escaped, so that no text of a figure can close the tag)."""
    text = json.dumps(_plain(payload), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f'<script type="application/json" id="{element_id}">{text}</script>'


def _initial_legend(fig: figures.Figure) -> Dict[str, Any]:
    """The figure as it is first drawn: the legend inside the axes, where it cannot change their size (it is placed once that size is known)."""
    layout = dict(fig["layout"])
    legend = dict(layout.get("legend", {}))
    if fig["legend"] == "auto":
        legend.update(x=0.99, y=0.99, xanchor="right", yanchor="top")
    elif fig["legend"] == "below":
        legend.update(x=0.01, y=0.99, xanchor="left", yanchor="top")        # inside at first: the margins are then those of the axes alone
    layout["legend"] = legend
    return {"data": fig["data"], "layout": layout}


class HtmlReport:
    """The content of a report: lines of facts under the title, the chains compared, figures and blocks of text under section titles, what was
    skipped."""

    def __init__(self, title: str):
        self.title = title
        self.facts: List[Tuple[str, str]] = []                                   # (name, value) under the title
        self.chains: List[Tuple[str, str, List[Tuple[str, str]]]] = []           # (label, where it comes from, [(stage, detail)])
        self.sections: List[Tuple[str, str, str, Optional[figures.Figure]]] = []  # (group, title, file name without extension, figure; None: a block of text)
        self.texts: Dict[str, str] = {}                                          # name of a block of text -> its HTML
        self.skipped: List[str] = []

    def add_figure(self, group: str, title: str, name: str, fig: figures.Figure) -> None:
        """Add ``fig`` under ``title``, in the part ``group`` of the report. ``name``: the file name of its own page, without extension."""
        if any(existing == name for _g, _t, existing, _f in self.sections):
            raise ValueError(f"two figures of the report are named {name!r}")
        figures.validate(fig)
        self.sections.append((group, title, name, fig))

    def add_text(self, group: str, title: str, name: str, body: str) -> None:
        """Add a block of text (``body``: HTML, already escaped) under ``title``, in the part ``group`` of the report."""
        if any(existing == name for _g, _t, existing, _f in self.sections):
            raise ValueError(f"two blocks of the report are named {name!r}")
        self.sections.append((group, title, name, None))
        self.texts[name] = body

    def figure_names(self) -> List[str]:
        return [name for _group, _title, name, fig in self.sections if fig is not None]

    # ------------------------------------------------------------------ writing
    def write(self, output_dir: str, html_name: str = "report.html", figures_dir: str = "figures") -> str:
        """Write the report page and one page per figure under ``output_dir``; returns the path of the report page."""
        import plotly.offline

        plotly_js = plotly.offline.get_plotlyjs()
        os.makedirs(os.path.join(output_dir, figures_dir), exist_ok=True)
        with open(os.path.join(output_dir, figures_dir, "plotly.min.js"), "w", encoding="utf-8") as handle:
            handle.write(plotly_js)
        for _group, title, name, fig in self.sections:
            if fig is None:
                continue
            with open(os.path.join(output_dir, figures_dir, f"{name}.html"), "w", encoding="utf-8") as handle:
                handle.write(self._figure_page(title, name, fig))
        path = os.path.join(output_dir, html_name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self._report_page(plotly_js, figures_dir))
        return path

    def _figure_page(self, title: str, name: str, fig: figures.Figure) -> str:
        return (
            "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{_FIGURE_STYLE}</style>\n</head>\n<body>\n"
            f"<div class=\"plot\" id=\"plot\" data-figure=\"figure-data\" data-legend=\"{fig['legend']}\" data-fit=\"window\" data-name=\"{html.escape(name)}\"></div>\n"
            f"{_json_script('figure-data', _initial_legend(fig))}\n"
            "<script src=\"plotly.min.js\"></script>\n"
            f"<script>var TK_CONFIG = {json.dumps(PLOTLY_CONFIG)};{_SCRIPT}\ntkDraw(document.getElementById(\"plot\"));</script>\n"
            "</body>\n</html>\n")

    def _report_page(self, plotly_js: str, figures_dir: str) -> str:
        parts: List[str] = [
            "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(self.title)}</title>\n<style>{_REPORT_STYLE}</style>\n</head>\n<body>\n<main>\n",
            f"<h1>{html.escape(self.title)}</h1>\n"]
        for name, value in self.facts:
            parts.append(f"<p class=\"meta\">{html.escape(name)}: <code>{html.escape(value)}</code></p>\n")
        parts.append("<p class=\"hint\">In a figure: click a legend entry to hide or show its curve, double-click it to keep only that curve; "
                     "wheel or drag to zoom, double-click the axes to reset; the camera saves the figure as SVG.</p>\n")

        groups: List[str] = []
        for group, _title, _name, _fig in self.sections:
            if group not in groups:
                groups.append(group)

        parts.append("<nav>\n<h2>Contents</h2>\n<ol>\n" + ("<li><a href=\"#chains\">Configurations</a></li>\n" if self.chains else ""))
        for group in groups:
            parts.append(f"<li>{html.escape(group)}<ol>\n")
            for section_group, title, name, _fig in self.sections:
                if section_group == group:
                    parts.append(f"<li><a href=\"#{html.escape(name)}\">{html.escape(title)}</a></li>\n")
            parts.append("</ol></li>\n")
        if self.skipped:
            parts.append("<li><a href=\"#skipped\">Skipped items</a></li>\n")
        parts.append("</ol>\n</nav>\n")

        if self.chains:
            parts.append("<h2 id=\"chains\">Configurations</h2>\n<ol class=\"configs\">\n")
            for label, origin, stages in self.chains:
                parts.append(f"<li><b>{html.escape(label)}</b> &mdash; {html.escape(origin)}\n<ul>\n")
                for index, (stage, detail) in enumerate(stages, start=1):
                    parts.append(f"<li>Stage {index} &mdash; <code>{html.escape(stage)}</code>: {html.escape(detail)}</li>\n")
                parts.append("</ul>\n</li>\n")
            parts.append("</ol>\n")

        for group in groups:
            parts.append(f"<h2>{html.escape(group)}</h2>\n")
            for index, (section_group, title, name, fig) in enumerate(self.sections):
                if section_group != group:
                    continue
                if fig is None:
                    parts.append(f"<section class=\"text-section\" id=\"{html.escape(name)}\">\n<h3>{html.escape(title)}</h3>\n"
                                 f"<div class=\"text\">{self.texts[name]}</div>\n</section>\n")
                    continue
                parts.append(
                    f"<section class=\"figure-section\" id=\"{html.escape(name)}\">\n"
                    f"<h3>{html.escape(title)}<a class=\"alone\" href=\"{html.escape(figures_dir)}/{html.escape(name)}.html\">open alone</a></h3>\n"
                    f"<div class=\"figure\"><div class=\"plot\" data-figure=\"figure-{index}\" data-legend=\"{fig['legend']}\" data-name=\"{html.escape(name)}\" "
                    f"style=\"height:{int(fig['layout'].get('height', 540))}px\"></div></div>\n"
                    f"{_json_script(f'figure-{index}', _initial_legend(fig))}\n</section>\n")

        if self.skipped:
            parts.append("<h2 id=\"skipped\">Skipped items</h2>\n<ul>\n")
            for item in self.skipped:
                parts.append(f"<li>{html.escape(item)}</li>\n")
            parts.append("</ul>\n")

        # A figure is drawn when it comes near the window (fifty figures drawn at once freeze the page for seconds); all of them at once
        # when the page is opened with "?print" or printed.
        parts.append(
            "</main>\n<script>" + plotly_js + "</script>\n"
            f"<script>var TK_CONFIG = {json.dumps(PLOTLY_CONFIG)};{_SCRIPT}\n"
            "(function () {\n"
            "  var plots = Array.prototype.slice.call(document.querySelectorAll('.plot'));\n"
            "  var all = function () { return Promise.all(plots.map(tkDraw)); };\n"
            "  if (/[?&]svg\\b/.test(location.search)) {\n"
            "    all().then(function () {\n"
            "      return Promise.all(plots.map(function (plot) {\n"
            "        return Plotly.toImage(plot, {format: 'svg', width: plot.clientWidth, height: plot._fullLayout.height}).then(function (url) {\n"
            "          var out = document.createElement('pre');\n"
            "          out.className = 'tk-svg'; out.setAttribute('data-name', plot.getAttribute('data-name'));\n"
            "          out.textContent = decodeURIComponent(url.slice(url.indexOf(',') + 1));\n"
            "          document.body.appendChild(out);\n"
            "        });\n"
            "      }));\n"
            "    }).then(function () { document.body.setAttribute('data-svg', 'done'); });\n"
            "    return;\n"
            "  }\n"
            "  if (/[?&]print\\b/.test(location.search) || !('IntersectionObserver' in window)) { all(); return; }\n"
            "  var seen = new IntersectionObserver(function (entries) {\n"
            "    entries.forEach(function (entry) { if (entry.isIntersecting) { tkDraw(entry.target); seen.unobserve(entry.target); } });\n"
            "  }, {rootMargin: '600px 0px'});\n"
            "  plots.forEach(function (plot) { seen.observe(plot); });\n"
            "  window.addEventListener('beforeprint', all);\n"
            "})();\n</script>\n</body>\n</html>\n")
        return "".join(parts)


def find_chromium() -> Optional[str]:
    """The Chromium or Chrome of this machine, or None."""
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        path = shutil.which(name)
        if path:
            return path
    return None


def print_pdf(html_path: str, pdf_path: str, timeout_s: float = 300.0) -> bool:
    """Print the report page to ``pdf_path`` with a headless Chromium: every figure drawn, as it first appears. False (and a line printed)
    when there is no Chromium or when it fails; the HTML report does not depend on it.

    A Chromium installed as a snap only reads and writes under the home folder.
    """
    browser = find_chromium()
    if browser is None:
        print("[report] no Chromium or Chrome on this machine: report.pdf not written (the HTML report is complete)")
        return False
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    command = [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--no-pdf-header-footer", "--window-size=1280,900",
               "--virtual-time-budget=120000", f"--print-to-pdf={pdf_path}", "file://" + os.path.abspath(html_path) + "?print"]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"[report] Chromium could not print the report ({error!r}): report.pdf not written")
        return False
    if not os.path.exists(pdf_path):
        print("[report] Chromium wrote no PDF (a snap Chromium only writes under the home folder): report.pdf not written")
        return False
    return True


def export_svg(html_path: str, figures_dir: str, timeout_s: float = 300.0) -> int:
    """Write every figure of the report page as ``<figures_dir>/<name>.svg`` and return how many were written (0, and a line printed, when
    there is no Chromium or when it fails). The figures are drawn by a headless Chromium, exactly as the page shows them when it opens
    (legend placed, nothing hidden): the page opened with ``?svg`` leaves the SVG of each figure in its document, which is read back.
    """
    browser = find_chromium()
    if browser is None:
        print("[report] no Chromium or Chrome on this machine: no SVG written (the camera button of a figure saves its SVG)")
        return 0
    command = [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--window-size=1280,900", "--virtual-time-budget=180000",
               "--dump-dom", "file://" + os.path.abspath(html_path) + "?svg"]
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"[report] Chromium could not draw the figures ({error!r}): no SVG written")
        return 0
    document = done.stdout.decode("utf-8", errors="replace")
    written = 0
    for name, text in re.findall(r'<pre class="tk-svg" data-name="([^"]*)">(.*?)</pre>', document, flags=re.S):
        with open(os.path.join(figures_dir, f"{html.unescape(name)}.svg"), "w", encoding="utf-8") as handle:
            handle.write(html.unescape(text))
        written += 1
    if written == 0:
        print("[report] Chromium returned no figure (a snap Chromium only reads under the home folder): no SVG written")
    return written
