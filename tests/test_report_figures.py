"""The Plotly figures of the statistics report and the HTML page that holds them (no statistics file needed)."""
import json
import re

import numpy as np
import pytest

from triggerkit.Statistics import figures, html_report
from triggerkit.Statistics.report import _thin


def _curves(count=3):
    x = np.geomspace(20, 300, 12)
    return [figures.curve(x, np.linspace(0.1, 1.0, 12) / (k + 1), f"chain {k}", figures.PALETTE[k], err=(np.full(12, 0.01), np.full(12, 0.02))) for k in range(count)]


def test_a_curve_drops_the_points_that_are_not_finite_and_keeps_its_error_bars_aligned():
    trace = figures.curve([1.0, 2.0, np.nan, 4.0], [0.1, np.inf, 0.3, 0.4], "c", "#257DE0", err=([0.01, 0.02, 0.03, np.nan], [0.05, 0.06, 0.07, 0.08]),
                          custom=[["a"], ["b"], ["c"], ["d"]])
    assert trace["x"] == [1.0, 4.0] and trace["y"] == [0.1, 0.4]
    assert trace["error_y"]["arrayminus"] == [0.01, 0.0] and trace["error_y"]["array"] == [0.05, 0.08]        # a missing error is drawn as no bar
    assert trace["customdata"] == [["a"], ["d"]]


def test_logarithmic_axes_have_plain_tick_labels():
    short = figures.axis("n_pe", log=True, limits=(20, 350))
    assert short["type"] == "log" and short["ticktext"] == ["20", "30", "50", "70", "100", "200", "300"]
    assert short["range"] == pytest.approx([np.log10(20), np.log10(350)])                # Plotly takes the limits of a logarithmic axis as log10
    rate = figures.axis("rate", log=True, rate=True, limits=(1e3, 2e6))
    assert rate["ticktext"][:4] == ["1 kHz", "10 kHz", "100 kHz", "1 MHz"]
    wide = figures.axis("E", log=True, limits=(0.1, 800))
    assert wide["ticktext"] == ["0.1", "1", "10", "100", "1000"]


def test_a_figure_with_one_named_curve_has_no_legend():
    layout = figures.layout("t", x=figures.axis("x"), y=figures.axis("y"))
    assert figures.figure(_curves(1), layout)["legend"] == "none"
    assert figures.figure(_curves(3), layout)["legend"] == "auto"
    with pytest.raises(ValueError, match="legend must be"):
        figures.figure(_curves(3), layout, legend="right")


def test_the_heat_map_gives_plotly_the_edges_of_its_cells():
    cells = figures.heatmap([1.0, 10.0, 100.0], [0.0, 5.0, 10.0, 15.0], np.arange(6.0).reshape(2, 3))
    assert cells["x"] == [1.0, 10.0, 100.0] and cells["y"] == [0.0, 5.0, 10.0, 15.0]       # one more value than cells on each axis
    assert np.array(cells["z"]).shape == (3, 2)                                            # rows of z are the y cells
    logged = figures.heatmap([1.0, 10.0, 100.0], [1.0, 10.0], np.array([[0.0], [100.0]]), log_color=True)
    assert logged["z"] == [[None, 2.0]] and logged["customdata"] == [[0.0, 100.0]]         # an empty cell has no colour; the hover shows the count


def test_plotly_refuses_a_property_it_does_not_know():
    fig = figures.figure(_curves(2), figures.layout("t", x=figures.axis("x"), y=figures.axis("y")))
    figures.validate(fig)
    fig["data"][0]["colour"] = "red"
    with pytest.raises(ValueError):
        figures.validate(fig)


def test_thinning_keeps_both_ends_of_a_long_curve():
    x = np.arange(10_000.0)
    kept, _ = _thin(x, x, 500, keep_ends=50)
    assert kept.size < 700 and np.array_equal(kept[:50], x[:50]) and np.array_equal(kept[-50:], x[-50:])
    assert _thin(x, x, None)[0] is x and _thin(x[:100], x[:100], 500)[0].size == 100


def _page():
    page = html_report.HtmlReport("A <report> & more")
    page.facts.append(("Target NSB rate", "50 kHz"))
    page.chains.append(("chain A", "file a.h5", [("threshold", "2 gt binary")]))
    layout = figures.layout("Efficiency </script> vs n_pe", "200 gammas", x=figures.axis("n_pe", log=True, limits=(20, 350)), y=figures.axis("Efficiency"))
    page.add_figure("Gammas", "Efficiency vs n_pe", "efficiency_npe", figures.figure(_curves(3), layout))
    return page


def test_the_report_is_one_page_and_one_page_per_figure(tmp_path):
    page = _page()
    page.skipped.append("Effective Area: not drawn")
    path = page.write(str(tmp_path))
    text = open(path).read()
    assert path == str(tmp_path / "report.html") and "A &lt;report&gt; &amp; more" in text
    assert "Plotly.newPlot" in text and len(text) > 4_000_000                     # plotly.js is inside: the page needs no other file
    assert "Efficiency vs n_pe" in text and "Skipped items" in text and "chain A" in text
    stored = json.loads(re.search(r'<script type="application/json" id="figure-0">(.*?)</script>', text, re.S).group(1))
    assert [trace["name"] for trace in stored["data"]] == ["chain 0", "chain 1", "chain 2"]
    assert stored["layout"]["title"]["text"] == "<b>Efficiency </script> vs n_pe</b>"          # a title cannot close the tag that holds the figure
    alone = (tmp_path / "figures" / "efficiency_npe.html").read_text()
    assert 'src="plotly.min.js"' in alone and 'data-legend="auto"' in alone and 'data-fit="window"' in alone
    assert (tmp_path / "figures" / "plotly.min.js").stat().st_size > 1_000_000


def test_two_figures_cannot_share_a_name():
    page = _page()
    with pytest.raises(ValueError, match="named 'efficiency_npe'"):
        page.add_figure("Gammas", "again", "efficiency_npe", figures.figure(_curves(3), figures.layout("t")))


def test_without_a_chromium_the_pdf_is_skipped_with_a_message(tmp_path, monkeypatch, capsys):
    path = _page().write(str(tmp_path))
    monkeypatch.setattr(html_report, "find_chromium", lambda: None)
    assert html_report.print_pdf(path, str(tmp_path / "report.pdf")) is False
    assert "no Chromium" in capsys.readouterr().out and not (tmp_path / "report.pdf").exists()


def test_a_block_of_text_goes_in_the_page_but_has_no_page_of_its_own(tmp_path):
    page = _page()
    page.add_text("Notes", "What the fit is", "fit_notes", "<p class=\"line\">noise + physics</p>")
    assert page.figure_names() == ["efficiency_npe"]
    text = open(page.write(str(tmp_path))).read()
    assert "<h3>What the fit is</h3>" in text and "noise + physics" in text and "Configurations" in text
    assert not (tmp_path / "figures" / "fit_notes.html").exists()
    with pytest.raises(ValueError, match="named 'fit_notes'"):
        page.add_text("Notes", "again", "fit_notes", "")


def test_the_helpers_of_the_night_report_make_figures_plotly_accepts():
    x = np.linspace(1.0, 10.0, 20)
    traces = figures.band(x, x * 0.9, x * 1.1, "#2166ac") + [figures.curve(x, x, "curve", "#2166ac", markers=False)]
    assert traces[1]["fill"] == "tonexty" and traces[1]["fillcolor"] == "rgba(33,102,172,0.2)" and not traces[0]["showlegend"]
    bar = figures.bars(["a", "b"], [1.0, 2.0], ["#2166ac", "#d6604d"], text=["1 Hz", "2 Hz"], err=[0.1, 0.2])
    dots = figures.camera_map(x, x, x, color_title="Triggers")
    timed = figures.curve(figures.iso([0.0, 60.0, 120.0], __import__("datetime").datetime(2000, 1, 1)), [1.0, np.nan, 3.0], "rate", "#2166ac", dates=True)
    assert timed["x"] == ["2000-01-01T00:00:00", "2000-01-01T00:01:00", "2000-01-01T00:02:00"] and timed["y"] == [1.0, None, 3.0]      # a hole stays a hole in time
    cells = [figures.heatmap([0.0, 1.0, 2.0], [0.0, 1.0], np.array([[1.0], [10.0]]), log_color=True, shared_scale=True, axes=axes) for axes in (("x", "y"), ("x2", "y2"))]
    assert "colorscale" not in cells[0] and cells[0]["coloraxis"] == "coloraxis"
    layout = figures.layout("t", coloraxis=figures.color_axis("Events", low=1.0, high=100.0, log_color=True), annotations=[figures.note("knee", 2.0, 3.0, arrow=True, shift=(30, 40))])
    assert layout["coloraxis"]["cmax"] == pytest.approx(2.0) and layout["coloraxis"]["colorbar"]["ticktext"] == ["1", "10", "100"]
    for fig in (figures.figure(traces, figures.layout("band")), figures.figure([bar], figures.layout("bars"), legend="none"), figures.figure([dots], figures.layout("map"), legend="none"),
                figures.figure([timed], figures.layout("time"), legend="none"), figures.figure(cells, layout, legend="none")):
        figures.validate(fig)
