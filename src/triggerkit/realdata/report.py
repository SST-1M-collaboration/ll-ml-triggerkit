"""``triggerkit-night-report``: the files of an acquisition -> ``report.html`` (interactive figures), the figures alone and ``report.pdf``.

Usage::

    triggerkit-night-report FILES_OR_FOLDER [FILES_OR_FOLDER ...] --output OUT [--aux AUX_FOLDER] [--jobs N]

* ``--aux``: the folder with ``DigicamSlowControl<n>_<date>_*.fits`` (thresholds set on the camera at each time) and ``DIGICAM<n>_<date>_*.fits`` (camera trigger counter, for the DAQ factor).
  Without the slow control the thresholds are the lowest scores the FPGA fired on, without the camera log the rates are the recorded ones: both are said in the summary.
* ``OUT/cache``: one small ``.npz`` per raw file (the only slow step: about 3 ms per event; a second run reuses it).
* ``OUT/report.html``: the report, one page of interactive Plotly figures (a click on a legend entry hides its curve, the wheel zooms). ``OUT/figures/<name>.html``: each figure
  alone, for a slide; ``OUT/figures/<name>.svg``: each figure as an image; ``OUT/report.pdf``: the page printed. The SVG and the PDF need a Chromium on the machine
  (:mod:`triggerkit.Statistics.html_report`); without one the HTML report is written all the same.

The analysed period is the pair of thresholds, in the slow control, with both patch7 and the TDSCAN firing (see :mod:`triggerkit.realdata.period`). When there is none, the report holds the summary and
the rate / NSB figures only. The files are read and the NSB is estimated with sst1mpipe (a dependency of triggerkit).
"""
import argparse
import datetime as dt
import html
import os

import numpy as np

from triggerkit.FileIO import layout
from triggerkit.realdata import figures, hillas, period, rates, reader
from triggerkit.Statistics.html_report import HtmlReport, export_svg, print_pdf

G_SUMMARY = "Summary"
G_EVOLUTION = "Trigger rate and NSB during the acquisition"
G_FITS = "Noise fit, physics fit and ROC"
G_COMPARE = "patch7 and TDSCAN on the same events"
G_FLAG = "Does event_type 5 mean 'simultaneous'?"
G_PROFILE = "The triggering triplet around the first crossing"
G_SCORES = "The two scores of every event"
G_HILLAS = "The Hillas parameters of r0_dl1 as a judge"
G_EQUAL = "patch7 and TDSCAN on the same events, at equal trigger rate"


def _hms(t):
    return (figures.EPOCH + dt.timedelta(seconds=float(t))).strftime("%H:%M:%S")


def summary_html(info):
    """The summary as HTML: ``info`` is a list of ``(text, bold)``; the lines that are not bold are shown as typed (they hold a table)."""
    out, plain = [], []

    def flush():
        if plain:
            out.append("<pre>" + html.escape("\n".join(plain)) + "</pre>")
            plain.clear()
    for text, bold in info:
        if bold:
            flush()
            out.append(f"<p class=\"head\">{html.escape(text)}</p>")
        elif text:
            plain.append(text)
    flush()
    return "".join(out)


def _add(page, group, blocks):
    for kind, name, title, payload in blocks:
        if kind == "figure":
            page.add_figure(group, title, name, payload)
        else:
            page.add_text(group, title, name, payload)


def run(inputs, output, aux=None, jobs=6, log=print):
    """Does the whole analysis. Returns the path of ``report.html``."""
    paths = reader.list_files(inputs)
    infos = {reader.file_info(p)[:2] for p in paths}
    if len(infos) > 1:
        raise ValueError(f"the files come from several cameras or days {sorted(infos)}: run one camera and one day at a time")
    camera, date = infos.pop()
    sc_path, camlog_path = reader.find_aux(aux, camera, date) if aux else (None, None)
    os.makedirs(os.path.join(output, "figures"), exist_ok=True)
    log(f"{len(paths)} files, camera {camera}, {date}; slow control: {sc_path}; camera log: {camlog_path}")
    caches = reader.process_all(paths, os.path.join(output, "cache"), jobs, log)
    A = period.load(caches, sc_path)
    if not len(A["utc"]):
        raise ValueError("the files hold no event: nothing to report")
    camera_log = reader.read_camera_log(camlog_path) if camlog_path else None
    pair, allpairs = period.operating_pair(A)
    nsb = None
    if len(A["nsb_var"]):
        nsb = np.array([reader.nsb_from_variance(v, A["tel_id"]) for v in A["nsb_var"]])

    page = HtmlReport(f"SST1M{camera} (telescope {A['tel_id']}), {date}: patch7 and TDSCAN, automatic report")
    info = [(f"files {A['files'][0]} .. {A['files'][-1]} ({len(paths)} files, {len(A['utc'])} events, UTC {_hms(A['utc'].min())} - {_hms(A['utc'].max())})", False),
            (f"thresholds from the {A['thresholds_from']}" + ("" if sc_path else "  (NO slow control: constant thresholds guessed from the FPGA decisions)"), False),
            (f"camera log: {'yes' if camera_log else 'NO: rates are the recorded ones, not corrected for the DAQ loss'}", False)]
    if sc_path:
        info.append((f"time alignment: shift of the files {A['shift'].min():+.1f} to {A['shift'].max():+.1f} s, {int(A['mismatch'].sum())} FPGA decisions of {len(A['utc'])} events not reproduced by the thresholds", False))
    info += [("states present: thresholds and which algorithm fires (>= %.0f recorded Hz in the file)" % period.MIN_ACTIVE_HZ, True),
             ("  patch7  TDSCAN   events   span(s)  p7 Hz  TDSCAN Hz  fires", False)]
    for p in allpairs[:8]:
        info.append((f"  {p[0]:6d}  {p[1]:6d}  {p[2]:8d}  {p[3]:8.0f}  {p[4]:6.1f}  {p[5]:8.1f}  {'patch7 ' if p[6] else ''}{'TDSCAN' if p[7] else ''}", False))
    if pair is None:
        info += [("no period with both algorithms on: no comparison, no ROC. Only the rates and the NSB are drawn.", True)]
        top = allpairs[0]
        d0 = dict(c=1.0, thr=dict(p7=top[0], td=top[1]), utc=(float(A["utc"].min()), float(A["utc"].max())))
        page.add_text(G_SUMMARY, "The acquisition", "summary", summary_html(info))
        _add(page, G_EVOLUTION, figures.evolution(A, d0, camera_log, nsb, None))
    else:
        x, d = period.dataset(A, pair, camera_log)
        log(f"analysed: patch7 {pair[0]}, TDSCAN {pair[1]}: {d['nev']} events, {d['span']:.0f} s, {d['n']} pedestal windows, C = {d['c']:.2f}")
        info += [(f"analysed period: patch7 {pair[0]} + TDSCAN {pair[1]} ({_hms(d['utc'][0])} - {_hms(d['utc'][1])} UTC)", True),
                 (f"  {d['nev']} events in {d['span']:.0f} s, {d['n']} pedestal windows, {d['ntrig']} triggered events", False),
                 (f"  DAQ factor C = {d['c']:.2f}" + (f" (camera counter {d['camera_rate']:.0f} Hz)" if d["camera_rate"] else " (no camera log)"), False)]
        if nsb is not None:
            inside = (A["nsb_utc"] >= d["utc"][0]) & (A["nsb_utc"] <= d["utc"][1])
            if inside.any():
                info.append((f"  NSB {nsb[inside].mean():.0f} MHz (min {nsb[inside].min():.0f}, max {nsb[inside].max():.0f})", False))
        trig = ~layout.is_pedestal(x["event_type"])
        for name, m in (("patch7", x["p7_fpga"]), ("TDSCAN", x["td_fpga"]), ("both", x["p7_fpga"] & x["td_fpga"])):
            info.append((f"  {name} fired: {d['c'] * (m & trig).sum() / d['span']:.0f} Hz (x C)", False))
        F = rates.fits(d, 100, log)
        for k in rates.KEYS:
            info.append((f"  {figures.NAME[k]} at the camera threshold {d['thr'][k]}: FP = {F[k]['cam'][0]:.1f} Hz, TP = total - FP = {F[k]['cam'][1]:.1f} Hz", False))

        blocks = {G_EVOLUTION: figures.evolution(A, d, camera_log, nsb, d["utc"])}
        offset, _ = rates.knee_offset(d)
        blocks[G_FITS] = (figures.noise_fit(F, d, offset) + figures.noise_physics(F, d, offset) + figures.physics_fit(F, d, offset) + figures.roc(F, d) + figures.roc(F, d, True)
                          + figures.roc(F, d, True, True) + figures.roc_difference(F, d) + figures.fit_notes(F, d))
        blocks[G_COMPARE] = figures.overview(x, d) + figures.overview2(x, d)
        blocks[G_FLAG] = figures.flag_check(x, d)
        xe = period.equalise(x)
        picks = period.profile_picks(x, d["thr"]["p7"], d["thr"]["td"])
        log(f"reading the traces of {sum(len(v) for v in picks.values())} events for the trigger profile")
        traces = reader.extract_all(paths, picks, jobs, log)
        data = {"td": [], "p7": []}
        for f, events in traces.items():
            for i, r in events.items():
                data[picks[f][i][0]].append(r)
        blocks[G_PROFILE] = figures.trigger_profile(data, d)
        example = reader.example_event(paths[int(x["file"][len(x["file"]) // 2])])
        inside = (A["nsb_utc"] >= d["utc"][0]) & (A["nsb_utc"] <= d["utc"][1])
        chains = {}
        for algo in ("td", "p7"):
            for chain in ("A", "B"):
                group = f"Emulation against the FPGA: chain {chain}, {figures.NAME[algo]}"
                chains[group] = figures.chain_validation(x, d, algo, chain, example, None if nsb is None else nsb[inside], A["nsb_utc"][inside])
        blocks[G_SCORES] = figures.scores_matrix(xe, d)
        hillas_dir = os.path.join(output, "hillas")
        found = hillas.available(hillas_dir, paths) if os.path.isdir(hillas_dir) else []
        if found:
            fl = hillas.flags(xe, paths, hillas_dir, os.path.join(output, "cache"), A["tel_id"], jobs, log)
            labels = {c: label for c, label, _ in found}
            survival = {c: hillas.pedestal_survival(hillas_dir, c) for c in fl}
            info.append(("  Hillas (r0_dl1): " + ", ".join(f"{label}: DL1 of {n}/{len(paths)} files" for _, label, n in found), False))
            blocks[G_HILLAS] = (figures.hillas_scores_matrix(xe, d, fl, labels) + figures.hillas_scores_matrix(xe, d, fl, labels, rate=True) + figures.hillas_matrix(xe, d, fl, labels, survival)
                                + figures.hillas_rate_curves(x, d, fl, labels))
        else:
            info.append(("  Hillas (r0_dl1): no DL1 file in OUT/hillas/<cleaner>/: the Hillas figures are left out", False))
        blocks[G_EQUAL] = figures.overview(xe, d, True) + figures.overview2(xe, d, True)

        page.add_text(G_SUMMARY, "The acquisition", "summary", summary_html(info))
        for group in (G_EVOLUTION, G_FITS, G_COMPARE, G_FLAG, G_PROFILE):
            _add(page, group, blocks[group])
        for group, chain_blocks in chains.items():
            _add(page, group, chain_blocks)
        for group in (G_SCORES, G_HILLAS, G_EQUAL):
            if group in blocks:
                _add(page, group, blocks[group])
    html_path = page.write(output)
    print_pdf(html_path, os.path.join(output, "report.pdf"))
    written = export_svg(html_path, os.path.join(output, "figures"))
    log(f"wrote {html_path} ({len(page.figure_names())} figures, {written} as SVG)")
    return html_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="*.fits.fz files and/or folders of them (one camera, one day)")
    ap.add_argument("--output", required=True, help="folder for report.html, report.pdf, figures/ and cache/")
    ap.add_argument("--aux", help="folder with DigicamSlowControl<n>_<date>_*.fits and DIGICAM<n>_<date>_*.fits")
    ap.add_argument("--jobs", type=int, default=6, help="processes reading the files (default 6)")
    a = ap.parse_args(argv)
    run(a.inputs, a.output, a.aux, a.jobs)


if __name__ == "__main__":
    main()
