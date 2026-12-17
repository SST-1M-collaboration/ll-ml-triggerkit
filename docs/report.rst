Reports
=======

A report compares several statistics files: efficiency against the number of photoelectrons and against the energy, rate against threshold, ROC curve,
effective area, the cross-validation folds, ... It is ONE HTML page of interactive figures (Plotly), made by
:meth:`triggerkit.Statistics.StatPlotter.StatPlotter.generateReport`.

.. list-table:: What is written under ``output_dir``
   :header-rows: 1

   * - File
     - What it is
   * - ``report.html``
     - the report: one file that holds everything (plotly.js included), to open in a browser or to send
   * - ``figures/<name>.html``
     - every figure alone on a page that fills the window (they share ``figures/plotly.min.js``)
   * - ``figures/<name>.svg``
     - every figure as a vector image, as it first appears (``save_svg``, needs Chromium)
   * - ``report.pdf``
     - the page printed, one figure per page (``generate_pdf``, needs Chromium)

In a figure: a click on a legend entry hides or shows its curve, a double click keeps only that curve, the wheel or a drag zooms, a double click on the axes
resets the view, and the camera button saves the figure as SVG. The legend is placed inside the axes where it covers no curve, under them when there is no such
place.

.. code-block:: python

   from triggerkit.Statistics.StatPlotter import StatPlotter

   plotter = StatPlotter(base_reference_config=CONFIG_PATCH7, stat_folder=STAT_FOLDERS, fold="rot0_original_medium")
   path = plotter.generateReport(
       configs=[(CONFIG_PATCH7, "rot0_original_medium"), (CONFIG_TDSCAN, "rot0_original_medium")],
       output_dir="reports/my_report", target_rate_hz=50_000.0,
       legend_overrides=["PATCH7", "TDSCAN"],
       title="SST-1M trigger statistics", cross_validation_condition="medium", effective_area_expected_N=None)      # -> reports/my_report/report.html

A figure in a slide (Marp with ``--html``, or any HTML page):

.. code-block:: html

   <iframe src="figures/ratio_efficiency_npe.html" style="width:100%; height:520px; border:0;"></iframe>

Copy the figure page AND ``plotly.min.js`` next to each other. To choose the curves a slide starts with, add ``?hide=`` or ``?show=`` to the address, with words
of the legend separated by commas (the curves stay in the legend, a click brings them back):

.. code-block:: html

   <iframe src="figures/ratio_efficiency_npe.html?hide=HexCNN" style="width:100%; height:520px; border:0;"></iframe>
   <iframe src="figures/ratio_efficiency_npe.html?show=PATCH7,HexCNN" style="width:100%; height:520px; border:0;"></iframe>

Marp needs ``--html`` for the HTML output, the PDF output and the preview alike. For a slide that must also print (PDF of the deck), use ``figures/ratio_efficiency_npe.svg``.

What the pieces are
-------------------

``stat_folder``
   a folder, or a list of folders, with the ``*.h5`` statistics files.
``configs``
   the chains to plot, as ``(config, fold)``. A *config* is the list of ``(stage, parameters)`` that describes the chain, exactly as it is stored in the file
   (``trigger_chain_json``). The report finds the file whose chain matches. For patch7::

      [("digital_sum", {"mode": "patch7", "threshold_flower": None}),
       ("threshold", {"threshold": 222.0, "binary": True, "comparison": "gt"})]

   The CNNs all end with the same threshold stage, so their config is **pinned to the run by its UUID** (a prefix of at least 8 characters is enough)::

      [("threshold", {"threshold": 0.0, "binary": True, "comparison": "gt", "uuid": StatsFile(path).uuid})]

``target_rate_hz``
   the NSB rate every chain is moved to before it is compared: the threshold of each one is read from its own scores on the reference fold. The thresholds written
   in the files are not used.
``legend_overrides``
   one label per config (``None`` keeps the automatic one).
``common_folds_only``
   (default ``True``) drops every fold that is missing from one file or ran a different sample there, and lists what was dropped. Use ``False`` when the files
   have different NSB, as for a cascade (``tdscan50k`` against the triggerless one).
``cross_validation_condition``
   the condition whose folds are drawn in the cross-validation sections (here ``"medium"``).
``generate_pdf``, ``save_svg``
   (default ``True``) the PDF and the SVG files. Both are drawn by a headless Chromium or Chrome found on the machine; without one a line says so and the HTML
   report is written all the same. A Chromium installed as a snap only reads and writes under the home folder. No PNG is written.
``n_pe_x_range``, ``n_pe_bins``, ``energy_x_range``, ``energy_bins``, ``n_pe_ratio_x_view``
   the bins of the efficiency figures (logarithmic). ``n_pe_ratio_x_view`` (default 20 to 150) is the part of the axis "Efficiency Ratio vs Npe" shows at first;
   its bins are those of the absolute figure.
``effective_area_expected_N``, ``effective_area_emin_tev``, ``effective_area_emax_tev``, ``effective_area_expected_slope``, ``effective_area_a_gen_m2``
   the effective area is ``A_gen x triggered / thrown`` per energy bin, the thrown showers being spread as ``E^-slope`` over ``[emin, emax]``: these must be the
   generation range, spectral index and area of the simulation (defaults 0.2 to 800 TeV, slope 2). The number of showers thrown is read from the statistics file
   (``/sources``: the gamma showers simulated for the events of the fold, see :meth:`~triggerkit.Statistics.stats_file.StatsFile.simulated`);
   ``effective_area_expected_N`` replaces it (with a warning when they differ by more than 5 %). A file that does not say how many showers were simulated, with
   no ``effective_area_expected_N``, gets no effective area (listed in the skipped plots).

Sections of the report
----------------------

Configurations; NSB trigger rate against threshold (and normalised); gamma efficiency against the NSB rate; effective area; absolute efficiency and ratio against
``n_pe`` and against the energy, for gammas, protons and muons; ``n_pe`` and energy distributions; ROC curve (gamma against NSB); the cross-validation of each
chain and of all of them (the deviation from the reference fold, in sigma); ``n_pe`` against energy; gamma efficiency against the impact distance; and for each
chain its score quantizer, the distribution of its score, its efficiency map (energy, impact distance) and its own rate-against-threshold scan.

A figure that compares chains is only drawn when their files hold the same number of events and the same ``n_pe`` distribution; otherwise it is listed under
"Skipped items".

Two typical reports
-------------------

* **patch7, TDSCAN and CNNs at 50 kHz**: one config per chain, ``target_rate_hz=50_000``, the reference fold of every file, the CNN configs pinned by UUID
  as above.
* **A cascade, at its OUTPUT rate**: patch7 and the TDSCAN alone are brought to the target by their own threshold, the CNN of the cascade by its own (the
  TDSCAN in front stays at its 50 kHz threshold), e.g. ``target_rate_hz=7_000``; the CNN with no TDSCAN in front is added for reference. The NSB differs
  (the one the TDSCAN fired on for the cascade, the triggerless one for the others), so give ``common_folds_only=False``.

.. code-block:: python

   import glob, os
   from triggerkit.Statistics.stats_file import StatsFile

   CONFIG_PATCH7 = [("digital_sum", {"mode": "patch7", "threshold_flower": None}),
                    ("threshold", {"threshold": 222.0, "binary": True, "comparison": "gt"})]
   CONFIG_TDSCAN = [("score_quantizer", {"edges": [16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 120.0, 128.0]}),
                    ("tdscan", {"eps_xy": 1, "eps_t": 2, "filters": 1, "share_neighbors": True,
                                "ring_weights": [[0.5, -0.0078], [-0.5, -0.0312], [-0.5, -0.125], [0.5, 0.0625], [0.5, 0.25]]}),
                    ("threshold", {"threshold": 8.109374046325684, "binary": True, "comparison": "gt"})]

   def cnn_config(folder):
       """The threshold config of the run in ``folder``, pinned to it by its UUID."""
       uuid = StatsFile(sorted(glob.glob(os.path.join(folder, "*.h5")))[0]).uuid
       return [("threshold", {"threshold": 0.0, "binary": True, "comparison": "gt", "uuid": uuid})]

   plotter = StatPlotter(base_reference_config=CONFIG_PATCH7, stat_folder=["stats/patch7", "stats/tdscan", "stats/hexcnn", "stats/hexcnn_cascade"],
                         fold="rot0_original_medium")
   plotter.generateReport(
       configs=[(config, "rot0_original_medium") for config in (CONFIG_PATCH7, CONFIG_TDSCAN, cnn_config("stats/hexcnn"), cnn_config("stats/hexcnn_cascade"))],
       output_dir="reports/cascade_7khz", target_rate_hz=7_000.0,
       legend_overrides=["PATCH7", "TDSCAN", "HexCNN, no TDSCAN in front", "TDSCAN + HexCNN (cascade)"],
       title="Cascade TDSCAN + HexCNN, 7 kHz of NSB at the output",
       cross_validation_condition="medium", effective_area_expected_N=None, common_folds_only=False)

A config is the chain as the file stores it: print ``StatsFile(path).trigger_chain`` to copy it. The report is written to ``output_dir`` (see the table at the top).

Compare files made with the same reading order and the same gamma files, as the report compares them event by event.

Chains with an FPGA implementation
----------------------------------

A chain can be given as a :class:`~triggerkit.Statistics.chains.Chain`, which carries its label and, when it has an FPGA implementation, its timing:

.. code-block:: python

   from triggerkit.Statistics.chains import Chain, FpgaTiming

   chains = [
       Chain(CONFIG_PATCH7, label="PATCH7", fpga=FpgaTiming(clock_ns=4.0, interval_cycles=1, latency_cycles=6)),
       Chain(cnn_config, label="HexCNN per board, QAT ring",
             fpga=FpgaTiming(clock_ns=4.0, interval_cycles=330, latency_cycles=358, source="Vitis HLS + Vivado OOC")),
   ]
   plotter.generateReport(configs=chains, output_dir="report", target_rate_hz=50_000, fpga_output_rate_hz=7_000)

With ``fpga_output_rate_hz`` (the trigger rate the output can send), the chains with a timing get the section "Absolute Efficiency vs Npe under the FPGA
Limits". It is a hypothetical case without pre-trigger: each chain is fed with pure NSB, as many windows per second as its implementation can take
(``1 / (interval_cycles x clock_ns)``, at most one window of the statistics per window duration: a streaming design sees them all), and its threshold is
lowered until its output is the output rate. A chain that can take fewer windows lets a larger share through. A table gives, for each chain, the input
rate, the share let through, the output rate and the gammas fired / read. The latency is shown, it does not limit the rate. A cascade (a CNN behind a
pre-trigger) is not computed: it needs statistics of the CNN on the noise the pre-trigger lets through.

The numbers without the figures
-------------------------------

``StatPlotter`` draws nothing itself (it has no matplotlib): the figures are made by :mod:`triggerkit.Statistics.report` from the numbers it computes, which are
also there for your own use: :meth:`~triggerkit.Statistics.StatPlotter.StatPlotter.find_score_threshold_for_target_rate`,
:meth:`~triggerkit.Statistics.StatPlotter.StatPlotter.get_trigger_rate_curve`, :meth:`~triggerkit.Statistics.StatPlotter.StatPlotter.getEfficiencyVsTriggerRateCurves`,
:meth:`~triggerkit.Statistics.StatPlotter.StatPlotter.compute_efficiency_absolute` and :meth:`~triggerkit.Statistics.StatPlotter.StatPlotter.compute_efficiency_ratio`.
A Plotly figure of your own goes through :mod:`triggerkit.Statistics.figures` (the curves, axes and colours of the report) and
:class:`triggerkit.Statistics.html_report.HtmlReport` (the page).
