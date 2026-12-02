"""Generate an SST-1M trigger statistics report -- on triggerkit.

Writes the report (``report.md`` + combined plots): rate-vs-threshold,
gamma efficiency vs NSB rate, effective area, per-npe / per-energy efficiency, etc.

The report step reads the per-event statistics HDF5 files produced by the stat
scripts -- it does NOT touch raw simtel data or TensorFlow. So the pipeline is:

    1. examples/stats_patch7.py        # no argument: edit its SIMULATIONS / FOLDS blocks; writes .h5
    2. examples/stats_tdscan.py        # the same
    3. examples/stats_report.py simu_sst1m_tel2_patch7 simu_sst1m_tel2_tdscan  # this script

A "config" is an ordered list of ``(stage_name, params)`` tuples describing a
trigger chain; StatPlotter matches each config to the .h5 file whose stored chain
equals it. The ``params`` must match what produced the file (weights, thresholds,
edges, ...), so the configs below are EXAMPLES -- edit them (especially the
tdscan ``ring_weights``/``id`` and the ``threshold`` values printed by the stat
scripts) to match your own runs, or every config lands under "Skipped Items".

Run it:

    python examples/stats_report.py STAT_FOLDER [STAT_FOLDER ...]
"""

import sys

from triggerkit.Statistics.StatPlotter import StatPlotter

TARGET_RATE_HZ = 50_000.0

# Folders holding the .h5 stat files (the --output of the stats scripts).
STAT_FOLDERS = sys.argv[1:]
OUTPUT_DIR = "trigger_report"

# The fold the report is drawn from: the reference fold of the reference
# --condition given to the stats scripts ("rot0_original_<condition name>").
FOLD = "rot0_original_medium"

# --- Configs ------------------------------------------------------------------
# A config must be the chain stored in the file, key for key (StatsFile(path).trigger_chain prints it). The thresholds
# are the frozen tau each stats script printed (tuned once to ~50 kHz NSB): the values below are those of
# stats_patch7.py / stats_tdscan.py on dataset_hdf5_v1 (medium, nsb_triggerless/test); replace them with yours.
#
# The real patch7 telescope trigger (digital_sum patch7 + threshold, no TDSCAN).
CONFIG_PATCH7 = [
    ("digital_sum", {"mode": "patch7", "threshold_flower": None}),
    ("threshold", {"threshold": 222.999985, "binary": True, "comparison": "gt"}),

]

# The deployed TDSCAN chain: the 4-bit input (score_quantizer, edges 16..128), eps_xy=1, eps_t=2, 10 shared
# power-of-2 ring weights ((centre, neighbours) for t-2 ... t+2), as stats_tdscan.py builds it. StatPlotter
# compares weights with np.allclose, so the flat ring_weights below match the nested stored weights; the threshold
# is what stats_tdscan.py printed (8.109374 = register 1037 on the medium NSB): replace it with yours.
CONFIG_TDSCAN = [
    ("score_quantizer", {"edges": [16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 120.0, 128.0]}),
    ("tdscan", {
        "eps_xy": 1, "eps_t": 2, "filters": 1, "share_neighbors": True,
        "ring_weights": [0.5, -0.0078125, -0.5, -0.03125, -0.5, -0.125, 0.5, 0.0625, 0.5, 0.25],
    }),
    ("threshold", {"threshold": 8.109374046325684, "binary": True, "comparison": "gt"}),
]

# Base reference for ratio plots (must match one of the .h5 files).
BASE_CONFIG = CONFIG_PATCH7

# The configs to plot, and 1:1 legend labels.
PLOT_CONFIGS = [CONFIG_PATCH7, CONFIG_TDSCAN]

LEGENDS = ["PATCH7", "TDSCAN"]



def main():
    if not STAT_FOLDERS:
        sys.exit(f"usage: {sys.argv[0]} STAT_FOLDER [STAT_FOLDER ...]")
    plotter = StatPlotter(base_reference_config=BASE_CONFIG,
                          stat_folder=STAT_FOLDERS,
                          fold=FOLD)

    score_threshold, predicted_rate_hz = plotter.find_score_threshold_for_target_rate(
        TARGET_RATE_HZ)
    print(f"Base-config score threshold for {TARGET_RATE_HZ:.0f} Hz: "
          f"{score_threshold} (predicted {predicted_rate_hz:.1f} Hz)")

    plotter.init_plot(target_rate_hz=TARGET_RATE_HZ)
    for config in PLOT_CONFIGS:
        plotter.add_plot(config)

    # generateReport embeds the cross-validation (per-fold leakage) graph as its
    # own section whenever a config carries a /folds group -- no separate file.
    report_path = plotter.generateReport(
        configs=PLOT_CONFIGS,
        output_dir=OUTPUT_DIR,
        target_rate_hz=TARGET_RATE_HZ,
        legend_overrides=LEGENDS,
        generate_pdf=True,
        presentation_svg=True,
        generate_html=False,
        title="SST-1M Trigger Statistics Report",
    )
    print(f"Report written: {report_path}")


if __name__ == "__main__":
    main()
