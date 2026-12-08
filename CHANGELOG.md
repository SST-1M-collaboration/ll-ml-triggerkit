# Changelog

All notable changes to `ll-ml-triggerkit`. The format follows [Keep a Changelog](https://keepachangelog.com/); the version is 0.x: the API can still change between minor versions.

## [Unreleased]

sst1mpipe becomes a core dependency: it reads the real files, and its camera matrices and trigger emulator are now the numpy FADC, patch7 and TDSCAN of the package. Nothing is computed twice in numpy any more. The TensorFlow stages are still triggerkit's own. Checked against 0.3.0 on the GPU box, with the same results on: the conversion of a real night file (tel 22, `--waveform both --stages`), a tel 21 file and a simulation; the camera tables; the FADC, patch7 and TDSCAN on 350 events; `triggerkit-merge` (in order and with a seed); the night-report cache (apart from the order of `nsb_var`, below); the outputs of the qat7 ring model; and its hls4ml export (C simulation identical to the trained model).

### Removed
- `triggerkit.camera.trigger_numpy` and `triggerkit.camera.fadc`. Their replacements:

  | Removed | Use instead |
  |---|---|
  | `fadc.triplet_sums` (FADC) | `sst1mpipe.trigger.TriggerEmulator._compute_trigger_traces(waveform, baseline, pixel_flags)`: one event `(1296, T)`, the floor of the baseline, the pixels clipped at 4095, uint8. The batch input `(B, 1296, T)` and `clip_output=False` are gone: `sst1m.digicam().patch_matrix.dot(np.minimum(waveform - np.floor(baseline)[:, None], 4095))` gives the signed sums. |
  | `fadc.CLIP_LEVEL`, `fadc.OUTPUT_MAX` | 4095 and 255, inside `_compute_trigger_traces` |
  | `trigger_numpy.patch7_sums` | `stages_table.beta`, which is `sst1m.digicam().cluster_7_matrix.dot` |
  | `trigger_numpy.tdscan` / `tdscan_register` | `sst1m.tdscan_emulator().scores` (the deployed TDSCAN, floating point), or `stages_table.gamma` (register units, score x 128). The 4-bit input quantizer is `sst1mpipe.trigger.emulator.score_quantizer`. |
  | `trigger_numpy.EDGES`, `RING_WEIGHTS`, `SCORE_UNIT` | `sst1m.tdscan_emulator().edges` and `.weights` ((5, 2): centre, neighbours for t-2 ... t+2), `sst1m.SCORE_UNIT` |

  The numpy TDSCAN with settings other than the deployed ones (`eps_xy` != 1, `share_neighbors=False`, `edges=None`, added in 0.3.0) is gone. Only the TensorFlow `TDSCAN` layer has them now.
- From `triggerkit.tools.convert_real`: `SECTOR_ORDER`, `PATCHES_PER_SECTOR`, `BASELINE_SAMPLE` and `readout_positions` (sst1mpipe now gives the patch order of each telescope). `recorded_traces` and `emulated_traces` moved to `triggerkit.realdata.source` and take the R0 container of an event.
- From `triggerkit.realdata.reader`: `FILE_RE`. `triggerkit.realdata.source.file_name_info` reads the file names with sst1mpipe.
- From `triggerkit.viewer.core`: `r0alpha`, `tdscan_score`, `patch7_sums`, `EDGES` and `RING_WEIGHTS`. The viewer computes the same values with sst1mpipe.
- `camera_config.cfg` is no longer shipped, and triggerkit no longer parses one. `triggerkit.camera.sst1m` takes the pixel positions from `DigiCam.geometry` and the patches and patch7 clusters from `DigiCam.patch_matrix` / `cluster_7_matrix`. The tables are unchanged: a test checks them against the cfg columns.
- The `real` extra: the real files need nothing extra any more.

### Changed (breaking)
- `sst1mpipe` 0.32.0a2 is required. It is a git tag (`github.com/SST-1M-collaboration/sst1mpipe`, not on PyPI), so the installation needs access to that repository. It brings `protozfits`. ctapipe is pinned `~0.32.0` (it was `>=0.29,<0.33`) and astropy `>=7`.
- Everything that reads the camera tables needs sst1mpipe, so an environment that cannot install it (Python < 3.12, ctapipe < 0.32, astropy < 7) cannot run it. That covers loading or building a model with the `FADC`, `DigitalSum` or `TDSCAN` stages or with `ScatterToBoards` / `models.boards.patch_geometry`, the rotations (`camera.rotation`, `TriggerDataset(gamma_rotations=...)`) and the conversions. An hls4ml export environment in Python 3.10 (ctapipe 0.28, astropy 6) can no longer load such models with this version. A Python 3.12 environment with hgq2 0.1.9 and hls4ml 1.3.0 takes sst1mpipe without changing any of its packages.
- The FADC output is now uint8 everywhere: `merge.merge_pixels` and the FADC of the true signal (`camera.true_signal`) were int32 (same values, 0 to 255). Code that subtracts two of these traces must cast them first, or the difference wraps around.
- Night report: the NSB comes from `sst1mpipe.utils.nsb_tools.default_model().nsb_rate`. It replaces `NSB_tools.VAR_to_shift` + `BLS_to_NSB` (gain 25), which are not in sst1mpipe 0.32, so the NSB values of the reports change. The cache version is now 6, so the caches of 0.3.0 are recomputed and the two models are never mixed. The pixel variance stored in the cache is now in pixel id order (it was in readout order): same values, same camera mean.
- The modules wired to each other's place are moved back in the real files, for the pixels and the trigger traces. The list is sst1mpipe's (`sst1mpipe_data_config.json`): tel 22 from 2023-09-01 to 2024-07-18, tel 21 from 2025-12-17 12:00 to 2026-01-15 12:00 (UTC). `SST1MEventSource` alone does not apply it. Files converted before this version are not corrected and carry no marker. Checked on 2026-12-07: none of the converted real files on the GPU box (21) and on the local PC (9), dated 2026-01-21 (tel 21), 2026-10-26 and 2026-11-14 (tel 22), falls in these periods.

### Added
- `triggerkit.realdata.source` is the one place that reads the real files. A file is opened with `protozfits.File`, which keeps the reading by position that the merge needs. Each event is decoded by sst1mpipe's `fill_r0_event`, the decoder of `SST1MEventSource`.
- Tests:
  - `tests/test_trigger_stages.py` checks the deployed TDSCAN defaults, `beta` and `gamma` against their definition, and the TensorFlow `FADC` and `TDSCAN` layers against sst1mpipe's FADC and emulator. Its offline patch-order test checks the patch of each pixel, the patch7 clusters and the order of the recorded traces of tel 21 and 22 against `camera_config.cfg`.
  - `tests/test_sst1mpipe_integration.py` checks the pedestal bit, the NSB model and the segfault below. The segfault script was checked to crash without `import triggerkit`.
  - `tests/test_sst1mpipe_decoding.py` runs without any data file. It decodes synthetic camera events through `source.to_r0` (shuffled channels, negative baselines, flagged pixels, packed trigger outputs, tel 21 and 22): pixels in pixel id order, trigger traces and outputs on the same pixels, the swapped modules moved back with their traces. It also checks `source._pixel_order` inside and outside each swap period, freezes the swap list, `BASELINE_SAMPLE` and NSB values of sst1mpipe 0.32.0a2, and checks the FADC of the HDF5 reader (two telescopes, raw `r0` only) and the trigger stages of the viewer against the FADC written out.
  - With a real file (`TRIGGERKIT_TEST_FITS`), `tests/test_convert_real.py` checks that one threshold per algorithm separates the fired patch x samples of the FPGA outputs from the quiet ones (patch7 lag 0, TDSCAN lag 2). On SST1M2_20261026_0028 (2000 events) they separate exactly at the camera thresholds, 460 and 2200.
  - Four simtel tests no longer depend on the test file having one telescope and 82 samples: the converter's `max_events` counts array events, the reader is compared by (event id, telescope), the 50-sample check of the merge applies only when the two windows differ, and the rotation test skips a file with several telescopes.

### Fixed
- TensorFlow followed by sst1mpipe (or `ctapipe.io.EventSource`, which loads the sst1mpipe plugin) in the same process segfaulted at the first training step: the protobuf bundled by protozfits bound to TensorFlow's copy. `import triggerkit` now loads protozfits with `RTLD_DEEPBIND`, so import triggerkit before TensorFlow uses protozfits. The modules protozfits imports (numpy, `astropy.io.fits`, protobuf) are imported first with the normal flags, so that the flag applies to protozfits' own libraries only.

### Changed
- An empty or unknown `event_type`, or a malformed trigger output (a size that is not a multiple of one sample), no longer stops the conversion, the merge or the night report: `fill_r0_event` would refuse such an event, so `source.to_r0` decodes a copy with these fields cleared. The tables keep the true `event_type` (-1 when it is empty), and the malformed output counts as not fired. That was already the case in the night report of 0.3.0; the converter of 0.3.0 counted a malformed output as fired when it had a non-zero byte. Malformed `trigger_input_traces` still stop the conversion and the night report of the file, as in 0.3.0.
- A pixel flagged as valid with a negative baseline gets a pedestal of 0 (sst1mpipe: `max(baseline, 0) / 16`) instead of the floor of its negative baseline. A valid DigiCam baseline is about 200 ADC; only pixels without data have been seen negative, and they contribute 0 either way.

## [0.3.0] - 2026-12-03

### Added
- `TriggerDataset.summary()`, printed by `train_val_datasets()`: for each type and each split, the files, the events and, with `npe_weighting`, the events in its zone (per board with `split="board"`). The events are counted in RAM (`load_ram=True`, one pass, the numbers the training reads); a streamed split shows `?` (counting would read every file again).
- `NsbSet(files, val=...)`: the NSB files of the validation, when the NSB comes as separate sets (train / val / test); `split_nsb=True` with it is an error, and a file cannot be on both sides.
- `examples/train_boards_triggerless.py`: the quantized per-board CNN (ring, 3 M EBOPs, window 12..27) on simulated showers and the triggerless NSB of `dataset_hdf5_v1`, about 120 lines, no command-line option, seeded (`DETERMINISTIC=True` for bit-identical runs).
- `examples/train_realnoise.py`: a training on real noise merged on the fly, with the protons as negatives, the muons as positives, an n_pe range (`NpeWeighting`), `split_nsb`, `ExactMetrics` and `ParticleRates`.
- `examples/train_hexcnn_boards_npe.py`: the per-board CNN (`split="board"`) with the n_pe window counted per board, protons negative, muons positive, real noise, `ExactMetrics` and `ParticleRates`.
- `triggerkit.camera.trigger_numpy.tdscan` (and `tdscan_register`) take the other settings of the TensorFlow `TDSCAN` layer: `eps_xy`, `eps_t`, `share_neighbors=False` (one weight per cell of the hexagon, in the slot order of `sst1m.tdscan_neighbors` and of the layer), `edges=None` (no input quantizer); a wrong number of weights is refused with the expected shape. The defaults stay the deployed TDSCAN (same results as before). Tests: the response to a single lit sample for each ring and tap (the rings rebuilt from the patch7 clusters), and the same scores as the TensorFlow layer for 7 settings, on the 4-bit codes and on raw samples (the TensorFlow `score_quantizer` itself is not part of that comparison).
- Documentation: "Reading the files yourself" in `docs/dataset.rst`: read `r0alpha` and the truth with h5py, compute patch7 (`beta`) and the deployed TDSCAN (`gamma`) with `triggerkit.camera.trigger_numpy`, fire at the 50 kHz thresholds, cut a window around the trigger, without `TriggerDataset` or TensorFlow; then the same with the TensorFlow chains (`build_chain` and the `digital_sum` stage, the model stopped at the stage), for large volumes on the GPU or to keep the stage in a Keras model. Both snippets set the `score_quantizer` edges, the ring weights and the threshold explicitly (the deployed values), to show where to change them. Both snippets were run on `dataset_hdf5_v1`: the two give the same `beta` and `gamma` (and the TF chains the same as numpy on 512 events), the rates on the NSB agree with the statistics scripts, 20 000 NSB windows take 4.5 s on the GPU against 61 s in numpy. The docstring of `board_n_pe_min` says that a loss on `npe_channels` does not read it.
- Documentation: a page "Training board by board" (`docs/boards.rst`) with three figures (the split of the camera between the boards, the shared 19 x 14 grid, a shower counted per board in an n_pe window), made by `docs/make_board_figures.py`.
- Documentation: the same recipe as a code block and a section on `ExactMetrics` in `docs/training.rst`; the parameters `event_feature_keys` and `opener_cls` of `TriggerDataset`.
- Documentation: the API reference shows the full docstring of every class and function (it listed their first line only, and the links of the pages to them led nowhere) and covers `TriggerChain`, `StatPlotter`, `models`, `augment`, `tools`, `realdata`, `Statistics.folds` and `viewer.core` too; a page on the example scripts; a "where to start" table on the first page and in the README; docstrings for `ExactMetrics`, `ParticleRates`, `StatsFile`, and for the classes `TriggerChain` and `StatPlotter` and their public methods that had none (the module docstring of `StatPlotter` described a file layout that is no longer read).

### Fixed
- Found by an audit before the release:
  - `docs/boards.rst`: the recipe of a cascade on the TDSCAN-triggered NSB is complete and was run (`build_chain(num_samples=50)`, `NsbSet(set1, val=set2, align="given", at=22, made_by=...)`, `align_with`, `observe=Fixed(16, 50)`), with `Window(16, 6)` (it said `Window(16, 8)`, which pushes the gamma peak to the end of the window: measured, the peak is 3 samples after the rising crossing), where the pulse and the noise fluctuation land, and what the alignment on the fly costs. The `made_by` of `docs/statistics.rst` and of the `NsbSet` docstring gave `threshold=8.109374` next to a chain of `build_chain` (tau 1037 / 128): the chain compares the numbers within 1e-4 and would have refused it; they now write `1037 / 128`.
  - `trigger_numpy.tdscan(edges=None)` truncated a float trace to integers (2.75 counted 2); it now keeps the samples as they are, as the TensorFlow layer does.
  - `NSBRateHz(window_size_ns=...)` took SECONDS despite its name (passing 328 for 328 ns gave a rate 1e9 times too low): the argument is now `window_size_sec`; the old name is still accepted, so that saved models load.
  - `examples/train_boards_triggerless.py` read the NSB files in the order of the file system (bare `glob`): now sorted, so the seed gives the same events on every machine.
  - `examples/train_hexcnn_mask.py` is for 50-sample files and said nothing: on the 82-sample files it failed on a reshape, or with a batch multiple of 25 scrambled the samples without an error. It says so and stops with a clear error; its docstring no longer calls `gamma_rotations` unimplemented.
  - Documented: `find_threshold_for_target_rate` tunes tau by default on one copy of each NSB event with the patch index rolled by one, not on the events the statistics read (pass `nsb_skip_original_events=False, nsb_roll_copies=0`), and its rate is per `window_size`, wrong for a NSB made by a trigger.
  - Documentation: the docstrings of `TriggerDataset` no longer say that the NSB is never split (`split_nsb`, `NsbSet(val=...)`), and describe `batch_size`, `seed`, `waveform_level`, `trig_time` and what `percent_validation` splits; `docs/examples.rst` gives the real signature of `build_chain`; the number of events simulated of the TDSCAN 50 kHz NSB is given per set: 100 000 windows per file, 11.8 M for the 118 files of `nsb_tdscan_50khz/set1` (`tdscan50k`), 12.5 M for the 125 of `set2` (`boards.rst` and the `NsbSet` docstring gave 12.5 M for `set1`: a NSB rate 6 % too low); `docs/statistics.rst` named an option `--nsb triggerless` that no script has; the README no longer points to the French work plan `docs/refonte_82_bins.md`; the viewer README no longer points to the research repository nor calls the weights of `tdscan_chain.py` an older version.
- `examples/tdscan_chain.py`, `stats_tdscan.py`, `show_tdscan_chain.py` and `stats_report.py` called "deployed" an OLD TDSCAN (no `score_quantizer`, weights 0.5, 0.0625, -0.5, -0.0039, -1, -0.25, 1, 0.125, 0.5, 0.25, tau 97.95), not the one of the FPGA, of `triggerkit.camera.trigger_numpy`, of the viewer and of the statistics files. They now build the deployed chain: the 4-bit input (edges 16 to 128), the power-of-2 ring weights (centre, neighbours) = (2^-1, -2^-7), (-2^-1, -2^-5), (-2^-1, -2^-3), (2^-1, 2^-4), (2^-1, 2^-2) for t-2 ... t+2, threshold register 1037 / 128 (50 kHz on the simulated medium NSB). `build_chain` takes `num_samples` and `datacube_samples` (`docs/statistics.rst` already called it with `num_samples`, which it did not have).
- `examples/stats_report.py` could not find the patch7 file that `stats_patch7.py` writes: its `CONFIG_PATCH7` lacked the key `threshold_flower` the file stores (and had another threshold), so the report stopped at once ("Base reference configuration not found"). Its configs are now those of `stats_patch7.py` / `stats_tdscan.py` on `dataset_hdf5_v1` (patch7 222.999985, TDSCAN 8.109374); the whole pipeline (the two stats scripts, then the report) was run.
- A validation read from RAM (`load_ram=True`) was NOT mixed: its cache kept the order of loading (every gamma file, then the NSB), so anything that read its first batches (`ExactMetrics(batches=300)`, `ParticleRates`, a `take(N)`) saw no NSB, and the exact AUC was NaN at every epoch without a word. The validation of `TriggerDataset` is now put in a random order once, with a fixed seed (the same events at every pass); the reader has an option for it, `permute_cache` (off: the order of the stream is kept, as before). Found by training `examples/train_boards_triggerless.py` on a real dataset.
- `ExactMetrics` warns (`RuntimeWarning`) when the batches it reads hold no positive or no negative, instead of returning NaN in silence.
- Keras warned `Your input ran out of data; interrupting training` at the end of every epoch of a `TriggerDataset` read from RAM (harmless, the epochs were complete): the filter that drops the last short batch made the number of batches unknown. Read from RAM, the number of events is known, so the dataset now announces its number of full batches (`N // batch_size`, checked by `tf.data` while it reads; `SimTelTFDataset.n_cached_events`). A streamed dataset, a gate or an alignment on a trigger keep an unknown number (Keras then counts the batches of the first epoch).
- A file made with `triggerkit-merge --loop-gammas` with a PARTIAL extra pass over the gammas (fewer than 1.5 passes, e.g. 2 500 events of 1 846 gammas) was read as a single pass: it was neither refused for an efficiency nor warned about. It is now a looped file as soon as a gamma appears twice in an orientation.
- `triggerkit-merge`: the check for files listed twice was quadratic (21 s for 1 500 files); it is linear.
- Night report: a clear error when no ROC point can be measured above the camera threshold, or when a rate curve has too few points for its inflection point (an `IndexError` / a division by zero before).
- Night report: a clear error when the analysed period has fewer than 300 pedestal windows (an `IndexError` before) or when the files hold no event; no division by zero in the DAQ factor of a period without duration.
- `triggerkit-viewer` without the `viewer` extra says how to install it.

### Removed
- Unused code: the `default_window_sec` parameter of `read_folds_group` and the `thr_td` parameter of `realdata.period.equalise` (neither was read), `StatPlotter.get_event_to_compare` (it only raised `NotImplementedError`), unused imports and variables.

### Changed
- `TriggerChain.train_chain()` and `train_chain_autoencoder()` without `dataset` no longer drop the gammas of 350 p.e. or more: `n_pe_max_train` and `n_pe_max_val` default to `None`, as in `TriggerDataset` (the same call gave other gammas depending on whether a dataset was passed, and the validation metrics left the bright showers out without a word). To train as before, pass `n_pe_max_train=350, n_pe_max_val=350`. The examples pass a `TriggerDataset` and are not affected.
- `dl1-data-handler` comes from PyPI (`>=0.14.10`, the lock file has 0.14.13) instead of a git tag.
- `quantizers` is pinned `>=1.2,<2` in the `qat` extra: 2.0.0 removed `get_fixed_quantizer_np`, so a fresh `pip install ".[qat]"` could not import hls4ml (found with an install in an empty venv; the lock file has 1.2.2).
- `docs/boards.rst` is organised by setting: from how many p.e. a board is noise (label cut or `NpeWeighting`, with the weights each setting gives), where every parameter is set, the batch and the loss, with small examples whose numbers were computed with the package.
- `examples/stats_hexcnn_mask.py`: `--data-root` is required (it defaulted to a path of the author's disk).
- Docstrings and comments no longer refer to the research sandbox the package was extracted from; the stale "run from a folder with `ConfigFile_SST1M/`" lines of five examples are removed (no code read it).
- Tests: `tests/test_hgq2_boards.py` (the quantized board model builds and a saved copy loads in a new process).
- `Aligner` refuses a window that could leave the datacube even with `Window(..., clamp=True)` (before, `clamp=True` moved it back inside, so the trigger was not at the same place in the window for the events at the edges, and nothing marked them). The error gives the `observe` that makes the window always fit; `clamp` stays for sources already aligned (`align="given"`). `docs/boards.rst` and the docstring of `train_hexcnn_boards_npe.py` explain the cascade on real noise (50 samples).
- CI: undefined names are checked with ruff (the tests that need real files are skipped in CI and could not catch them).

### Known limits
- `RealNoise` (simulated showers merged on real noise when the batches are read) is NOT validated yet: do not use it for now. Its documentation page, its docstrings, the README and the two examples that use it (`train_realnoise.py`, `train_hexcnn_boards_npe.py`) say so.

## [0.2.0] - 2026-11-19

First tagged release. What the library does at this point:

### Trigger chains, training and statistics
- Trigger chains built from stages (FADC, patch7 sums, TDSCAN, thresholds, trainable models: hexagonal CNNs, per-board models, quantized HGQ2 models for the FPGA), with cascades and time windows (`Full`, `Fixed`, `AlignedClamped`, `AlignedStrict`).
- `TriggerDataset`: gammas against NSB, protons and muons as extra types (`train_on`, `negative_weights`, `positive_types`), per-board labels, `npe_weighting` (`NpeWeighting` with ramp / hard / callable windows and a metric zone `n_cut` .. `n_max`), camera rotations, gated training of a stage on what an upstream chain fires on, `true_signal` targets, optional split of the NSB files between training and validation (`split_nsb`).
- `RealNoise`: simulated showers merged on the fly, at the pixel level and before the FADC, with real pedestal events.
- Statistics files (`stats_v2`, `compute_statistics`, `StatsFile`, `StatPlotter`) with per-condition denominators, skipped-file accounting, cross-validation folds, effective area and per-particle plots.
- `triggerkit-night-report`: automatic report on a real SST-1M acquisition (rates, NSB, ROC, patch7 against TDSCAN, flag check, Hillas matrices).

### Tools
- `triggerkit-convert`: simulation (`*.simtel.gz`) or real data (`*.fits.fz`) to HDF5, with the FADC, the stages (`--stages`), the raw pixels (`--waveform r0`), the noise-free true signal (`--true-signal`), `--pedestal-only`, list mode (`--to-process-list` / `--output-dir`) and `--rotations 0 120 240` (copies turned about the optical axis, truth turned too).
- `triggerkit-merge`: simulated gammas on real pedestal events (`--signal true-signal|r0`), `--seed`, `--rotations`, `--loop-gammas`, `--simtel-list` / `--real-list`.
- `triggerkit-viewer`: viewer of sim_telarray events.

### Breaking, compared with the untagged state before this release
- HDF5 layout: `r0` is the RAW waveform (1296 pixels, uint16, with its pedestal), `r0alpha` the 432-patch FADC output. A file with an `r0` of 432 patches is refused: convert it again.
- Python >= 3.12; ctapipe >= 0.29 and < 0.33.
- `tel_id_only` defaults to 1 (it was 2).
- `StatsFile.threshold_for_nsb_rate` lost its `comparison` argument (the chain's own comparison is used); `EA_DEFAULT_TOTAL_THROWN` was removed (the number of showers thrown comes from the file).
- Streaming reader: the classes are mixed from the first batch (`interleave_labels`, default on): the order of the events read changes, not their set.

### Known limits
- The ADC scale of the simulation against the camera is not validated; `true_signal` is validated on bright showers only (timing offset for triggers that are not a multiple of 4 ns, missing `NSB177` SPE file and no clip at 0 are open).
- A file with copies of the showers (`--rotations`) or made with `--loop-gammas` is for training: efficiencies are scaled for orientations, and refused for `--loop-gammas`.
- The validation noise is the training noise unless `split_nsb=True` is used.
