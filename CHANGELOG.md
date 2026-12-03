# Changelog

All notable changes to `ll-ml-triggerkit`. The format follows [Keep a Changelog](https://keepachangelog.com/); the version is 0.x: the API can still change between minor versions.

## [0.3.0] - 2026-12-01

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
