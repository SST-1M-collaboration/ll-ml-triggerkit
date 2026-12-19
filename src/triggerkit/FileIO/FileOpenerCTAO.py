from __future__ import annotations

import os
import warnings
import numpy as np
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union


class _LazyTensorFlow:
    """TensorFlow, imported when it is first used: only the ``tf.data`` path of this module needs it, and the package must import (and its numpy loaders
    work) where TensorFlow is not installed."""

    def __getattr__(self, name):
        import tensorflow

        return getattr(tensorflow, name)


tf = _LazyTensorFlow()


# FileType / FileOpenerCTAO / AsyncFileOpenerProcess live in their own,
# TensorFlow-free module -- see AsyncFileOpener.py's docstring for why (short
# version: AsyncFileOpenerProcess must spawn, not fork, its worker processes
# to avoid a fork-after-CUDA-init hang, and spawning from a module that
# imports tensorflow at top level would re-pay a full TF+CUDA init in every
# spawned worker). Re-exported here since most of the codebase imports them
# from this module.
from triggerkit.FileIO.paths import normalize_files
from triggerkit.FileIO.AsyncFileOpener import (  # noqa: F401
    FileType,
    FileOpenerCTAO,
    AsyncFileOpenerProcess,
    FileReadError,
)


def iterate_batches(dataset):
    """Iterate a tf.data stream, turning a worker's read failure into ``FileReadError``.

    tf.data wraps any exception raised inside a Python generator into a generic
    ``tf.errors.UnknownError`` whose text merely contains the original one. This
    wrapper re-raises it as :class:`FileReadError` (original text kept, cause
    chained) so callers can ``except FileReadError`` instead of string-matching.
    Other errors pass through untouched.
    """
    iterator = iter(dataset)
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        except tf.errors.OpError as exc:
            if "FileReadError" in str(exc):
                raise FileReadError(str(exc)) from exc
            raise
        yield item


def prefetch_batches(batches, size=8):
    """Iterate ``batches`` (an iterator) from a background thread, ``size`` batches ahead: the files are read while the caller works on the previous batch (what
    ``tf.data``'s ``prefetch`` did). An error of the reader is raised in the caller, at the batch where it happened. Leaving the loop early closes the reader."""
    import queue
    import threading

    done, stop, ready = object(), threading.Event(), queue.Queue(maxsize=max(int(size), 1))

    def put(item):
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def produce():
        try:
            for item in batches:
                if not put((item, None)):
                    return
            put((done, None))
        except BaseException as exc:                     # handed to the caller, raised there
            put((done, exc))
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass

    thread = threading.Thread(target=produce, name="triggerkit-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            item, error = ready.get()
            if error is not None:
                raise error
            if item is done:
                return
            yield item
    finally:
        stop.set()


@dataclass
class SimTelTFDatasetConfig:
    batch_size: int = 32
    # Global caps across all files (None = no cap)
    max_gamma_samples_total: Optional[int] = None
    max_nsb_samples_total: Optional[int] = None
    # Caps of the other event types, {label: cap} (label 2 = proton, 3 = muon; see SimTelTFDataset(extra_files=...))
    max_samples_by_label: Optional[Dict[int, int]] = None

    # Shuffling
    shuffle_files: bool = True
    shuffle_samples: bool = True
    sample_shuffle_buffer: int = 10_000
    seed: int = 1337

    load_ram: bool = False  # If True, load all data into RAM at start (may use lots of memory) but faster training.

    # With load_ram and NO shuffle_samples the cache keeps the order of loading (every gamma file, then the NSB): the first batches of such a split hold one class, and anything
    # that reads only those (``ExactMetrics(batches=300)``, a ``take(N)``) sees no NSB. ``permute_cache=True`` puts the cache in a random order ONCE, with a fixed seed (the same
    # events in the same order at every pass), without shuffling at every epoch. ``TriggerDataset`` sets it for its validation. A shuffled split is always permuted.
    permute_cache: bool = False

    # If True, read from all files in a round-robin/random fashion instead of
    # consuming one file completely before moving to the next. This mixes the files of
    # a window (see interleave_max_concurrent_files), NOT the classes: a file is picked,
    # not a label, so one NSB file among many gamma files is only ~1 draw in 8. With
    # load_ram the cached split is therefore permuted once after loading (see
    # _permute_cached_split); the streaming path (load_ram=False) mixes the classes with
    # interleave_labels (below).
    interleave_files: bool = True

    # With interleave_files, mix the CLASSES too (streaming path, load_ram=False): each draw first picks a label, with a probability proportional to what is left of its
    # cap (an uncapped label counts as the mean of the capped ones), then one of that label's open files. Without it, a file is picked: 6 noise files among 158 shower files
    # give long runs of one class (a training epoch that is mostly protons, then mostly gammas, the NSB only now and then: batches without NSB, an unstable loss).
    interleave_labels: bool = True

    # Cap on how many files (each an AsyncFileOpenerProcess subprocess + Queue)
    # are open at once when interleave_files=True. Previously every file in
    # the gamma+nsb list was opened up front and round-robined forever, so
    # e.g. 40 gamma files + 1 nsb file meant 41 concurrent subprocesses/queues
    # for the whole dataset build. A small rolling window gives essentially
    # the same gamma/nsb mixing (as long as it's >= 2) at a fraction of the
    # concurrent resource footprint; exhausted files are replaced from the
    # backlog as they finish.
    interleave_max_concurrent_files: int = 8

    # Which waveform to use: "r0" or "r1"
    waveform_level: str = "r0"  # "r0" or "r1"

    # If set, keep only this tel_id for the shower files (gamma, proton, muon); 1 is the one telescope of the converted SST-1M files
    gamma_tel_id_only: Optional[int] = 1

    # -------- NEW: gamma filter by n_pe --------
    # Keep gamma only if (n_pe_min < n_pe < n_pe_max), when bounds are set.
    gamma_n_pe_max: Optional[float] = None  # e.g. 350.0
    gamma_n_pe_min: Optional[float] = None
    gamma_skip_if_missing_n_pe: bool = True

    # If True, yield extra scalar features from stat_event dict
    # Emit the simulated Cherenkov image, (P,) photo-electrons per pixel, as a
    # feature alongside the waveform. Off by default: it costs an extra array
    # per event on the queue, and only an auxiliary-target trainer wants it.
    # NSB events carry an all-zero map, which is a valid target rather than a
    # missing one.
    emit_true_image: bool = False
    # Emit the DL1 peak_time, (P,) samples per pixel. Note it is a DL1
    # RECONSTRUCTION, not simulation truth, and it is meaningful only on
    # sufficiently bright pixels: measured on SST-1M gammas, its dispersion
    # inside an event is 0.5-3 samples on pixels above 5 pe but 13 (i.e. uniform
    # noise) if 1-pe pixels are included. Mask it against true_image downstream.
    emit_peak_time: bool = False
    # Emit the noise-free signal of the event, (P, S) ADC per patch and sample, on the time axis of the waveform (HDF5 files converted with
    # ``triggerkit-convert --true-signal``; ``simulation/event/telescope/true_signal``, the ``true_signal_r0_alpha`` column: the sum of the 3 rounded pixels of each patch, before the clip of the FADC stage).
    # A gamma with fewer than 9 stored p.e. has no model signal: zeros. NSB events carry zeros; a shower whose file has no such table is an error.
    emit_true_signal: bool = False
    # ``{label: SourcePlan}``: cut every event to its window HERE, in the reader, before the shuffle (``SourcePlan.static_cut``): the shuffle buffer holds
    # the window and not the whole datacube. Each sample then carries ``window_start`` and ``t_trig`` (int64) as the alignment stage would add them.
    # Only for sources that are not aligned on a trigger (the cut does not depend on the event). ``None``: the events are left whole.
    crop: Optional[Dict[int, Any]] = None
    # A :class:`triggerkit.data.real_noise.RealNoise`: the NSB files are real files read as their pedestal events, and every shower event is merged with one of them
    # when it is read (the signal of the simulation added to the RAW pixels of the real event, then the FADC: see that module). ``None``: the files are read as they are.
    real_noise: Optional[Any] = None
    # Every pass over the dataset repeats exactly the same events, in the same order, with the same NSB rolls (validation): the file order and the interleave are drawn again from ``seed`` at the
    # start of each pass, and the roll of an NSB event is a function of the batch it is in (a stateless draw) instead of a generator that goes on from one pass to the next. False (training):
    # the draws go on, so every epoch sees another order and other rolls.
    reseed_each_pass: bool = False
    include_event_features: bool = True
    # Emit ``file_index`` (int32), the position of the event's source file in ``SimTelTFDataset.file_list``
    # (gamma files, then NSB files, then the extra files by label). Off by default, like the truth maps.
    emit_file_index: bool = False

    # Which scalar keys to include (must exist in your stat_event dict)
    event_feature_keys: Tuple[str, ...] = (
        "n_pe", "ev_time", "energy", "azimuth", "altitude",
        "h_first_int", "xmax", "xcore", "ycore"
    )

    # -------- NEW: NSB augmentation via rolling --------
    # For each NSB sample, yield N additional rolled copies (in addition to the original).
    nsb_skip_original_events: bool = False  # If True, skip the original NSB sample, keep only the rolled copies.
    nsb_roll_copies: int = 0  # N additional samples per NSB telescope-sample
    nsb_roll_axis: int = 1    # axis=1 corresponds to P in [C, P, S]

    # -------- NEW: NSB augmentation via a random per-sample circular pixel roll --------
    # Independent of nsb_roll_copies above (which duplicates samples with a
    # fixed +1,+2,+3... shift -- the same "watermark" rotation sequence for
    # every NSB event in the dataset). This instead gives every NSB row in a
    # batch its own random circular pixel shift, redrawn each time a batch is
    # produced (waveform and pedestal are shifted together so pixel identity
    # stays consistent). No duplication: one NSB event in, one rotated NSB
    # event out. Gamma rows are untouched. Give train/val/test configs
    # different nsb_roll_seed values so their rotations aren't correlated.
    nsb_roll_augment: bool = False
    nsb_roll_seed: int = 1337

    # If you want to repeat forever (useful with steps_per_epoch)
    repeat: bool = True

    # If True, skip samples that error (corrupt event, unexpected shapes, etc.)
    ignore_errors: bool = True


class SimTelTFDataset:
    """
    Streams simtel-derived waveforms into a tf.data.Dataset using:
      - gamma_files => label 1
      - nsb_file(s) => label 0
      - extra_files => the labels of the other event types (2 = proton, 3 = muon), read like the gammas
        (same telescope and n_pe filters), each with its own cap (``config.max_samples_by_label``)

    Pattern 1: one telescope = one training sample.
    """

    def __init__(
        self,
        gamma_files: Sequence[str],
        nsb_files: Union[str, os.PathLike, Sequence[str]],  # can be a single file path
        opener_cls: Callable[..., Any],  # e.g. AsyncFileOpenerProcess
        config: Optional[SimTelTFDatasetConfig] = None,
        extra_files: Optional[Dict[int, Sequence[str]]] = None,
    ):
        # a path, a list/tuple of paths, or None -- always stored as a list of str
        self.gamma_files = normalize_files(gamma_files, name="gamma_files")
        self.nsb_files = normalize_files(nsb_files, name="nsb_files")

        self.extra_files: Dict[int, List[str]] = {}
        for label, files in (extra_files or {}).items():
            if int(label) in (0, 1):
                raise ValueError(f"extra_files labels start at 2 (0 = NSB and 1 = gamma have their own arguments), got {label}")
            self.extra_files[int(label)] = normalize_files(files, name=f"extra_files[{label}]")
        #: every source file, in the order ``features["file_index"]`` refers to
        self.file_list: List[str] = list(self.gamma_files) + list(self.nsb_files) + [
            f for label in sorted(self.extra_files) for f in self.extra_files[label]]
        self._file_index: Dict[str, int] = {}
        for i, f in enumerate(self.file_list):
            self._file_index.setdefault(f, i)

        self.opener_cls = opener_cls
        self.cfg = config or SimTelTFDatasetConfig()
        # the HDF5 files must be readable by the loader: refused here, for the training and for the statistics alike, because the readers below run under ignore_errors and would only
        # skip a file of the old layout (an r0 of 432 patches) with a warning
        from triggerkit.FileIO import layout
        real_nsb = set(self.nsb_files) if self.cfg.real_noise is not None else set()      # read by RealNoiseOpener from their raw r0, the same alpha at both levels: no r1 needed
        for path in self.file_list:
            if str(path).endswith((".h5", ".hdf5")) and os.path.exists(path):
                try:
                    layout.check_file(path, "r0" if path in real_nsb else self.cfg.waveform_level)
                except OSError:
                    pass                    # not an HDF5 file / unreadable: the reader's ignore_errors decides (a FileReadError, or a warning and a skipped file); a ValueError (layout) is raised here
        # quota trackers {label: events still allowed or None} of the RAM loader, set/reset in dataset() (a streaming pass has its own)
        self._quota: Dict[int, Optional[int]] = {}
        #: the files the reader skipped under ignore_errors: {path: {"label", "events" read before the error, "reason"}}
        self.skipped_files: Dict[str, Dict[str, Any]] = {}
        self._labels_present = sorted(
            ([1] if self.gamma_files else []) + ([0] if self.nsb_files else []) + list(self.extra_files))

        if self.cfg.waveform_level not in ("r0", "r1"):
            raise ValueError("config.waveform_level must be 'r0' or 'r1'")

        # Used when load_ram=True to cache all samples in memory.
        self._ram_cache: Optional[Tuple[Dict[str, np.ndarray], np.ndarray]] = None

    # ---------- Public API ----------

    def _reset_quotas(self):
        """Refill the per-label sample quotas.

        Called both when the pipeline is built AND at the start of every pass
        through the streaming generator. The second one matters: tf.data assumes
        a dataset can be iterated more than once (a second epoch, a counting
        pass, a callback taking a sample), but the quotas used to be filled only
        at build time, so any second pass started already exhausted and silently
        yielded nothing -- surfacing much later as "input ran out of data" and a
        zero-step progress bar. Only the load_ram path was immune, because it
        caches everything in RAM.
        """
        self._quota = self._fresh_quotas()

    def _fresh_quotas(self) -> Dict[int, Optional[int]]:
        """``{label: events allowed (None: no cap)}``, full."""
        caps = {1: self.cfg.max_gamma_samples_total, 0: self.cfg.max_nsb_samples_total}
        caps.update(self.cfg.max_samples_by_label or {})
        return {int(label): (None if cap is None else int(cap)) for label, cap in caps.items()}

    @property
    def n_cached_events(self) -> Optional[int]:
        """Events held in RAM once ``dataset()`` has loaded them (``load_ram=True``), else ``None``: what a caller needs to tell Keras how many batches an epoch has."""
        return None if self._ram_cache is None else int(len(self._ram_cache[1]))

    def dataset(self):
        """The ``tf.data`` pipeline of the dataset (TensorFlow, imported here only: nothing else in this module needs it). The numpy way is :meth:`numpy_batches`."""
        import tensorflow as tf

        self._reset_quotas()

        rng = np.random.default_rng(self.cfg.seed)

        file_label_pairs: List[Tuple[str, int]] = (
            [(f, 1) for f in self.gamma_files] +
            [(f, 0) for f in self.nsb_files] +
            [(f, label) for label in sorted(self.extra_files) for f in self.extra_files[label]]
        )

        if self.cfg.load_ram:
            ds = self._dataset_from_ram(file_label_pairs, rng)
            ds = ds.padded_batch(
                self.cfg.batch_size,
                padded_shapes=self._padded_shapes(),
                padding_values=self._padding_values(),
                drop_remainder=False
            )
            ds = self._true_signal_to_float32(ds)
            ds = self._maybe_apply_nsb_roll(ds)
            return ds.prefetch(tf.data.AUTOTUNE)

        infinite_generator = self._stream_factory(file_label_pairs, rng)

        ds = tf.data.Dataset.from_generator(
            infinite_generator,
            output_signature=self._output_signature()
        )

        if self.cfg.ignore_errors:
            # WARNING:tensorflow:From FileOpenerCTAO.py:704: ignore_errors (from tensorflow.python.data.experimental.ops.error_ops) is deprecated and will be removed in a future version.
            # ds = ds.apply(tf.data.experimental.ignore_errors())
            ds = ds.ignore_errors()

        if self.cfg.shuffle_samples:
            ds = ds.shuffle(
                self.cfg.sample_shuffle_buffer,
                seed=self.cfg.seed,
                reshuffle_each_iteration=True
            )

        ds = ds.padded_batch(
            self.cfg.batch_size,
            padded_shapes=self._padded_shapes(),
            padding_values=self._padding_values(),
            drop_remainder=False
        )
        ds = self._true_signal_to_float32(ds)
        ds = self._maybe_apply_nsb_roll(ds)

        return ds.prefetch(tf.data.AUTOTUNE)

    def _stream_factory(self, file_label_pairs=None, rng=None):
        """The generator FUNCTION of the streamed events ``(features, label)``, numpy, one event at a time: the files in their order (or interleaved), the caps, the
        passes (``repeat``). What ``tf.data`` wraps in :meth:`dataset` and what :meth:`numpy_batches` batches itself. Each call of the returned function is one
        iteration over the dataset, with quotas of its own; the file-order draws go on from one iteration to the next (``rng``) unless ``reseed_each_pass``."""
        file_label_pairs = self._file_label_pairs() if file_label_pairs is None else file_label_pairs
        rng = np.random.default_rng(self.cfg.seed) if rng is None else rng

        def one_pass(pairs, pass_rng, quota):
            if self.cfg.interleave_files and self.cfg.interleave_labels:
                yield from self._label_interleaved_files(pairs, pass_rng, quota)
            elif self.cfg.interleave_files:
                yield from self._interleaved_files(pairs, pass_rng, quota)
            else:
                for filepath, label in pairs:
                    yield from self._iter_one_file(filepath, label, pass_rng, quota)

        def infinite_generator() -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
            # every pass starts from full quotas of ITS OWN, so the stream is re-iterable, and two iterators open at the same time (the
            # training epoch and a callback that takes a sample, with prefetching) do not eat each other's events
            quota = self._fresh_quotas()
            pass_rng = np.random.default_rng(self.cfg.seed) if self.cfg.reseed_each_pass else rng      # validation: the same draws at every pass, so a capped subset is the same
            while True:
                if self._quotas_exhausted(quota):
                    break
                pairs = list(file_label_pairs)
                if self.cfg.shuffle_files:
                    pass_rng.shuffle(pairs)

                yielded = 0
                stream = one_pass(pairs, pass_rng, quota)
                try:
                    for item in stream:
                        yielded += 1
                        yield item
                finally:
                    stream.close()          # an abandoned stream closes its open file (and its reader process) now

                if not self.cfg.repeat:
                    break
                if self._quotas_exhausted(quota):
                    break
                if yielded == 0:
                    # with repeat=True a pass that gives nothing (every file failed under ignore_errors, or the filters keep no event) would
                    # start again forever without a word
                    warnings.warn(f"a whole pass over the {len(pairs)} file(s) gave no event (every file failed or the filters keep none of its "
                                  "events): the stream ends here instead of starting again forever", RuntimeWarning, stacklevel=2)
                    break

        return infinite_generator

    def numpy_batches(self):
        """Iterate the dataset as numpy batches ``(features, labels)``, without ``tf.data``: the same events in the same order as :meth:`dataset` (same files, caps,
        interleave and passes), in batches of ``batch_size`` (the last one can be short). For the statistics, and for a loader that is not TensorFlow's.

        Every feature has the type :meth:`dataset` gives it. Events of different shapes in a batch are padded to the largest, as ``padded_batch`` does.
        ``shuffle_samples`` shuffles in a buffer of ``sample_shuffle_buffer`` events and ``nsb_roll_augment`` rolls the NSB rows: the draws are numpy's, not
        TensorFlow's (the same statistics, not the same numbers). With ``ignore_errors`` a reader that fails ends the stream with a warning (``tf.data`` ended
        it without a word); without it the error is raised as it is.
        """
        if self.cfg.load_ram:
            yield from self._numpy_batches_from_ram()
            return
        self._reset_quotas()
        stream = self._stream_factory()
        dtypes, padding = self._numpy_dtypes(), self._numpy_padding()
        batch_size = int(self.cfg.batch_size)

        def events():
            generator = stream()
            try:
                yield from generator
            except Exception as exc:
                if not self.cfg.ignore_errors:
                    raise
                warnings.warn(f"ignore_errors=True: the stream ends on {type(exc).__name__}: {exc}", RuntimeWarning, stacklevel=2)
            finally:
                generator.close()

        def shuffled(items):
            if not self.cfg.shuffle_samples:
                yield from items
                return
            draw, buffer = np.random.default_rng(self.cfg.seed), []
            for item in items:
                if len(buffer) < int(self.cfg.sample_shuffle_buffer):
                    buffer.append(item)
                    continue
                k = int(draw.integers(len(buffer)))
                out, buffer[k] = buffer[k], item
                yield out
            draw.shuffle(buffer)
            yield from buffer

        def stack(values, key):
            arrays = [np.asarray(v, dtype=dtypes[key]) for v in values]
            shapes = {a.shape for a in arrays}
            if len(shapes) == 1:
                return np.stack(arrays)
            largest = tuple(max(shape[d] for shape in shapes) for d in range(arrays[0].ndim))
            out = np.full((len(arrays),) + largest, padding[key], dtype=dtypes[key])
            for row, a in enumerate(arrays):
                out[(row,) + tuple(slice(0, n) for n in a.shape)] = a
            return out

        def batch(rows, index):
            features = {key: stack([f[key] for f, _ in rows], key) for key in dtypes if key != "label"}
            labels = np.asarray([label for _, label in rows], dtype=dtypes["label"])
            if self.cfg.emit_true_signal:
                features["true_signal"] = features["true_signal"].astype(np.float32)
            if self.cfg.nsb_roll_augment:
                from triggerkit.data.keras_dataset import nsb_roll

                features, labels = nsb_roll(features, labels, np.random.default_rng([int(self.cfg.nsb_roll_seed), index]))
            return features, labels

        rows, index = [], 0
        for item in shuffled(events()):
            rows.append(item)
            if len(rows) == batch_size:
                yield batch(rows, index)
                rows, index = [], index + 1
        if rows:
            yield batch(rows, index)

    def _numpy_batches_from_ram(self):
        """:meth:`numpy_batches` of a split read into RAM (``load_ram``): the cached events, in their order or (``shuffle_samples``) in a new random order of the
        whole split at every pass; ``repeat`` goes on for ever. The NSB roll draws again at every pass unless ``reseed_each_pass``."""
        from triggerkit.data.keras_dataset import nsb_roll

        features, labels = self.ram_arrays()
        n, size = len(labels), int(self.cfg.batch_size)
        while True:
            count = self.__dict__.get("_numpy_passes", 0)
            self._numpy_passes = count + 1
            order = np.random.default_rng([int(self.cfg.seed), count]).permutation(n) if self.cfg.shuffle_samples else None
            for index, start in enumerate(range(0, n, size)):
                rows = slice(start, min(start + size, n)) if order is None else np.sort(order[start:start + size])
                batch = {key: (value[rows].copy() if order is None else value[rows]) for key, value in features.items()}      # a copy: the roll writes in place
                batch_labels = labels[rows].copy()
                if self.cfg.emit_true_signal:
                    batch["true_signal"] = batch["true_signal"].astype(np.float32)
                if self.cfg.nsb_roll_augment:
                    drawn = 0 if self.cfg.reseed_each_pass else count
                    batch, batch_labels = nsb_roll(batch, batch_labels, np.random.default_rng([int(self.cfg.nsb_roll_seed), drawn, index]))
                yield batch, batch_labels
            if not self.cfg.repeat:
                return

    def _numpy_dtypes(self):
        """``{feature: numpy dtype}`` (and ``"label"``) of an event: the types of :meth:`_output_signature`."""
        dtypes = {"waveform": np.uint16, "pedestal": np.int32, "n_pe": np.float32, "event_id": np.int64, "tel_id": np.int32}
        if self.cfg.emit_file_index:
            dtypes["file_index"] = np.int32
        if self.cfg.emit_true_image:
            dtypes["true_image"] = np.float32
        if self.cfg.emit_peak_time:
            dtypes["peak_time"] = np.float32
        if self.cfg.emit_true_signal:
            dtypes["true_signal"] = np.float16
        if self.cfg.crop is not None:
            dtypes["window_start"] = dtypes["t_trig"] = np.int64
        if self.cfg.include_event_features:
            for key in self.cfg.event_feature_keys:
                dtypes[key] = np.float32
        dtypes["label"] = np.int32
        return dtypes

    def _numpy_padding(self):
        """``{feature: value}`` a shorter event is padded with in a batch: the values of :meth:`_padding_values`."""
        padding = {key: 0 for key in self._numpy_dtypes()}
        padding.update({"n_pe": -1.0, "event_id": -1, "tel_id": -1, "file_index": -1, "window_start": -1, "t_trig": -1})
        return padding

    def _true_signal_to_float32(self, ds):
        """The true signal travels and is shuffled as float16 (what the file stores); the batches the models see are float32."""
        if not self.cfg.emit_true_signal:
            return ds

        def to_float32(features, label):
            return {**features, "true_signal": tf.cast(features["true_signal"], tf.float32)}, label

        return ds.map(to_float32)

    def _zeros_signal(self, shape) -> np.ndarray:
        """The all-zero true signal of the NSB, one read-only array per shape (it was allocated again for every NSB event)."""
        cache = self.__dict__.setdefault("_zeros_cache", {})
        shape = tuple(shape)
        if shape not in cache:
            zeros = np.zeros(shape, dtype=np.float16)
            zeros.flags.writeable = False
            cache[shape] = zeros
        return cache[shape]

    def _maybe_apply_nsb_roll(self, ds):
        """Give each NSB row a fresh, independent random pixel-index rotation.

        Runs after padded_batch so the shift is drawn per batch (not once for
        the whole dataset like nsb_roll_copies' fixed +1,+2,+3... sequence),
        and per row within the batch, so two NSB events in the same batch get
        different rotations. tf.random.Generator.from_seed makes the sequence
        of draws reproducible for a given nsb_roll_seed across runs, while
        still varying batch to batch within one run.
        """
        if not self.cfg.nsb_roll_augment:
            return ds
        rng = tf.random.Generator.from_seed(self.cfg.nsb_roll_seed)

        def _roll_batch(features, label):
            wf = features["waveform"]   # (B, C, P, S)
            ped = features["pedestal"]  # (B, P)
            P = tf.shape(wf)[2]
            B = tf.shape(wf)[0]

            # One random shift per row; same shift applied to waveform and
            # pedestal so a pixel's ADC trace and its pedestal move together.
            if self.cfg.reseed_each_pass:
                # a stateless draw keyed by the batch (its event ids), so that every pass gives the same shifts to the same batch
                key = tf.cast(tf.math.floormod(tf.reduce_sum(features["event_id"]), 2_000_003), tf.int32)
                shifts = tf.random.stateless_uniform((B,), seed=tf.stack([tf.constant(int(self.cfg.nsb_roll_seed) % 2_000_003, tf.int32), key]), minval=0, maxval=P, dtype=tf.int32)
            else:
                shifts = rng.uniform((B,), minval=0, maxval=P, dtype=tf.int32)
            is_nsb = tf.equal(label, 0)
            # a gamma row gets the identity permutation: one gather per array does the job of "gather the rolled copy, then pick it with
            # tf.where", which copied every array (the waveform and the maps) twice
            roll_idx = tf.math.floormod(tf.range(P)[None, :] - shifts[:, None], P)  # (B, P)
            roll_idx = tf.where(is_nsb[:, None], roll_idx, tf.range(P)[None, :])

            features = dict(features)
            features["waveform"] = tf.gather(wf, roll_idx, axis=2, batch_dims=1)
            features["pedestal"] = tf.gather(ped, roll_idx, batch_dims=1)

            # Any per-pixel truth map must follow the same permutation, or it
            # desynchronises from the waveform. NSB carries an all-zero map so
            # this is numerically a no-op today, but it keeps the maps correct
            # if the roll is ever applied to gammas too.
            for key in ("true_image", "peak_time", "true_signal"):
                if key in features:
                    features[key] = tf.gather(features[key], roll_idx, batch_dims=1)       # axis 1 = pixels, also for the (B, P, S) true signal
            return features, label

        # Sequential on purpose: the seeded Generator is stateful, so parallel
        # calls would draw in a nondeterministic order and break the
        # "reproducible for a given nsb_roll_seed" guarantee above.
        return ds.map(_roll_batch, num_parallel_calls=1)

    # ---------- Internals ----------

    @staticmethod
    def _to_float_or_nan(v: Any) -> float:
        try:
            a = np.asarray(v)
            if a.size == 0:
                return float("nan")
            return float(a.reshape(-1)[0])
        except Exception:
            return float("nan")

    def _passes_gamma_n_pe_filter(self, sd: Dict[str, Any]) -> bool:
        # If no bounds set, always pass.
        if self.cfg.gamma_n_pe_max is None and self.cfg.gamma_n_pe_min is None:
            return True

        n_pe = self._to_float_or_nan(sd.get("n_pe", float("nan")))
        if np.isnan(n_pe):
            return not self.cfg.gamma_skip_if_missing_n_pe

        if self.cfg.gamma_n_pe_max is not None and not (n_pe < float(self.cfg.gamma_n_pe_max)):
            return False
        if self.cfg.gamma_n_pe_min is not None and not (n_pe > float(self.cfg.gamma_n_pe_min)):
            return False
        return True

    def _interleaved_files(
        self,
        pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
        quota: Optional[Dict[int, Optional[int]]] = None,
    ) -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        """
        Pull samples from multiple files in a random round-robin fashion to avoid
        long stretches of a single label, while keeping at most
        interleave_max_concurrent_files open (each open file is a live
        AsyncFileOpenerProcess subprocess + Queue) instead of opening every
        file in `pairs` at once. Exhausted files are replaced from the backlog
        as they finish, so the active window stays roughly constant.
        """
        max_active = max(1, int(self.cfg.interleave_max_concurrent_files))
        backlog = list(pairs)
        active_streams: List[Iterator] = []

        def _refill():
            while backlog and len(active_streams) < max_active:
                fp, lbl = backlog.pop(0)
                active_streams.append(self._iter_one_file(fp, lbl, rng, quota))

        _refill()
        try:
            while active_streams:
                if self._quotas_exhausted(quota):
                    break
                idx = int(rng.integers(len(active_streams))) if len(active_streams) > 1 else 0
                try:
                    yield next(active_streams[idx])
                except StopIteration:
                    active_streams.pop(idx)
                    _refill()
        finally:
            # Deterministically close any streams left open (quota exhausted,
            # or this generator itself abandoned early) instead of leaving
            # their subprocess+Queue cleanup to whenever the GC gets to them.
            # close() throws GeneratorExit at the suspended yield inside each
            # stream's `with self.opener_cls(...) as fo:`, which runs its
            # __exit__ right away.
            for stream in active_streams:
                stream.close()

    def _label_interleaved_files(
        self,
        pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
        quota: Optional[Dict[int, Optional[int]]] = None,
    ) -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        """Like :meth:`_interleaved_files`, but the next event comes from a label drawn with a probability proportional to what is left of its cap, then from one of the open
        files of that label (at most ``interleave_max_concurrent_files`` open in all, shared among the labels). A label whose files are all read, or whose cap is used up, leaves
        the draw; the pass ends when none is left."""
        by_label: Dict[int, List[str]] = {}
        for filepath, label in pairs:
            by_label.setdefault(int(label), []).append(filepath)
        per_label = max(1, int(self.cfg.interleave_max_concurrent_files) // max(1, len(by_label)))
        backlog = {label: list(files) for label, files in by_label.items()}
        active: Dict[int, List[Iterator]] = {label: [] for label in by_label}

        def _refill(label):
            while backlog[label] and len(active[label]) < per_label:
                active[label].append(self._iter_one_file(backlog[label].pop(0), label, rng, quota))

        for label in by_label:
            _refill(label)
        try:
            while True:
                if self._quotas_exhausted(quota):
                    break
                labels = [label for label in active if active[label] and not self._quota_exhausted_label(label, quota)]
                if not labels:
                    break
                remaining = [(quota or {}).get(label) for label in labels]
                known = [r for r in remaining if r is not None]
                fallback = float(np.mean(known)) if known else 1.0
                weights = np.array([float(fallback if r is None else r) for r in remaining])
                label = labels[int(rng.choice(len(labels), p=weights / weights.sum()))] if len(labels) > 1 else labels[0]
                idx = int(rng.integers(len(active[label]))) if len(active[label]) > 1 else 0
                try:
                    yield next(active[label][idx])
                except StopIteration:
                    active[label].pop(idx)
                    _refill(label)
        finally:
            for streams in active.values():
                for stream in streams:
                    stream.close()

    def _one_pass_stream(
        self,
        pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
    ) -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        if self.cfg.interleave_files:
            return iter(self._interleaved_files(pairs, rng))

        def sequential():
            for filepath, label in pairs:
                if self._quota_exhausted_label(label) and self._quotas_exhausted():
                    break
                yield from self._iter_one_file(filepath, label, rng)

        return iter(sequential())

    def _load_all_into_memory(
        self,
        pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        feat_lists: Dict[str, List[np.ndarray]] = {}
        labels: List[np.ndarray] = []

        stream = self._one_pass_stream(pairs, rng)
        while True:
            try:
                features, label = next(stream)
            except StopIteration:
                break
            except Exception:
                if self.cfg.ignore_errors:
                    continue
                raise

            for k, v in features.items():
                feat_lists.setdefault(k, []).append(np.array(v))
            labels.append(np.array(label, dtype=np.int32))

        if not labels:
            return {}, np.array([], dtype=np.int32)

        feat_arrays: Dict[str, np.ndarray] = {}
        for k, vals in feat_lists.items():
            try:
                feat_arrays[k] = np.stack(vals, axis=0)
            except ValueError as exc:
                raise ValueError(
                    f"Inconsistent shapes for feature '{k}' while using load_ram; "
                    "disable load_ram or ensure fixed shapes."
                ) from exc

        labels_arr = np.array(labels, dtype=np.int32)
        return feat_arrays, labels_arr

    def _permute_cached_split(
        self,
        feat_arrays: Dict[str, np.ndarray],
        labels_arr: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Put the cached events in a random order, once, right after loading.

        ``interleave_files`` only mixes the files of a window of ``interleave_max_concurrent_files``
        open files, one event at a time, and a file is picked, not a class. With a single NSB file
        among many gamma files the NSB is 1 draw out of 8 while the gamma files last (about 87%
        gamma), then the rest of the epoch is pure NSB. The cache is stored in that order, and the
        ``sample_shuffle_buffer`` shuffle below only mixes neighbours inside its window, so it cannot
        undo it: a model sees blocks of one class and drifts with the block instead of learning.
        Permuting the cached arrays here is cheap in memory (one array copy at a time, no giant
        shuffle buffer) and the buffer shuffle then keeps reshuffling locally at every epoch.

        A split that is not shuffled is permuted only with ``permute_cache`` (the validation of ``TriggerDataset``): its cache would otherwise keep the order of loading (the
        gammas, then the NSB), and its first batches would hold no negative.
        """
        perm = np.random.default_rng(self.cfg.seed + 1).permutation(len(labels_arr))
        for k in list(feat_arrays):
            feat_arrays[k] = feat_arrays[k][perm]
        return feat_arrays, labels_arr[perm]

    def _file_label_pairs(self) -> List[Tuple[str, int]]:
        """Every source file with its label, in the order ``dataset()`` reads them."""
        return ([(f, 1) for f in self.gamma_files] + [(f, 0) for f in self.nsb_files] +
                [(f, label) for label in sorted(self.extra_files) for f in self.extra_files[label]])

    def _ensure_ram_cache(
        self,
        file_label_pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """The split as numpy arrays ``(features, labels)``, read once (``load_ram``) and kept: the cache of the ``tf.data`` path and of ``ram_arrays``."""
        # ensure quotas exist when dataset() was bypassed (defensive)
        if not self._quota:
            self._reset_quotas()

        pairs = list(file_label_pairs)
        if self.cfg.shuffle_files:
            rng.shuffle(pairs)

        if self._ram_cache is None:
            feat_arrays, labels_arr = self._load_all_into_memory(pairs, rng)
            if labels_arr.size == 0:
                raise ValueError(
                    "No samples loaded into RAM; check input files, filters, or disable load_ram."
                )
            if self.cfg.shuffle_samples or self.cfg.permute_cache:
                feat_arrays, labels_arr = self._permute_cached_split(feat_arrays, labels_arr)
            self._ram_cache = (feat_arrays, labels_arr)
        return self._ram_cache

    def ram_arrays(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """The split as numpy arrays ``(features, labels)`` (``load_ram=True``): the same events, in the same order, as the cache ``dataset()`` builds, without any
        ``tf.data``. For a loader that is not TensorFlow's (:mod:`triggerkit.data.keras_dataset`)."""
        if not self.cfg.load_ram:
            raise ValueError("ram_arrays() reads the whole split into memory: it needs config.load_ram=True")
        self._reset_quotas()
        return self._ensure_ram_cache(self._file_label_pairs(), np.random.default_rng(self.cfg.seed))

    def _dataset_from_ram(
        self,
        file_label_pairs: List[Tuple[str, int]],
        rng: np.random.Generator,
    ):
        import tensorflow as tf

        feat_arrays, labels_arr = self._ensure_ram_cache(file_label_pairs, rng)
        # host memory on purpose: with a GPU visible, the default placement copies the whole
        # cached split to the device as one constant and runs out of GPU memory on large splits
        with tf.device("/CPU:0"):
            ds = tf.data.Dataset.from_tensor_slices((feat_arrays, labels_arr))

        if self.cfg.repeat:
            ds = ds.repeat()

        if self.cfg.shuffle_samples:
            ds = ds.shuffle(
                self.cfg.sample_shuffle_buffer,
                seed=self.cfg.seed,
                reshuffle_each_iteration=True
            )

        return ds

    def _iter_one_file(
        self,
        simtel_file: str,
        label: int,
        rng: np.random.Generator,
        quota: Optional[Dict[int, Optional[int]]] = None,
    ) -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        """Stream one file; a file that cannot be read costs only itself.

        A generator that raises is dead, and tf.data (or the RAM loader) would
        then end the WHOLE dataset. So a FileReadError is confined here: with
        ignore_errors the rest of that file is skipped (the opener already
        warned loudly) and the other files keep streaming; otherwise it raises.

        A skipped file is recorded in ``self.skipped_files`` ``{path: {"label", "events", "reason"}}``, ``events`` being the events it gave
        before the error (the rolled NSB copies of an event count once): the statistics take it out of their denominators.
        """
        events, last = 0, None
        try:
            for item in self._iter_one_file_unguarded(simtel_file, label, rng, quota):
                key = (int(item[0]["event_id"]), int(item[0]["tel_id"]))
                if key != last:
                    events, last = events + 1, key
                yield item
        except FileReadError as exc:
            if not self.cfg.ignore_errors:
                raise
            self.skipped_files[simtel_file] = {"label": int(label), "events": events, "reason": str(exc).splitlines()[0]}
            warnings.warn(
                f"ignore_errors=True: skipping the unread rest of {simtel_file!r} "
                f"and continuing with the other files ({str(exc).splitlines()[0]})",
                RuntimeWarning, stacklevel=2)
        except Exception as exc:
            # any other error would kill the generator, and tf.data's ignore_errors would then end the whole dataset WITHOUT a word: say it, and skip only this file
            if not self.cfg.ignore_errors:
                raise
            self.skipped_files[simtel_file] = {"label": int(label), "events": events, "reason": f"{type(exc).__name__}: {exc}".splitlines()[0]}
            warnings.warn(
                f"ignore_errors=True: unexpected {type(exc).__name__} while reading {simtel_file!r}, skipping the rest of this file and continuing with "
                f"the other files: {exc}",
                RuntimeWarning, stacklevel=2)

    def _iter_one_file_unguarded(
        self,
        simtel_file: str,
        label: int,
        rng: np.random.Generator,
        quota: Optional[Dict[int, Optional[int]]] = None,
    ) -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        # bail out early if this label quota is already exhausted
        if self._quota_exhausted_label(label, quota):
            return

        # This is the only opener_cls call site that knows upfront exactly what
        # it needs (one waveform level, never dl0/dl1/true_image -- see below),
        # so it's the only one that opts into AsyncFileOpenerProcess's payload
        # trimming; the other TriggerChain call sites keep the untrimmed default.
        merging = self.cfg.real_noise is not None
        merged_shower = merging and label != 0                                                      # a shower event added to a real noise event
        opener_kwargs = {}                                                                          # only passed when asked: other opener_cls keep working
        if merged_shower:
            # the signal comes from the file at the pixel level: the true signal per pixel (true-signal), or the raw waveform of a noise-free simulation (r0); the feature
            # "true_signal" is then the merged signal, computed here, not read
            if self.cfg.real_noise.signal == "true-signal":
                opener_kwargs["keep_true_signal_r0"] = True
            else:
                opener_kwargs["raw_waveform"] = True
        elif not (merging and label == 0) and self.cfg.emit_true_signal:
            opener_kwargs["keep_true_signal"] = True
        opener_cls = self.opener_cls
        if merging and label == 0:
            from triggerkit.data.real_noise import RealNoiseOpener
            opener_cls = RealNoiseOpener                  # the NSB files are real files: their pedestal events
        if getattr(opener_cls, "accepts_native_waveform", False):
            opener_kwargs["native_waveform"] = True        # the waveform is cast to uint16 below: no need to send it as float32
        tel_filter = int(self.cfg.gamma_tel_id_only) if label != 0 and self.cfg.gamma_tel_id_only is not None else None
        tels_seen, tel_kept = set(), False                 # a telescope filter that matches nothing in the file must not drop its showers silently
        with opener_cls(
            simtel_file,
            waveform_level=self.cfg.waveform_level,
            keep_dl0=False,
            keep_dl1=False,
            keep_true_image=bool(self.cfg.emit_true_image),
            keep_peak_time=bool(self.cfg.emit_peak_time),
            **opener_kwargs,
        ) as fo:
            for (
                tel_ids_list, wf_r0_list, wf_r1_list, dl0_list, dl1_list, true_image_list,
                peak_time_list, pedestal_per_sample_list, event_stat_list, i_event
            ) in fo:
                if self._quota_exhausted_label(label, quota):
                    break

                if not event_stat_list:
                    continue

                stats_by_tel: Dict[int, Dict[str, Any]] = {}
                for d in event_stat_list:
                    if isinstance(d, dict) and "telescope" in d:
                        try:
                            stats_by_tel[int(d["telescope"])] = d
                        except Exception:
                            pass

                ev0 = event_stat_list[0] if isinstance(event_stat_list[0], dict) else {}
                event_id = np.int64(ev0.get("event_id", -1))

                wf_list = wf_r0_list if self.cfg.waveform_level == "r0" else wf_r1_list
                ped_list = pedestal_per_sample_list

                ti_list = true_image_list if self.cfg.emit_true_image else None
                pt_list = peak_time_list if self.cfg.emit_peak_time else None
                for i_tel, (tel_id, wf, ped) in enumerate(
                        zip(tel_ids_list, wf_list, ped_list)):
                    tel_id_i = int(tel_id)

                    # tel_id filter of the shower types (gamma, proton, muon), not of the NSB
                    if tel_filter is not None:
                        tels_seen.add(tel_id_i)
                        if tel_id_i != tel_filter:
                            continue
                        tel_kept = True

                    sd = stats_by_tel.get(tel_id_i, ev0)

                    # -------- NEW: gamma filter by n_pe --------
                    if label != 0 and not self._passes_gamma_n_pe_filter(sd):
                        continue

                    x = np.asarray(wf, dtype=np.uint16)

                    # Normalize waveform shape to [C, P, S]
                    # C = channels, P = pixels, S = samples
                    if x.ndim == 2:
                        x = x[None, ...]
                    elif x.ndim != 3:
                        raise ValueError(f"Unexpected waveform ndim={x.ndim}, shape={x.shape}")

                    merged_signal = None
                    if merged_shower:
                        # the simulated gamma on a real pedestal event: the waveform is the merged alpha, the true signal the gamma alone in that window
                        try:
                            merged = self.cfg.real_noise.merge(simtel_file, event_id, x, sd.get("true_signal_r0"), sd.get("r0_pedestal"))
                        except ValueError as exc:
                            raise FileReadError(f"{simtel_file!r}: {exc}") from exc
                        if merged is None:
                            continue
                        x, merged_signal = merged
                        ped = None                                  # the pedestal of the simulation is not the one of the real event: the merged alpha is already subtracted

                    if ped is None:
                        ped = np.zeros(x.shape[1], dtype=np.float32)  # assume shape [C, P, S] -> ped per pixel
                    ped_arr = np.array(ped, dtype=np.int32)

                    ti_arr = None
                    if self.cfg.emit_true_image:
                        # NSB has no shower: an all-zero map is the right target,
                        # not a missing one.
                        n_pix = x.shape[1]
                        if ti_list is not None and i_tel < len(ti_list) \
                                and ti_list[i_tel] is not None:
                            ti_arr = np.asarray(ti_list[i_tel], dtype=np.float32)
                        if ti_arr is None or ti_arr.shape != (n_pix,):
                            ti_arr = np.zeros(n_pix, dtype=np.float32)
                        # ctapipe writes a NEGATIVE sentinel (-3 in the SST-1M
                        # bias-curve files) when there is no simulated image, and
                        # it has the right shape so it flows straight through.
                        # Clamping to zero is the physical truth for NSB -- no
                        # Cherenkov photons -- and stops the auxiliary task from
                        # being trained to predict the sentinel on a whole class.
                        np.maximum(ti_arr, 0.0, out=ti_arr)

                    pt_arr = None
                    if self.cfg.emit_peak_time:
                        n_pix = x.shape[1]
                        if pt_list is not None and i_tel < len(pt_list) \
                                and pt_list[i_tel] is not None:
                            pt_arr = np.asarray(pt_list[i_tel], dtype=np.float32)
                        if pt_arr is None or pt_arr.shape != (n_pix,):
                            pt_arr = np.zeros(n_pix, dtype=np.float32)
                        if merged_signal is not None:                  # a merged row: the peak of the simulation's own waveform is not where the shifted signal sits, take it from the merged waveform
                            pt_arr = np.argmax(x[0], axis=-1).astype(np.float32)

                    ts_arr = None
                    if self.cfg.emit_true_signal:
                        ts_arr = merged_signal if merged_signal is not None else sd.get("true_signal")
                        if ts_arr is None:
                            if label != 0:
                                raise FileReadError(f"{simtel_file!r}: no simulation/event/telescope/true_signal table for tel {tel_id_i}: convert the file with `triggerkit-convert --true-signal`")
                            ts_arr = self._zeros_signal(x.shape[1:])          # NSB: no shower, zeros (one read-only array for all the events)
                        # float16 as the file stores it: half the memory in the queue and in the shuffle buffer; the batch is float32 (see dataset())
                        ts_arr = np.asarray(ts_arr, dtype=np.float16)
                        if ts_arr.shape != x.shape[1:]:
                            raise FileReadError(f"{simtel_file!r}: true signal {ts_arr.shape} against waveform {x.shape[1:]} (patches, samples)")

                    cut = None
                    if self.cfg.crop is not None:
                        # the window of this source, taken before the shuffle (a shorter event in its buffer)
                        plan = self.cfg.crop.get(int(label))
                        try:
                            cut = plan.static_cut(x.shape[2]) if plan is not None else (0, x.shape[2], -1)
                        except ValueError as exc:
                            raise FileReadError(f"{simtel_file!r}: {exc}") from exc
                        start, length, _ = cut
                        if length != x.shape[2]:
                            x = np.ascontiguousarray(x[..., start:start + length])
                            if ts_arr is not None:
                                ts_arr = np.ascontiguousarray(ts_arr[:, start:start + length])

                    def make_features(wf_arr: np.ndarray, ped_vec: np.ndarray,
                                      ti_vec: np.ndarray = None,
                                      pt_vec: np.ndarray = None,
                                      ts_vec: np.ndarray = None) -> Dict[str, np.ndarray]:
                        features: Dict[str, np.ndarray] = {
                            "waveform": wf_arr,
                            "pedestal": ped_vec,
                            "event_id": np.array(event_id, dtype=np.int64),
                            "n_pe": np.array(sd.get("n_pe", -1), dtype=np.float32),
                            "tel_id": np.array(tel_id_i, dtype=np.int32),
                        }
                        if self.cfg.emit_file_index:
                            features["file_index"] = np.array(self._file_index.get(simtel_file, -1), dtype=np.int32)
                        if cut is not None:
                            features["window_start"] = np.array(cut[0], dtype=np.int64)
                            features["t_trig"] = np.array(cut[2], dtype=np.int64)
                        if self.cfg.emit_true_image:
                            features["true_image"] = (
                                ti_arr if ti_vec is None else ti_vec)
                        if self.cfg.emit_peak_time:
                            features["peak_time"] = (
                                pt_arr if pt_vec is None else pt_vec)
                        if self.cfg.emit_true_signal:
                            features["true_signal"] = ts_arr if ts_vec is None else ts_vec
                        if self.cfg.include_event_features:
                            for k in self.cfg.event_feature_keys:
                                v = sd.get(k, -1.0)
                                features[k] = np.array(v, dtype=np.float32)
                        return features

                    y = np.array(label, dtype=np.int32)
                
                    # Yield original
                    if label != 0:  # a shower (gamma, proton, muon)
                        if self._consume_quota(label, quota):
                            yield make_features(x, ped_arr), y
                    else:
                        if not self.cfg.nsb_skip_original_events and self._consume_quota(label, quota):
                            yield make_features(x, ped_arr), y

                    if label == 0 and self.cfg.nsb_roll_copies > 0:
                        n = int(self.cfg.nsb_roll_copies)
                        wf_aug = x
                        ped_aug = ped_arr
                        # print(ped_aug.shape) # (1296,)
                        # print(wf_aug.shape)  # (1,1296,50) -> (batch, pixels, samples)
                        ti_aug, pt_aug, ts_aug = ti_arr, pt_arr, ts_arr
                        for i in range(n):
                            wf_aug = np.roll(wf_aug, shift=1, axis=int(self.cfg.nsb_roll_axis)).copy()
                            ped_aug = np.roll(ped_aug, shift=1, axis=0).copy()
                            # the truth map must follow the pixels, otherwise it
                            # desynchronises from the waveform as soon as the
                            # augmentation is on
                            if ti_aug is not None:
                                ti_aug = np.roll(ti_aug, shift=1, axis=0).copy()
                            if pt_aug is not None:
                                pt_aug = np.roll(pt_aug, shift=1, axis=0).copy()
                            if ts_aug is not None:
                                ts_aug = np.roll(ts_aug, shift=1, axis=0).copy()
                            if self._consume_quota(label, quota):
                                yield make_features(wf_aug, ped_aug, ti_aug, pt_aug, ts_aug), y
                            else:
                                break

                if self._quota_exhausted_label(label, quota):
                    break
        if tel_filter is not None and tels_seen and not tel_kept:
            warnings.warn(
                f"{simtel_file!r}: no event of telescope {tel_filter} (tel_id_only / gamma_tel_id_only), the file holds telescope(s) {sorted(tels_seen)}: "
                f"none of its showers is read", RuntimeWarning, stacklevel=2)

    def _output_signature(self):
        feat = {
            "waveform": tf.TensorSpec(shape=(None, None, None), dtype=tf.uint16),
            "pedestal": tf.TensorSpec(shape=(None,), dtype=tf.int32),
            "n_pe": tf.TensorSpec(shape=(), dtype=tf.float32),
            "event_id": tf.TensorSpec(shape=(), dtype=tf.int64),
            "tel_id": tf.TensorSpec(shape=(), dtype=tf.int32),
        }
        if self.cfg.emit_file_index:
            feat["file_index"] = tf.TensorSpec(shape=(), dtype=tf.int32)
        if self.cfg.emit_true_image:
            feat["true_image"] = tf.TensorSpec(shape=(None,), dtype=tf.float32)
        if self.cfg.emit_peak_time:
            feat["peak_time"] = tf.TensorSpec(shape=(None,), dtype=tf.float32)
        if self.cfg.emit_true_signal:
            feat["true_signal"] = tf.TensorSpec(shape=(None, None), dtype=tf.float16)          # float32 once batched
        if self.cfg.crop is not None:
            feat["window_start"] = tf.TensorSpec(shape=(), dtype=tf.int64)
            feat["t_trig"] = tf.TensorSpec(shape=(), dtype=tf.int64)
        if self.cfg.include_event_features:
            for k in self.cfg.event_feature_keys:
                feat[k] = tf.TensorSpec(shape=(), dtype=tf.float32)

        return (feat, tf.TensorSpec(shape=(), dtype=tf.int32))

    def _padded_shapes(self):
        feat_shapes = {
            "waveform": [None, None, None],
            "pedestal": [None],
            "n_pe": [],
            "event_id": [],
            "tel_id": [],
        }
        if self.cfg.emit_file_index:
            feat_shapes["file_index"] = []
        if self.cfg.emit_true_image:
            feat_shapes["true_image"] = [None]
        if self.cfg.emit_peak_time:
            feat_shapes["peak_time"] = [None]
        if self.cfg.emit_true_signal:
            feat_shapes["true_signal"] = [None, None]
        if self.cfg.crop is not None:
            feat_shapes["window_start"] = []
            feat_shapes["t_trig"] = []
        if self.cfg.include_event_features:
            for k in self.cfg.event_feature_keys:
                feat_shapes[k] = []
        return (feat_shapes, [])

    def _padding_values(self):
        feat_vals = {
            "waveform": tf.constant(0, tf.uint16),
            "pedestal": tf.constant(0, tf.int32),
            "n_pe": tf.constant(-1.0, tf.float32),
            "event_id": tf.constant(-1, tf.int64),
            "tel_id": tf.constant(-1, tf.int32),
        }
        if self.cfg.emit_file_index:
            feat_vals["file_index"] = tf.constant(-1, tf.int32)
        if self.cfg.emit_true_image:
            feat_vals["true_image"] = tf.constant(0.0, tf.float32)
        if self.cfg.emit_peak_time:
            feat_vals["peak_time"] = tf.constant(0.0, tf.float32)
        if self.cfg.emit_true_signal:
            feat_vals["true_signal"] = tf.constant(0.0, tf.float16)
        if self.cfg.crop is not None:
            feat_vals["window_start"] = tf.constant(-1, tf.int64)
            feat_vals["t_trig"] = tf.constant(-1, tf.int64)
        if self.cfg.include_event_features:
            for k in self.cfg.event_feature_keys:
                feat_vals[k] = tf.constant(0.0, tf.float32)
        return (feat_vals, tf.constant(0, tf.int32))

    # ---------- Global quota helpers ----------
    # ``quota`` is the pass's own ``{label: events still allowed}`` (a streaming pass has one, see dataset()); None: the dataset's
    # ``self._quota`` (the RAM loader, which reads once)
    def _consume_quota(self, label: int, quota: Optional[Dict[int, Optional[int]]] = None) -> bool:
        quota = self._quota if quota is None else quota
        remaining = quota.get(int(label))
        if remaining is None:
            return True
        if remaining <= 0:
            return False
        quota[int(label)] = remaining - 1
        return True

    def _quota_exhausted_label(self, label: int, quota: Optional[Dict[int, Optional[int]]] = None) -> bool:
        remaining = (self._quota if quota is None else quota).get(int(label))
        return remaining is not None and remaining <= 0

    def _quotas_exhausted(self, quota: Optional[Dict[int, Optional[int]]] = None) -> bool:
        """Every event type that has files has a cap, and every cap is used up."""
        return bool(self._labels_present) and all(self._quota_exhausted_label(l, quota) for l in self._labels_present)
