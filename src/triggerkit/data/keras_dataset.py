"""The batches of ``model.fit``: :class:`keras.utils.PyDataset` loaders over the events of a split, numpy only.

Keras feeds a ``PyDataset`` to the model under any backend (TensorFlow, JAX, PyTorch), and the batches are built with numpy: triggerkit has no ``tf.data``
pipeline. :func:`train_val_batches` gives the batches of a :class:`TriggerDataset`: a window that does not depend on the event (cut by the reader), gamma, NSB and the extra event types (protons, muons) with
their weights, the NSB roll, the gamma rotations, the n_pe channels, the per-board labels, the truth maps, a real noise, a gate (``gated_by``) and a
window aligned on an upstream trigger (:class:`SelectedBatches`: the events that pass are selected again at every epoch), and a split too large for
the memory, read from the files as the training goes (``load_ram=False``, :class:`StreamBatches`).

A batch goes through ``transforms``, functions ``(features, label, rng) -> (features, label)`` on numpy arrays (``features`` a dict; the last one may
return the model's inputs and targets instead, as a ``pack`` function does). ``rng`` is a generator seeded by (seed, epoch, batch): what a transform
draws depends only on the batch it is given, so the batches can be built by several threads and the result is the same.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import keras
import numpy as np

Transform = Callable[[Dict[str, np.ndarray], np.ndarray, np.random.Generator], Tuple[Any, Any]]


def particle_codes(features, label, rng):
    """Add ``features["particle"]``, the event type code: the label of the gamma / NSB stream (1 / 0)."""
    return {**features, "particle": np.asarray(label).reshape(-1).astype(np.int32)}, label


def roll_rows(features, rows, shifts):
    """Roll the pixels of the ``rows`` of a batch by their ``shifts`` (out[p] = in[p - shift]): the waveform, the pedestal and the per-pixel maps together.
    One np.roll per row and array (two block copies): a gather with an index of the size of the waveforms was several times slower (2.6 ms against
    0.35 ms for a batch of 64). The batch is written in place (it is a fresh copy)."""
    per_pixel = [(features[key], 0) for key in ("pedestal", "true_image", "peak_time", "true_signal") if key in features]      # (B, P) or (B, P, S): pixels on axis 0 of a row
    arrays = [(features["waveform"], 1)] + per_pixel                                                                             # (B, C, P, S): pixels on axis 1 of a row
    for row, shift in zip(np.asarray(rows).tolist(), np.asarray(shifts).tolist()):
        if shift:
            for array, axis in arrays:
                array[row] = np.roll(array[row], shift, axis=axis)
    return features


def nsb_roll(features, label, rng):
    """Give each NSB row its own random circular shift of the pixels: the waveform, the pedestal and the per-pixel maps together. The other rows are left as they are."""
    rows = np.flatnonzero(np.asarray(label).reshape(-1) == 0)
    if rows.size == 0:
        return features, label
    return roll_rows(features, rows, rng.integers(0, features["waveform"].shape[2], size=rows.size)), label


class BatchArray(np.ndarray):
    """A numpy array of a batch, with the ``.numpy()`` a tensor has: a script written for tensors (``features["waveform"].numpy()``) reads the batches of
    the loaders unchanged. A view of the array, nothing is copied."""

    def numpy(self):
        return np.asarray(self)


def _batch_arrays(features, label):
    """The arrays of a batch as :class:`BatchArray` views."""
    return {key: np.asarray(value).view(BatchArray) for key, value in features.items()}, np.asarray(label).view(BatchArray)


def _transformed(out, transforms, rng):
    """``out`` after the transforms; a ``(features dict, label)`` batch keeps arrays with ``.numpy()`` (a transform adds plain arrays: ``particle``, the
    channels of the label). What a pack function returns (the inputs and targets of a model) is left as it is."""
    for transform in transforms:
        out = transform(*out, rng)
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], dict) and isinstance(out[1], np.ndarray):
        if all(isinstance(value, np.ndarray) for value in out[0].values()):
            return _batch_arrays(*out)
    return out


class _Views:
    """What every loader of this module shares: other views of the same batches (``map``), their first batches (``take``), and the calls of a ``tf.data``
    pipeline that have nothing to do here (``prefetch``, ``cache``), so that a script written for one still runs."""

    def prefetch(self, *args, **kwargs):
        """Nothing to do (the loaders read ahead by themselves): the loader itself."""
        return self

    def cache(self, *args, **kwargs):
        """Nothing to do: the loader itself."""
        return self

    def map(self, function, num_parallel_calls=None, **ignored):
        """A VIEW of the same batches with ``function(features, label)`` applied last to each of them: the ``dataset.map(function)`` of a ``tf.data`` pipeline,
        on numpy batches (``num_parallel_calls`` and the other options of ``tf.data`` are accepted and ignored; ``function`` gets what the loader gives: ``(features dict, label)``, or the output of a ``pack`` given before). The events are not
        copied. A view is read on its own: it keeps the order (and, for a selected split, the selection) it has when it is made, whatever the epochs of the
        loader it comes from; a view of a streamed split opens the files again when it is read. Typical use: one loader for ``fit``, and views with other
        targets for the callbacks that score a few batches (``ExactMetrics``, ``ParticleRates``)."""
        import copy
        import threading

        view = copy.copy(self)
        view.transforms = tuple(self.transforms) + ((lambda features, label, rng: function(features, label)),)
        if hasattr(view, "_lock"):                          # a streamed loader: the view has its own stream
            view._lock, view._stream, view._served = threading.Lock(), None, 0
        return view

    def take(self, n):
        """The first ``n`` batches, as a generator."""
        return (self[i] for i in range(min(len(self), int(n))))


class NumpyBatches(_Views, keras.utils.PyDataset):
    """The batches of one split: ``features`` ``{name: (N, ...) array}`` and ``labels`` ``(N,)``, cut in batches of ``batch_size`` events.

    ``drop_remainder`` (default): only full batches, the last, short one is dropped (what a cut window asks for: a compiled model wants batches of one size). ``shuffle``: a new random order of ALL the events at every epoch
    (drawn from ``seed`` and the epoch number, so a run is reproducible); without it the events come in the order of the arrays, the same at every pass,
    and the transforms draw the same numbers at every pass (a validation).
    """

    def __init__(self, features: Dict[str, np.ndarray], labels: np.ndarray, batch_size: int, *, shuffle: bool = False, seed: int = 1337,
                 transforms: Sequence[Transform] = (), drop_remainder: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.features, self.labels = features, np.asarray(labels)
        self.batch_size, self.shuffle, self.seed = int(batch_size), bool(shuffle), int(seed)
        self.transforms, self.drop_remainder = tuple(transforms), bool(drop_remainder)
        self.n_events = int(len(self.labels))
        if self.drop_remainder and self.n_events < self.batch_size:
            raise ValueError(f"{self.n_events} event(s) do not fill one batch of {self.batch_size}")
        self.epoch = 0
        self._used = False                                   # a batch of the current epoch was read (see on_epoch_end)
        self._order: Optional[np.ndarray] = None
        self._draw_order()

    def _draw_order(self):
        self._order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n_events) if self.shuffle else None

    def __len__(self):
        return self.n_events // self.batch_size if self.drop_remainder else -(-self.n_events // self.batch_size)

    def on_epoch_end(self):
        # Keras calls this twice between two epochs (at the end of an epoch, and again when it resets its iterator, AFTER it has read the number of batches
        # of the next one): the next epoch is drawn once, at the first call after a batch was read.
        if self.shuffle and self._used:
            self.epoch += 1
            self._used = False
            self._draw_order()

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._used = True
        start = index * self.batch_size
        if self._order is None:
            rows = slice(start, min(start + self.batch_size, self.n_events))
            features = {key: value[rows].copy() for key, value in self.features.items()}        # a copy: the transforms write in place
        else:
            rows = np.sort(self._order[start:start + self.batch_size])                          # sorted: one pass through the memory, the batch is the same set
            features = {key: value[rows] for key, value in self.features.items()}
        out = _batch_arrays(features, self.labels[rows].copy())
        rng = np.random.default_rng([self.seed, self.epoch, index])
        out = _transformed(out, self.transforms, rng)
        return out


class SelectedBatches(NumpyBatches):
    """The batches of a split whose events are SELECTED (a gate, an upstream trigger the window is aligned on): only the events that pass are in the batches.

    ``select(waveform (n, P, T), pedestal (n, P), label (n,)) -> (passed (n,) bool, start (n,) or None, t_trig (n,) or None, length or None)`` is run over the
    whole split, 1024 events at a time, when the batches of an epoch are prepared: the number of batches of the epoch is then known (Keras reads it at
    every epoch). ``roll``: each NSB event first gets a random pixel shift, drawn per event for the epoch, and it is that rolled event the selection sees
    and the batch holds (so the selection is done again at every epoch of a training; a validation, or a split without roll, is selected once).
    With a ``start`` the waveform (and the true signal) of a batch is cut to ``length`` samples from it, and ``window_start`` / ``t_trig`` are added.
    ``full`` (default): only full batches."""

    CHUNK = 1024

    def __init__(self, features, labels, batch_size, *, select, roll=False, shuffle=False, seed=1337, transforms=(), full=True, **kwargs):
        self._select, self._roll = select, bool(roll)
        self._selection = None                              # (passed, start, t_trig, length) of the epoch it was computed for
        super().__init__(features, labels, batch_size, shuffle=shuffle, seed=seed, transforms=transforms, drop_remainder=full, **kwargs)

    def _draw_order(self):
        n = len(self.labels)
        if self._roll:
            draw = np.random.default_rng([self.seed, self.epoch, 1])
            self._shifts = np.where(self.labels.reshape(-1) == 0, draw.integers(0, self.features["waveform"].shape[2], size=n), 0)
        else:
            self._shifts = None
        if self._selection is None or (self._roll and self.shuffle):
            passed = np.zeros(n, dtype=bool)
            start, t_trig, length = None, None, None
            for first in range(0, n, self.CHUNK):
                rows = np.arange(first, min(first + self.CHUNK, n))
                chunk = {key: self.features[key][rows] for key in ("waveform", "pedestal")}            # a copy (an array index)
                if self._shifts is not None:
                    roll_rows(chunk, np.arange(len(rows)), self._shifts[rows])
                ok, chunk_start, chunk_trig, chunk_length = self._select(chunk["waveform"][:, 0], chunk["pedestal"], self.labels[rows].reshape(-1))
                passed[rows] = ok
                if chunk_start is not None:
                    if start is None:
                        start, t_trig, length = np.full(n, -1, dtype=np.int64), np.full(n, -1, dtype=np.int64), chunk_length
                    start[rows], t_trig[rows] = chunk_start, chunk_trig
                    length = chunk_length if length is None else length
            self._selection = (passed, start, t_trig, length)
        survivors = np.flatnonzero(self._selection[0])
        self.n_selected = int(survivors.size)
        self._order = np.random.default_rng([self.seed, self.epoch]).permutation(survivors) if self.shuffle else survivors
        if self.drop_remainder and self.n_selected < self.batch_size:      # without ``full`` (a watched source) no event passing is an empty loader
            raise ValueError(f"{self.n_selected} of the {n} event(s) of the split pass the selection: they do not fill one batch of {self.batch_size}")

    def __len__(self):
        return len(self._order) // self.batch_size if self.drop_remainder else -(-len(self._order) // self.batch_size)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._used = True
        first = index * self.batch_size
        rows = np.sort(self._order[first:first + self.batch_size])
        features = {key: value[rows] for key, value in self.features.items()}
        if self._shifts is not None:
            roll_rows(features, np.arange(len(rows)), self._shifts[rows])
        _, start, t_trig, length = self._selection
        if start is not None:
            from triggerkit.cascade import _crop

            if length is not None and length != features["waveform"].shape[-1]:
                features["waveform"] = _crop(features["waveform"][:, 0], start[rows], length)[:, None]
                if "true_signal" in features:
                    features["true_signal"] = _crop(features["true_signal"], start[rows], length)
            features["t_trig"], features["window_start"] = t_trig[rows].copy(), start[rows].copy()
        out = _batch_arrays(features, self.labels[rows].copy())
        rng = np.random.default_rng([self.seed, self.epoch, index])
        out = _transformed(out, self.transforms, rng)
        return out


class StreamBatches(_Views, keras.utils.PyDataset):
    """The batches of a split read from the files as the training goes (``load_ram=False``): nothing is kept in memory but the batches being read.

    ``reader.numpy_batches()`` gives the events of a pass (its own shuffle buffer, caps and NSB roll); with ``select`` (a gate, an upstream trigger, see
    :class:`SelectedBatches`) only the events that pass are kept, and the batches are filled again to ``batch_size``. ``full``: only full batches.

    Keras needs the number of batches of an epoch before it starts: the split is read ONCE when the object is built, only to count them (for a training of
    N epochs, the files are read N + 1 times). An epoch then serves exactly that number of batches of a new pass: if a pass gives fewer (a rolled NSB a gate
    keeps less of, a file that fails), the next pass goes on filling the epoch; if it gives more, the rest of the pass is not read. The batches come in the
    order of the stream, whatever index Keras asks for (it asks for each index once per epoch).
    """

    def __init__(self, reader, batch_size, *, select=None, full=True, transforms=(), prefetch=8, **kwargs):
        super().__init__(**kwargs)
        import threading

        self.reader, self.batch_size, self.select, self.full = reader, int(batch_size), select, bool(full)
        self.transforms, self.prefetch = tuple(transforms), int(prefetch)
        self.epoch, self._lock, self._stream, self._served = 0, threading.Lock(), None, 0
        self.n_batches = sum(1 for _ in self._one_pass())              # the counting pass
        if self.n_batches == 0:
            raise ValueError("the stream gives no batch (no event passes, or fewer events than one batch)")

    def _one_pass(self):
        """The batches of one pass over the files, before the transforms."""
        from triggerkit.FileIO.FileOpenerCTAO import prefetch_batches

        rebatch = self.select is not None
        held, held_labels, n_held = [], [], 0
        batches = prefetch_batches(self.reader.numpy_batches(), self.prefetch)
        try:
            for features, labels in batches:
                labels = np.asarray(labels)
                if self.select is not None:
                    passed, start, t_trig, length = self.select(features["waveform"][:, 0], features["pedestal"], labels.reshape(-1))
                    features = {key: value[passed] for key, value in features.items()}
                    labels = labels[passed]
                    if start is not None:
                        from triggerkit.cascade import _crop

                        if length is not None and len(labels) and length != features["waveform"].shape[-1]:
                            features["waveform"] = _crop(features["waveform"][:, 0], start[passed], length)[:, None]
                            if "true_signal" in features:
                                features["true_signal"] = _crop(features["true_signal"], start[passed], length)
                        elif length is not None and not len(labels):
                            features["waveform"] = features["waveform"][..., :length]
                            if "true_signal" in features:
                                features["true_signal"] = features["true_signal"][..., :length]
                        features["t_trig"], features["window_start"] = t_trig[passed], start[passed]
                if not rebatch:
                    if len(labels) == self.batch_size or (not self.full and len(labels)):
                        yield features, labels
                    continue
                if len(labels):
                    held.append(features); held_labels.append(labels); n_held += len(labels)
                while n_held >= self.batch_size:
                    merged = {key: np.concatenate([f[key] for f in held]) for key in held[0]}
                    merged_labels = np.concatenate(held_labels)
                    yield {key: value[:self.batch_size] for key, value in merged.items()}, merged_labels[:self.batch_size]
                    held, held_labels = [{key: value[self.batch_size:] for key, value in merged.items()}], [merged_labels[self.batch_size:]]
                    n_held -= self.batch_size
            if rebatch and n_held and not self.full:
                yield {key: np.concatenate([f[key] for f in held]) for key in held[0]}, np.concatenate(held_labels)
        finally:
            batches.close()

    def __len__(self):
        return self.n_batches

    def on_epoch_begin(self):
        with self._lock:                                               # a new epoch is a new pass: what is left of the previous one is not read
            if self._stream is not None and self._served:
                self._stream.close()
                self._stream, self._served = None, 0
                self.epoch += 1

    def __getitem__(self, index):
        if not 0 <= index < self.n_batches:
            raise IndexError(index)
        with self._lock:
            for _ in range(2):
                if self._stream is None:
                    self._stream = self._one_pass()
                try:
                    out = next(self._stream)
                    break
                except StopIteration:                                  # the pass gave fewer batches than the counted one: the next pass goes on
                    self._stream = None
            else:
                raise RuntimeError("the stream gave no batch in a whole pass")
            self._served += 1
            position = self._served
        out = _batch_arrays(*out)
        rng = np.random.default_rng([int(self.reader.cfg.seed), self.epoch, position])
        out = _transformed(out, self.transforms, rng)
        return out


    def take(self, n):
        """The first ``n`` batches of a NEW pass over the files, as a generator: the stream ``fit`` reads from is not touched, and every call gives the same
        batches when the reader does not shuffle (what ``dataset.take(n)`` did on a ``tf.data`` pipeline)."""
        import itertools

        def batches():
            stream = self._one_pass()
            try:
                for position, out in enumerate(itertools.islice(stream, int(n)), start=1):
                    out = _batch_arrays(*out)
                    rng = np.random.default_rng([int(self.reader.cfg.seed), 0, position])
                    out = _transformed(out, self.transforms, rng)
                    yield out
            finally:
                stream.close()

        return batches()


class SampleBatches(_Views, keras.utils.PyDataset):
    """Batches of the samples ``(features dict, target)`` a generator function gives one at a time (a set too large for the memory): ``samples()`` is called
    for every pass. ``shuffle_buffer``: the samples are shuffled in a buffer of that size, a new draw at every pass. The last batch can be short.

    The samples are read ONCE when the object is built, only to count the batches (Keras needs their number); an epoch then serves the batches of a new
    pass, in the order of the stream whatever index Keras asks for. ``ValueError`` if the generator gives nothing."""

    def __init__(self, samples, batch_size, *, shuffle_buffer=0, seed=1337, transforms=(), **kwargs):
        super().__init__(**kwargs)
        import threading

        self.samples, self.batch_size, self.shuffle_buffer, self.seed = samples, int(batch_size), int(shuffle_buffer), int(seed)
        self.transforms = tuple(transforms)
        self.epoch, self._lock, self._stream, self._served = 0, threading.Lock(), None, 0
        self.n_samples = sum(1 for _ in samples())                        # the counting pass
        if self.n_samples == 0:
            raise ValueError("the generator gives no sample")

    def __len__(self):
        return -(-self.n_samples // self.batch_size)

    def _one_pass(self):
        draw, buffer, rows = np.random.default_rng([self.seed, self.epoch]), [], []

        def emit(items):
            return {key: np.stack([f[key] for f, _ in items]) for key in items[0][0]}, np.stack([np.asarray(t) for _, t in items])

        def ordered():
            if not self.shuffle_buffer:
                yield from self.samples()
                return
            for item in self.samples():
                if len(buffer) < self.shuffle_buffer:
                    buffer.append(item)
                    continue
                k = int(draw.integers(len(buffer)))
                out, buffer[k] = buffer[k], item
                yield out
            draw.shuffle(buffer)
            yield from buffer

        for item in ordered():
            rows.append(item)
            if len(rows) == self.batch_size:
                yield emit(rows)
                rows = []
        if rows:
            yield emit(rows)

    def on_epoch_begin(self):
        with self._lock:
            if self._stream is not None and self._served:
                self._stream.close()
                self._stream, self._served = None, 0
                self.epoch += 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        with self._lock:
            if self._stream is None:
                self._stream = self._one_pass()
            out = next(self._stream)
            self._served += 1
            position = self._served
        out = _batch_arrays(out[0], out[1])
        rng = np.random.default_rng([self.seed, self.epoch, position])
        out = _transformed(out, self.transforms, rng)
        return out


def _selector(dataset):
    """``select`` of :class:`SelectedBatches` for a :class:`TriggerDataset`: its gates (on the whole datacube), then its window plans (the cut, or the alignment
    on the upstream trigger, which refuses what that trigger does not fire on)."""
    from triggerkit.data.simulation import PARTICLES

    names = {code: name for name, code in PARTICLES.items()}
    plans = dataset._plans

    def select(waveform, pedestal, label):
        n = len(label)
        passed = (dataset.gate_mask(waveform.astype(np.uint16), pedestal.astype(np.int32)) if dataset.gated_by else np.ones(n, dtype=bool))
        if plans is None:
            return passed, None, None, None
        start, t_trig, length = np.full(n, -1, dtype=np.int64), np.full(n, -1, dtype=np.int64), None
        for code in np.unique(label[passed]):
            rows = np.flatnonzero(passed & (label == code))
            result = plans[names[int(code)]].apply(waveform[rows], pedestal[rows])
            ok = np.asarray(result["passed"], dtype=bool)
            start[rows[ok]], t_trig[rows[ok]] = np.asarray(result["start"])[ok], np.asarray(result["t_trig"])[ok]
            passed[rows[~ok]] = False
            length = int(np.asarray(result["wf"]).shape[-1])
        return passed, start, t_trig, length

    return select


def binary_label(negative_weights, positive_types):
    """Transform: gamma (and the ``positive_types``) = 1 against everything else = 0, and ``features["particle_weight"]`` (the negative weight of the extra types).
    ``features["particle"]`` holds the type codes (:func:`particle_codes` before the labels become binary)."""
    from triggerkit.data.simulation import PARTICLES

    weights = np.array([negative_weights.get(name, 1.0) for name in PARTICLES], dtype=np.float32)
    positives = np.array([name == "gamma" or name in positive_types for name in PARTICLES])

    def to_binary(features, label, rng):
        positive = positives[features["particle"]]
        weight = np.where(positive, np.float32(1.0), weights[features["particle"]])        # a gamma (or a positive type) is never down-weighted
        return {**features, "particle_weight": weight}, positive.astype(np.asarray(label).dtype)

    return to_binary


def rotate(patch_tables, pixel_tables, every_row):
    """Transform: give each gamma of the batch (``every_row``: each event, for a real noise) a random one of the rotations, the same pixel permutation of its
    waveform, pedestal and maps. ``patch_tables`` (R, 432) and ``pixel_tables`` (R, 1296): each array is turned with the table of its own size on the pixel axis."""
    from triggerkit.data.simulation import PARTICLES

    n_rotations = int(patch_tables.shape[0])
    tables = {patch_tables.shape[1]: patch_tables, pixel_tables.shape[1]: pixel_tables}

    def turn(array, rows, choice):
        """``array`` (B, P, ...): out[b, p] = in[b, table[choice[b], p]] for the ``rows`` (the others are not turned)."""
        size = array.shape[1]
        if size not in tables:
            raise ValueError(f"gamma_rotations: an array of {size} pixels ({array.shape}), the rotations are known for {sorted(tables)} pixels")
        array[rows] = array[rows[:, None], tables[size][choice]]

    def rotate_gammas(features, label, rng):
        draw = rng.integers(0, n_rotations, size=len(features["particle"]))
        rows = np.arange(len(draw)) if every_row else np.flatnonzero(features["particle"] == PARTICLES["gamma"])
        if rows.size:
            waveform = features["waveform"]                                # (B, 1, P, T): written through a (B, P, T) view of the batch, a fresh copy
            turn(waveform.reshape(waveform.shape[0], waveform.shape[2], waveform.shape[3]), rows, draw[rows])
            for key in ("pedestal", "true_image", "peak_time", "true_signal"):
                if key in features:
                    turn(features[key], rows, draw[rows])
        return features, label

    return rotate_gammas


def _board_n_pe(true_image):
    """(B, 3) true p.e. on each board's own patches, from a (B, 432) true image."""
    from triggerkit.camera import sst1m

    return true_image.astype(np.float32) @ sst1m.board_own_mask().T.astype(np.float32)


def _channels(weighting, label, n_pe):
    """``NpeWeighting.channels`` in numpy: ``(..., 4)`` float32 = [label, positive weight, negative weight, in zone]. A weighting whose shape is a callable is
    computed by the weighting itself (its callable takes tensors of the backend)."""
    if callable(weighting.shape):
        from keras import ops

        return np.asarray(ops.convert_to_numpy(weighting.channels(label, n_pe)), dtype=np.float32)
    n_pe = np.asarray(n_pe, dtype=np.float32)
    gamma = np.asarray(label, dtype=np.float32).reshape(n_pe.shape) > 0.5
    unknown = np.isnan(n_pe)
    with np.errstate(invalid="ignore"):
        if weighting.shape == "hard":
            weight = (n_pe >= weighting.n_high).astype(np.float32)
        else:
            weight = np.clip((n_pe - np.float32(weighting.n_low)) / np.float32(weighting.n_high - weighting.n_low), 0.0, 1.0).astype(np.float32)
        weight = np.where(unknown, np.float32(0.0), weight)               # an unknown n_pe (NaN) weighs 0
        below = (1.0 - weight) if weighting.below == "negative" else np.zeros_like(weight)
        in_zone = gamma & (n_pe >= weighting.n_cut)
        if weighting.n_max is not None:
            in_zone &= n_pe <= weighting.n_max
    positive = np.where(gamma, weight, np.float32(0.0))
    negative = np.where(gamma, np.where(unknown, np.float32(0.0), below), np.float32(1.0))      # an unknown n_pe is no negative either
    return np.stack([gamma.astype(np.float32), positive, negative, in_zone.astype(np.float32)], axis=-1).astype(np.float32)


def npe_channels(weighting, per_board):
    """Transform: add ``features["npe_channels"]``, from the n_pe of what the model sees (the event, or each board with ``per_board``). The label of the
    channels is the event's; the negatives of the extra types count as their ``particle_weight``."""

    def add_channels(features, label, rng):
        if per_board:
            n_pe = _board_n_pe(features["true_image"])
            channels = _channels(weighting, np.tile(np.asarray(label).reshape(-1, 1), (1, n_pe.shape[1])), n_pe)
        else:
            channels = _channels(weighting, label, features["n_pe"])
        if "particle_weight" in features:
            weight = features["particle_weight"]
            channels[..., 2] *= weight[:, None] if per_board else weight
        return {**features, "npe_channels": channels}, label

    return add_channels


def board_labels(board_n_pe_min):
    """Transform: replace the event label by the per-board one, (B, 3): a positive event AND at least ``board_n_pe_min`` true p.e. on the board's own patches."""

    def to_board_labels(features, label, rng):
        label = np.asarray(label)
        positive = (label.reshape(-1) == 1)[:, None] & (_board_n_pe(features["true_image"]) >= board_n_pe_min)
        return features, positive.astype(label.dtype)

    return to_board_labels


def true_signal_float32(features, label, rng):
    """The true signal is stored and cached as float16 (what the file holds); the batches the models see are float32."""
    return {**features, "true_signal": features["true_signal"].astype(np.float32)}, label


def _transforms(dataset, training, pack, roll=True):
    """The steps of ``TriggerDataset._dataset`` after the reader, in its order, as numpy transforms. ``roll=False``: the NSB roll is done before (a selection)."""
    steps = [nsb_roll] if dataset.nsb_roll and roll else []                 # first: the roll is on the events as they are read
    if "true_signal" in dataset.targets:
        steps.append(true_signal_float32)
    steps.append(particle_codes)                                             # the codes of the reader's labels, before they become binary
    if dataset.extra_types:
        steps.append(binary_label(dataset.negative_weights, dataset.positive_types))
    if training and dataset._rotation_index is not None:
        steps.append(rotate(dataset._rotation_index, dataset._pixel_rotation_index, every_row=dataset._real_noise() is not None))      # before the board labels: they come from the rotated true image
    if dataset.npe_weighting is not None:
        steps.append(npe_channels(dataset.npe_weighting, per_board=dataset.split == "board"))                                         # before the board labels replace the event label
    if dataset.split == "board":
        steps.append(board_labels(dataset.board_n_pe_min))
    return steps + ([pack] if pack is not None else [])


def train_val_batches(dataset, *, pack: Optional[Transform] = None, **kwargs) -> Tuple[NumpyBatches, Optional[NumpyBatches]]:
    """``(train, val)`` :class:`NumpyBatches` of a :class:`~triggerkit.data.dataset.TriggerDataset`: the same files, events, caps, window and labels as
    ``TriggerDataset`` describes (what ``TriggerDataset.train_val_datasets()`` returns). ``pack`` is applied last to every batch (the model's inputs and targets).
    ``kwargs`` go to ``PyDataset`` (``workers``, ``use_multiprocessing``, ``max_queue_size``). ``val`` is ``None`` without validation files.

    The random draws (the order of an epoch, the NSB rolls, the rotations) are numpy's, seeded by ``dataset.seed``. A training read from RAM is shuffled over the
    WHOLE split at every epoch; a streamed one in the reader's buffer (``sample_shuffle_buffer``).
    """
    train_files, val_files = dataset.split_files()
    extra = dataset.split_extra_files()
    out = []
    dataset._splits = {}
    for files, training in ((train_files, True), (val_files, False)):
        if not files:
            out.append(None)
            continue
        batches, dataset._splits["train" if training else "val"] = split_batches(
            dataset, files, training=training, extra_files={p: split[0 if training else 1] for p, split in extra.items()}, pack=pack, **kwargs)
        out.append(batches)
    print(dataset.summary(), flush=True)
    return out[0], out[1]


def split_batches(dataset, files, *, training, extra_files=None, pack: Optional[Transform] = None, **kwargs):
    """``(batches, what the split holds)`` for the gamma files ``files`` of a :class:`~triggerkit.data.dataset.TriggerDataset`, read as its training
    (``training=True``: shuffled, rolled, rotated) or as its validation. The second value is what ``TriggerDataset.summary()`` reads."""
    extra_files = dict(extra_files or {})
    reader, static = dataset._reader(files, training=training, extra_files=extra_files)
    selected = bool(dataset.gated_by) or (dataset._plans is not None and not static)
    split_files = {"gamma": list(files), "nsb": list(reader.nsb_files), **{p: list(f) for p, f in extra_files.items()}}
    if not dataset.load_ram:
        # a streamed split: the reader shuffles (its buffer), rolls the NSB and casts the true signal itself; the events are counted once (see StreamBatches)
        steps = [t for t in _transforms(dataset, training, pack, roll=False) if t is not true_signal_float32]
        batches = StreamBatches(reader, dataset.batch_size, select=_selector(dataset) if selected else None,
                                full=selected or dataset._plans is not None, transforms=steps, **kwargs)
        return batches, {"files": split_files, "ds": None, "in_ram": False}
    features, labels = reader.ram_arrays()
    seed = dataset.seed if training else dataset.seed + 2905                      # the roll seeds of TriggerDataset._config
    if selected:
        # events are selected (a gate, an upstream trigger): the batches of an epoch are known once the selection of the epoch is done
        make = lambda pack_: SelectedBatches(features, labels, dataset.batch_size, select=_selector(dataset), roll=dataset.nsb_roll, shuffle=training, seed=seed,
                                             transforms=_transforms(dataset, training, pack_, roll=False), **({} if pack_ is None else kwargs))
    else:
        # TriggerDataset keeps only the full batches when it cuts a window (_full_batches); without a window its last batch can be short
        make = lambda pack_: NumpyBatches(features, labels, dataset.batch_size, shuffle=training, seed=seed, drop_remainder=dataset._plans is not None,
                                          transforms=_transforms(dataset, training, pack_), **({} if pack_ is None else kwargs))
    # what the split holds, for TriggerDataset.summary(): the same batches before ``pack`` (the same arrays, not a copy)
    return make(pack), {"files": split_files, "ds": make(None), "in_ram": True}


def first_batches(dataset, n):
    """The first ``n`` batches of ``dataset``, as a generator: a loader of this module (indexed), or any iterable of batches (a list, a generator)."""
    if isinstance(dataset, StreamBatches):                  # a new pass: reading by index would take the batches of the stream the training reads
        return dataset.take(n)
    if hasattr(dataset, "__getitem__") and hasattr(dataset, "__len__"):
        return (dataset[i] for i in range(min(len(dataset), int(n))))
    import itertools

    return itertools.islice(iter(dataset), int(n))


def watch_batches(dataset, *, pack: Optional[Transform] = None, **kwargs) -> Dict[str, Any]:
    """``{name: batches}`` of the watched sources of a :class:`~triggerkit.data.dataset.TriggerDataset` (``watch=``): ``(features, label)``
    batches with ``features["particle"]`` = the type code, read like the validation gammas (no shuffling, no NSB, no roll), brought to their window like the
    training sources (an upstream trigger drops what it does not fire on). The last batch can be short. ``pack`` is applied last."""
    from triggerkit.data.simulation import PARTICLES
    from triggerkit.FileIO.FileOpenerCTAO import SimTelTFDataset

    out = {}
    real_noise = dataset._real_noise()
    if real_noise is not None and dataset.watch:
        dataset._check_real_noise(real_noise)
    for item in dataset.watch:
        files = dataset._watch_files(item.particle)
        if real_noise is not None:
            dataset._check_files(files, true_signal="true_signal_r0" if real_noise.signal == "true-signal" else None, raw=real_noise.signal == "r0",
                                 level=dataset.waveform_level)
        config = dataset._config(training=False)
        config.max_gamma_samples_total = dataset.watch_max
        reader = SimTelTFDataset(gamma_files=files, nsb_files=[], opener_cls=dataset.opener_cls, config=config)
        code = PARTICLES[item.particle]

        def to_particle(features, label, rng, code=code):
            return {**features, "particle": np.full(len(np.asarray(label).reshape(-1)), code, dtype=np.int32)}, label

        plans = dataset._watch_plans.get(item.label)
        plan = None if plans is None else plans[item.particle]

        def select(waveform, pedestal, label, plan=plan):
            result = plan.apply(waveform, pedestal)
            ok = np.asarray(result["passed"], dtype=bool)
            start, t_trig = np.full(len(label), -1, dtype=np.int64), np.full(len(label), -1, dtype=np.int64)
            start[ok], t_trig[ok] = np.asarray(result["start"])[ok], np.asarray(result["t_trig"])[ok]
            return ok, start, t_trig, int(np.asarray(result["wf"]).shape[-1])

        steps = ([true_signal_float32] if "true_signal" in dataset.targets and dataset.load_ram else []) + [to_particle] + ([pack] if pack is not None else [])
        if not dataset.load_ram:
            out[item.label] = StreamBatches(reader, dataset.batch_size, select=None if plan is None else select, full=False, transforms=steps, **kwargs)
            continue
        features, labels = reader.ram_arrays()
        if plan is None:
            out[item.label] = NumpyBatches(features, labels, dataset.batch_size, transforms=steps, drop_remainder=False, **kwargs)
        else:
            out[item.label] = SelectedBatches(features, labels, dataset.batch_size, select=select, transforms=steps, full=False, **kwargs)
    return out
