"""Batches for ``model.fit`` without ``tf.data``: a :class:`keras.utils.PyDataset` over the events of a split held in RAM, numpy only.

EXPLORATORY (branch ``keras-pure``): the first step of a backend-agnostic triggerkit. Keras feeds a ``PyDataset`` to the model under any backend
(TensorFlow, JAX, PyTorch), so nothing here depends on TensorFlow. Only the case of the reference trainings is covered: a split read into RAM
(``load_ram=True``), a window that does not depend on the event (cut by the reader), gamma and NSB, the NSB roll. A :class:`TriggerDataset` that asks
for more (a gate, an alignment on a trigger, extra event types, rotations, n_pe channels, board labels, a real noise) is refused by
:func:`train_val_batches`, not read wrongly.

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


def nsb_roll(features, label, rng):
    """Give each NSB row its own random circular shift of the pixels: the waveform, the pedestal and the per-pixel maps together. The other rows are left as they are."""
    rows = np.flatnonzero(np.asarray(label).reshape(-1) == 0)
    if rows.size == 0:
        return features, label
    n_pix = features["waveform"].shape[2]
    shifts = rng.integers(0, n_pix, size=rows.size)
    # out[p] = in[p - shift], one np.roll per row and array (two block copies): a gather with an index of the size of the waveforms was several times slower (2.6 ms against 0.35 ms for a batch of 64).
    # The batch is a fresh copy, written in place.
    per_pixel = [(features[key], 0) for key in ("pedestal", "true_image", "peak_time", "true_signal") if key in features]      # (B, P) or (B, P, S): pixels on axis 0 of a row
    arrays = [(features["waveform"], 1)] + per_pixel                                                                             # (B, C, P, S): pixels on axis 1 of a row
    for row, shift in zip(rows.tolist(), shifts.tolist()):
        if shift:
            for array, axis in arrays:
                array[row] = np.roll(array[row], shift, axis=axis)
    return features, label


class NumpyBatches(keras.utils.PyDataset):
    """The batches of one split: ``features`` ``{name: (N, ...) array}`` and ``labels`` ``(N,)``, cut in batches of ``batch_size`` events.

    ``drop_remainder`` (default): only full batches, the last, short one is dropped (what the ``tf.data`` path does when it cuts a window). ``shuffle``: a new random order of ALL the events at every epoch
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
        if self.n_events < self.batch_size:
            raise ValueError(f"{self.n_events} event(s) do not fill one batch of {self.batch_size}")
        self.epoch = 0
        self._order: Optional[np.ndarray] = None
        self._draw_order()

    def _draw_order(self):
        self._order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n_events) if self.shuffle else None

    def __len__(self):
        return self.n_events // self.batch_size if self.drop_remainder else -(-self.n_events // self.batch_size)

    def on_epoch_end(self):
        if self.shuffle:
            self.epoch += 1
            self._draw_order()

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.batch_size
        if self._order is None:
            rows = slice(start, min(start + self.batch_size, self.n_events))
            features = {key: value[rows].copy() for key, value in self.features.items()}        # a copy: the transforms write in place
        else:
            rows = np.sort(self._order[start:start + self.batch_size])                          # sorted: one pass through the memory, the batch is the same set
            features = {key: value[rows] for key, value in self.features.items()}
        out = features, self.labels[rows].copy()
        rng = np.random.default_rng([self.seed, self.epoch, index])
        for transform in self.transforms:
            out = transform(*out, rng)
        return out


def _reader(dataset, gamma_files, *, training):
    """The ``SimTelTFDataset`` reader of a split, configured as ``TriggerDataset._dataset`` does for the case covered here."""
    from triggerkit.data.simulation import PARTICLES
    from triggerkit.FileIO.FileOpenerCTAO import SimTelTFDataset

    config = dataset._config(training=training)
    if dataset._plans is not None:
        config.crop = {PARTICLES[particle]: plan for particle, plan in dataset._plans.items()}
    nsb_files = dataset.split_nsb_files()[0 if training else 1]
    return SimTelTFDataset(gamma_files=gamma_files, nsb_files=nsb_files, opener_cls=dataset.opener_cls, config=config)


def _refuse_unsupported(dataset):
    reasons = []
    if not dataset.load_ram:
        reasons.append("load_ram=False (a streamed split)")
    if dataset.gated_by:
        reasons.append("gated_by")
    if dataset.extra_types:
        reasons.append("extra event types (protons, muons)")
    if dataset._plans is not None and dataset._drops_events(dataset._plans):
        reasons.append("a window aligned on a trigger")
    if dataset._rotation_index is not None:
        reasons.append("gamma_rotations")
    if dataset.npe_weighting is not None:
        reasons.append("npe_weighting")
    if dataset.split == "board":
        reasons.append('split="board"')
    if dataset._real_noise() is not None:
        reasons.append("real_noise")
    if "true_signal" in dataset.targets:
        reasons.append('the "true_signal" target')
    if reasons:
        raise NotImplementedError("triggerkit.data.keras_dataset (exploratory) does not cover: " + ", ".join(reasons))


def train_val_batches(dataset, *, pack: Optional[Transform] = None, **kwargs) -> Tuple[NumpyBatches, Optional[NumpyBatches]]:
    """``(train, val)`` :class:`NumpyBatches` of a :class:`~triggerkit.data.dataset.TriggerDataset`: the same files, events, caps and window as
    ``train_val_datasets()``, read once into RAM, without ``tf.data``. ``pack`` is applied last to every batch (the model's inputs and targets).
    ``kwargs`` go to ``PyDataset`` (``workers``, ``use_multiprocessing``, ``max_queue_size``). ``val`` is ``None`` without validation files.
    """
    _refuse_unsupported(dataset)
    train_files, val_files = dataset.split_files()
    out = []
    for files, training in ((train_files, True), (val_files, False)):
        if not files:
            out.append(None)
            continue
        features, labels = _reader(dataset, files, training=training).ram_arrays()
        transforms = ([nsb_roll] if dataset.nsb_roll else []) + [particle_codes] + ([pack] if pack is not None else [])
        seed = dataset.seed if training else dataset.seed + 2905                      # the roll seeds of TriggerDataset._config
        # TriggerDataset keeps only the full batches when it cuts a window (_full_batches); without a window its last batch can be short
        out.append(NumpyBatches(features, labels, dataset.batch_size, shuffle=training, seed=seed, transforms=transforms,
                                drop_remainder=dataset._plans is not None, **kwargs))
    return out[0], out[1]
