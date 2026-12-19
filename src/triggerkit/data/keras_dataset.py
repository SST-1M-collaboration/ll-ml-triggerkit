"""Batches for ``model.fit`` without ``tf.data``: a :class:`keras.utils.PyDataset` over the events of a split held in RAM, numpy only.

EXPLORATORY (branch ``keras-pure``): a backend-agnostic triggerkit. Keras feeds a ``PyDataset`` to the model under any backend (TensorFlow, JAX,
PyTorch), and the batches are built with numpy. :func:`train_val_batches` gives the batches of a :class:`TriggerDataset` read into RAM
(``load_ram=True``): a window that does not depend on the event (cut by the reader), gamma, NSB and the extra event types (protons, muons) with
their weights, the NSB roll, the gamma rotations, the n_pe channels, the per-board labels, the truth maps, a real noise. Not covered yet, and
refused instead of read wrongly: a streamed split (``load_ram=False``), a gate (``gated_by``) and a window aligned on a trigger (both drop events,
so the batches of an epoch are not known in advance).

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


def _refuse_unsupported(dataset):
    reasons = []
    if not dataset.load_ram:
        reasons.append("load_ram=False (a streamed split)")
    if dataset.gated_by:
        reasons.append("gated_by")
    if dataset._plans is not None and dataset._drops_events(dataset._plans):
        reasons.append("a window aligned on a trigger")
    if reasons:
        raise NotImplementedError("triggerkit.data.keras_dataset (exploratory) does not cover: " + ", ".join(reasons))


def _transforms(dataset, training, pack):
    """The steps of ``TriggerDataset._dataset`` after the reader, in its order, as numpy transforms."""
    steps = [nsb_roll] if dataset.nsb_roll else []                          # the reader's own step in the tf.data path: before everything else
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
    ``train_val_datasets()``, read once into RAM, without ``tf.data``. ``pack`` is applied last to every batch (the model's inputs and targets).
    ``kwargs`` go to ``PyDataset`` (``workers``, ``use_multiprocessing``, ``max_queue_size``). ``val`` is ``None`` without validation files.

    The random draws (the order of an epoch, the NSB rolls, the rotations) are numpy's, not TensorFlow's: the same statistics as the ``tf.data`` path, not the
    same numbers. The training is shuffled over the WHOLE split at every epoch (the ``tf.data`` path shuffles in a buffer of 10 000 events).
    """
    _refuse_unsupported(dataset)
    train_files, val_files = dataset.split_files()
    extra = dataset.split_extra_files()
    out = []
    dataset._splits = {}
    for files, training in ((train_files, True), (val_files, False)):
        if not files:
            out.append(None)
            continue
        extra_files = {p: split[0 if training else 1] for p, split in extra.items()}
        reader, _ = dataset._reader(files, training=training, extra_files=extra_files)
        features, labels = reader.ram_arrays()
        seed = dataset.seed if training else dataset.seed + 2905                      # the roll seeds of TriggerDataset._config
        # TriggerDataset keeps only the full batches when it cuts a window (_full_batches); without a window its last batch can be short
        common = dict(shuffle=training, seed=seed, drop_remainder=dataset._plans is not None)
        out.append(NumpyBatches(features, labels, dataset.batch_size, transforms=_transforms(dataset, training, pack), **common, **kwargs))
        # what the split holds, for TriggerDataset.summary(): the same batches before ``pack`` (the same arrays, not a copy)
        dataset._splits["train" if training else "val"] = {
            "files": {"gamma": list(files), "nsb": list(reader.nsb_files), **{p: list(f) for p, f in extra_files.items()}},
            "ds": NumpyBatches(features, labels, dataset.batch_size, transforms=_transforms(dataset, training, None), **common), "in_ram": True}
    print(dataset.summary(), flush=True)
    return out[0], out[1]
