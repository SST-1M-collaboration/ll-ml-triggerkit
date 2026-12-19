"""Pairwise-AUC training metrics (single- and multi-filter).

Hard AUC = fraction of (gamma, NSB) pairs correctly ranked, computed on raw
pre-threshold scores at any scale (ties counted as 0.5).
"""

import keras
from keras import ops

from triggerkit.training.npe_weighting import N_CHANNELS, zone_labels


def _class_masks(y_true, zone):
    """(positive mask, negative mask) of a flat batch. ``zone=False``: ``y_true`` is the 0/1 label. ``zone=True``: ``y_true`` is the
    ``(..., 4)`` ``npe_channels``; the positives are the gammas in the n_pe zone, the negatives the NSB."""
    if zone:
        return zone_labels(ops.reshape(ops.cast(y_true, "float32"), [-1, N_CHANNELS]))
    y_true = ops.cast(ops.reshape(y_true, [-1]), "float32")
    return y_true > 0.5, y_true < 0.5


def _ranked_pairs(pos_mask, neg_mask, y_pred):
    """``(correct, pairs)`` of scores ``(B, F)``: per column, the (positive, negative) pairs ranked the right way (a tie counts 0.5), and the number of pairs.

    Every pair of the batch is compared and counted with the product of the two masks: no array whose size depends on the labels (JAX cannot compile a
    ``boolean_mask``). The counts are integers held in float32: exactly those of the extracted pairs.
    """
    pos, neg = ops.cast(pos_mask, "float32"), ops.cast(neg_mask, "float32")
    pair = (pos[:, None] * neg[None, :])[:, :, None]                                # (B, B, 1)
    diff = y_pred[:, None, :] - y_pred[None, :, :]                                   # (B, B, F)
    above = ops.sum(pair * ops.cast(diff > 0, "float32"), axis=(0, 1))               # (F,)
    tied = ops.sum(pair * ops.cast(ops.equal(diff, 0), "float32"), axis=(0, 1)) * 0.5
    return above + tied, ops.sum(pos) * ops.sum(neg)


@keras.utils.register_keras_serializable(package="triggerkit")
class PairwiseAUCMetric(keras.metrics.Metric):
    """Hard AUC: fraction of (gamma, NSB) pairs with score_gamma > score_NSB.

    Works on raw pre-threshold scores at any scale. Treats ties as 0.5 (standard
    Wilcoxon-Mann-Whitney convention).

    ``zone=True``: ``y_true`` is the ``npe_channels`` of ``TriggerDataset(npe_weighting=...)`` and only the gammas in the n_pe zone
    (``n_pe >= n_cut``) are the positives, against the NSB.
    """

    def __init__(self, name="auc", zone=False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.zone = bool(zone)
        self.correct = self.add_weight(name="correct", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        pos_mask, neg_mask = _class_masks(y_true, self.zone)
        c, p = _ranked_pairs(pos_mask, neg_mask, ops.reshape(ops.cast(y_pred, "float32"), (-1, 1)))
        c = c[0]
        self.correct.assign_add(c)
        self.total.assign_add(p)

    def result(self):
        return self.correct / ops.maximum(self.total, 1.0)

    def reset_state(self):
        self.correct.assign(0.0)
        self.total.assign(0.0)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(zone=self.zone)
        return cfg


@keras.utils.register_keras_serializable(package="triggerkit")
class PerFilterPairwiseAUCMetric(keras.metrics.Metric):
    """Per-filter (or best-of) hard AUC for a multi-filter pooled score ``(B, F)``.

    ``column=k`` reports filter ``k``'s AUC; ``column=None`` reports the max over
    filters (the score that matters for the run -- the best restart so far).
    Pair counts are shared across filters; only ``correct`` differs per column.
    ``zone=True``: the AUC of the gammas in the n_pe zone against the NSB (``y_true`` = the ``npe_channels``, see ``PairwiseAUCMetric``).
    """

    def __init__(self, n_filters, column=None, name="auc", zone=False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_filters = int(n_filters)
        self.column = column
        self.zone = bool(zone)
        self.correct = self.add_weight(
            name="correct", shape=(self.n_filters,), initializer="zeros"
        )
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = ops.cast(y_pred, "float32")
        if len(y_pred.shape) == 1:
            y_pred = y_pred[:, None]
        elif len(y_pred.shape) == 3:      # (B, boards, F) with (B, boards) labels: one sample per board
            y_pred = ops.reshape(y_pred, [-1, y_pred.shape[-1]])
        pos_mask, neg_mask = _class_masks(y_true, self.zone)
        c, p = _ranked_pairs(pos_mask, neg_mask, y_pred)
        self.correct.assign_add(c)
        self.total.assign_add(p)

    def result(self):
        per_col = self.correct / ops.maximum(self.total, 1.0)
        if self.column is None:
            return ops.max(per_col)
        return per_col[self.column]

    def reset_state(self):
        self.correct.assign(ops.zeros((self.n_filters,)))
        self.total.assign(0.0)

    def get_config(self):
        # n_filters sets the weight shape and column selects what result()
        # returns; both must survive a round trip or the metric comes back wrong.
        cfg = super().get_config()
        cfg.update(n_filters=self.n_filters, column=self.column, zone=self.zone)
        return cfg


def make_per_filter_auc_metrics(n_filters, zone=False):
    """One ``auc_fk`` metric per filter plus ``auc_best`` (max over filters).

    ``zone=True``: AUC of the gammas in the n_pe zone (``npe_channels`` as labels, see ``triggerkit.training.npe_weighting``).

    Keras shows each as its own column and stores a ``val_`` twin in the history,
    so you see all restarts diverge during training and can monitor ``val_auc_best``.
    """
    metrics = [
        PerFilterPairwiseAUCMetric(n_filters, column=k, name=f"auc_f{k}", zone=zone)
        for k in range(n_filters)
    ]
    metrics.append(PerFilterPairwiseAUCMetric(n_filters, column=None, name="auc_best", zone=zone))
    return metrics
