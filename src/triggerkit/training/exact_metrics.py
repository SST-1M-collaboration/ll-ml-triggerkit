"""Exact ROC AUC and efficiency per epoch (and in an n_pe zone), instead of Keras' AUC metric.

Keras' ``AUC(from_logits=True)`` bins the sigmoid of the logit into a fixed number of thresholds between 0 and 1. The logits of these
triggers are very negative (about -10 for the NSB), so almost every event falls in the first bin and the metric says little (it read 0.93
on the training stream and 0.6 on validation while the exact AUC of the same model is the same on both). This callback scores a fixed number of
batches of the training stream and of the validation set with the model in inference mode, once per epoch, and prints::

    EXACT epoch=3 train_auc=0.7551 train_eff1=0.3840 val_auc=0.7569 val_eff1=0.3900 train_n=19200 val_n=19200

``eff1`` is the efficiency on the positives when the cut keeps 1 % of the negatives (the cut only depends on the negatives): the achievable cut closest to 1 %
(:func:`triggerkit.Statistics.metrics.pick_threshold_from_scores`, the rule of the statistics), not a quantile, which undershoots on quantized scores.

The datasets yield ``(inputs, targets)`` with ``targets[output]`` the HARD 0/1 label, ``(B, 1)`` (not the soft target of a weighted training: use
``triggerkit.training.eval_targets`` to build them). When ``targets`` also holds ``zone_key`` (1 for a gamma in the n_pe zone of an
``NpeWeighting``), the same two numbers are computed for the zone only (the gammas in the zone against all the negatives), named
``*_zone_auc`` / ``*_zone_eff1``; this is the number to monitor for a model trained on a n_pe range. A batch with no event is skipped, and a stream with no batch at all gives NaN for the epoch
(it does not end the training).
"""
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
import keras

from triggerkit.data.keras_dataset import first_batches
from triggerkit.Statistics.metrics import pick_threshold_from_scores


class ExactMetrics(keras.callbacks.Callback):
    """Print the exact AUC and the efficiency at 1 % of the negatives once per epoch, and put them in ``logs`` (see the module docstring).

    Parameters
    ----------
    train_ds, val_ds : batches or None (a numpy loader of ``triggerkit.data.keras_dataset``, or a ``tf.data.Dataset``)
        Batches ``(inputs, targets)``; ``targets[output]`` is the hard 0/1 label, ``(B, 1)``, and ``targets[zone_key]``, when present, the flag "in the n_pe zone".
        ``None`` leaves that split out.
    batches : int
        Batches scored per split and per epoch (the same first ones of a dataset that is not shuffled).
    output : str
        Name of the model output that holds the score: the model returns a dict with that key.
    zone_key : str
        Name of the zone flag in ``targets``.

    The values go to ``logs`` as ``<split>_exact_auc``, ``<split>_exact_eff1`` and, with a zone, ``<split>_exact_zone_auc`` and ``<split>_exact_zone_eff1``
    (``<split>``: ``train`` or ``val``), so a ``ModelCheckpoint`` or a ``CSVLogger`` placed AFTER this callback can read them.
    """

    def __init__(self, train_ds, val_ds, batches=300, output="trigger", zone_key="in_zone"):
        super().__init__()
        self.train_ds, self.val_ds, self.batches, self.output, self.zone_key = train_ds, val_ds, batches, output, zone_key

    @staticmethod
    def _auc_eff(scores, labels, positives):
        """(exact AUC, efficiency at 1 % of the negatives) of the ``positives`` mask against the negatives (label 0)."""
        finite = np.isfinite(scores)                      # a NaN score (a diverged filter) must not kill the training in on_epoch_end: it is left out, as the AUC of the statistics does
        negatives, positives = (labels == 0) & finite, positives & finite
        if not positives.any() or not negatives.any():
            return float("nan"), float("nan")
        keep = positives | negatives
        cut, _fraction, _mode = pick_threshold_from_scores(scores[negatives], 0.01, "gt")      # a quantile let 0.63 % of integer-valued negatives through, not 1 %
        return float(roc_auc_score(positives[keep], scores[keep])), float((scores[positives] > cut).mean())

    def _score(self, dataset):
        scores, labels, zone = [], [], []
        for x, y in first_batches(dataset, self.batches):
            # a compiled call, not ``self.model(x)``: the eager call of the quantized hexagonal layers re-materializes their kernels op by op and failed at
            # random on the GPU (InvalidArgumentError in SelectV2 for a batch that works when called again) while the data pipeline was running
            label = np.asarray(y[self.output])
            if label.shape[0] == 0:                                   # a batch every event of which was dropped (a mask on the labels, an upstream trigger)
                continue
            scores.append(np.asarray(self.model.predict_on_batch(x)[self.output]).reshape(label.shape[0], -1)[:, 0])
            labels.append(label.reshape(label.shape[0], -1)[:, 0])
            if self.zone_key in y:
                zone.append(np.asarray(y[self.zone_key]).reshape(label.shape[0], -1)[:, 0])
        if not scores:                                                # an empty stream: nothing to measure (NaN), not an error that would end the training
            return {"all": (float("nan"), float("nan")), "n": 0, **({"zone": (float("nan"), float("nan"))} if self.zone_key else {})}
        scores, labels = np.concatenate(scores), np.concatenate(labels)
        if not (labels == 1).any() or not (labels == 0).any():
            warnings.warn(f"ExactMetrics: the {len(labels)} events of the first {self.batches} batches hold {int((labels == 1).sum())} positives and {int((labels == 0).sum())} negatives: "
                          "the AUC is NaN. The stream is not mixed (a split read in the order of its files?) or `batches` is too small to reach every class.", RuntimeWarning, stacklevel=2)
        out = {"all": self._auc_eff(scores, labels, labels == 1), "n": len(labels)}
        if zone:
            out["zone"] = self._auc_eff(scores, labels, np.concatenate(zone) > 0.5)
        return out

    def on_epoch_end(self, epoch, logs=None):
        values = {}
        for name, dataset in (("train", self.train_ds), ("val", self.val_ds)):
            if dataset is not None:
                values[name] = self._score(dataset)
        text = " ".join(f"{name}_auc={v['all'][0]:.4f} {name}_eff1={v['all'][1]:.4f}" for name, v in values.items())
        zone = " ".join(f"{name}_zone_auc={v['zone'][0]:.4f} {name}_zone_eff1={v['zone'][1]:.4f}" for name, v in values.items() if "zone" in v)
        sizes = " ".join(f"{name}_n={v['n']}" for name, v in values.items())
        print(f"EXACT epoch={epoch + 1} {text} {zone} {sizes}".replace("  ", " "), flush=True)
        if logs is not None:
            for name, v in values.items():
                logs[f"{name}_exact_auc"], logs[f"{name}_exact_eff1"] = v["all"]
                if "zone" in v:
                    logs[f"{name}_exact_zone_auc"], logs[f"{name}_exact_zone_eff1"] = v["zone"]
