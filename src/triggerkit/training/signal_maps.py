"""Map targets built from the noise-free signal of the events (``targets=("class", "true_signal")``), and the loss that trains a model on them.

The event label says that a gamma is there; the true signal says WHERE and WHEN: ``features["true_signal"]`` is ``(B, patches, samples)`` in ADC, cut to the window
like the waveform. A head that predicts a map of it, trained next to the trigger score, tells the model what to look at, like the ``true_image`` mask of the CNN.

* :func:`signal_mask` turns the true signal into a 0/1 map: ``(B, N, T)`` (patch and sample), or ``(B, N)`` (a patch is in when the signal is above the cut at
  any sample of the window).
* :func:`receptive_field_dilation` widens a ``(B, N, T)`` mask to what a TDSCAN reads: a cell is positive when the signal is anywhere in its window (the patch,
  its neighbours, ``t - eps_t .. t + eps_t``). The sliding window of the TDSCAN gives a score map with that blur, not the mask of the single sample.
* :func:`map_target` packs the mask with the event's weight (the n_pe weighting) into the ``(B, ..., 2)`` target of :class:`BalancedMapBCE`.
* :class:`MapLogit` turns a score map into logits (training only), :class:`BalancedMapBCE` is the loss.

For a TDSCAN, with the map before the global pooling (``B, N, T, F``)::

    dilate = receptive_field_dilation(tdscan_layer)
    logits = MapLogit(name="map")(tdscan_layer.output)
    model = keras.Model(inputs, {"score": score, "map": logits})
    model.compile(loss={"score": pairwise_auc_loss, "map": BalancedMapBCE()}, loss_weights={"score": 1.0, "map": 1.0})
    # in the data pipeline, with the channels of ``npe_weighting``:
    mask = dilate(signal_mask(features["true_signal"], min_adc))
    y = {"score": features["npe_channels"], "map": map_target(features["npe_channels"], mask)}

For a CNN whose mask head gives one logit per patch, ``(B, N)``, no dilation is needed (the model has no sliding window): ``mask = signal_mask(true_signal, min_adc,
reduce_time=True)``, then ``y = {"mask": map_target(channels, mask)}`` with the same loss. The mask is then "the patches that carry signal INSIDE the window the model
sees", where ``true_image >= n`` counts the photoelectrons of the whole readout.
"""
import keras
import numpy as np
from keras import ops

from triggerkit.training.npe_weighting import bce_target_and_weight

__all__ = ["BalancedMapBCE", "MapLogit", "map_target", "receptive_field_dilation", "signal_mask"]


def signal_mask(true_signal, min_adc, reduce_time=False):
    """0/1 float map of the cells whose true signal is ABOVE ``min_adc`` ADC: ``(B, N, T)``, or ``(B, N)`` with ``reduce_time=True`` (any sample of the window).

    The first edge of the TDSCAN score quantizer is 16 ADC: under it the TDSCAN sees nothing, so it is a natural ``min_adc`` for a map the TDSCAN has to find.
    """
    mask = ops.cast(true_signal > min_adc, "float32")
    return ops.max(mask, axis=-1) if reduce_time else mask


def receptive_field_dilation(tdscan_layer):
    """``dilate(mask)``: ``(B, N, T)`` 0/1 -> 1 where the signal is inside the window of the layer (its neighbours and t - eps_t .. t + eps_t).

    Built from the layer itself: ``neigh_idx`` (N, K), -1 for a missing neighbour, the patch itself included, and ``eps_t``. At the borders of the window of samples a
    cell only sees the samples that exist.
    """
    neigh = np.asarray(tdscan_layer.neigh_idx)                                   # (N, K), numpy
    valid = (neigh >= 0).astype(np.float32)[None, :, :, None]
    safe = np.where(neigh < 0, 0, neigh).astype(np.int32)
    width = 2 * int(tdscan_layer.eps_t) + 1

    def dilate(mask):
        around = ops.take(mask, ops.convert_to_tensor(safe), axis=1) * ops.convert_to_tensor(valid)      # (B, N, K, T): the K patches the window of n reads
        space = ops.max(around, axis=2)                                          # (B, N, T)
        n, t = (space.shape[i] if space.shape[i] is not None else ops.shape(space)[i] for i in (1, 2))
        flat = ops.reshape(space, (-1, t, 1))
        flat = ops.max_pool(flat, pool_size=width, strides=1, padding="same", data_format="channels_last")    # the samples t - eps_t .. t + eps_t
        return ops.reshape(flat, (-1, n, t))

    return dilate


def map_target(channels, mask):
    """``(B, ..., 2)`` = ``[target, weight]`` for :class:`BalancedMapBCE`, from the ``(B, 4)`` n_pe channels of the event and a ``(B, ...)`` 0/1 mask.

    A gamma the n_pe weighting counts keeps its mask as the target; one it ignores (weight 0) contributes nothing; an NSB event has an all-zero target (every cell
    is a negative) and its weight, 1. ``channels`` is ``features["npe_channels"]`` of ``TriggerDataset(npe_weighting=...)``.
    """
    mask = ops.convert_to_tensor(mask, dtype="float32")
    event_target, event_weight = bce_target_and_weight(channels)
    shape = (-1,) + (1,) * (len(mask.shape) - 1)
    target = mask * ops.reshape(event_target, shape)
    weight = ops.broadcast_to(ops.reshape(event_weight, shape), ops.shape(target))
    return ops.stack([target, weight], axis=-1)


@keras.utils.register_keras_serializable(package="triggerkit")
class MapLogit(keras.layers.Layer):
    """``logit = scale * (map - bias)``, one scale and one bias per filter (last axis): the score of the TDSCAN has no scale of its own. Training only."""

    def __init__(self, scale=0.25, bias=8.0, **kwargs):
        super().__init__(**kwargs)
        self.init_scale, self.init_bias = float(scale), float(bias)

    def build(self, input_shape):
        n = int(input_shape[-1])
        self.scale = self.add_weight(name="scale", shape=(n,), initializer=keras.initializers.Constant(self.init_scale))
        self.bias = self.add_weight(name="bias", shape=(n,), initializer=keras.initializers.Constant(self.init_bias))

    def call(self, x):
        return self.scale * (x - self.bias)

    def get_config(self):
        return {**super().get_config(), "scale": self.init_scale, "bias": self.init_bias}


@keras.utils.register_keras_serializable(package="triggerkit")
class BalancedMapBCE(keras.losses.Loss):
    """BCE of map logits against ``y_true = (B, ..., 2)`` = ``[target, weight]`` (the weight is the event's, from the n_pe weighting; see :func:`map_target`).

    The logits are ``(B, *cells)`` or ``(B, *cells, F)`` with one map per filter; ``target`` is ``(B, *cells)`` and the same for every filter. The signal cells are
    few: per event (and filter), the mean over the signal cells and the mean over the other cells are added, so an event does not drown its own signal. An NSB
    event has only the second term. The sum over the filters keeps their gradients independent (random restarts, as in the pairwise AUC loss).
    """

    def __init__(self, name="balanced_map_bce", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        target, weight = ops.cast(y_true[..., 0], "float32"), ops.cast(y_true[..., 1], "float32")       # (B, *cells)
        logits = ops.cast(y_pred, "float32")
        rank = len(target.shape)
        if rank < 2:
            raise ValueError(f"BalancedMapBCE needs a map per event, (B, cells..., 2) targets; got y_true of shape {y_true.shape}")
        per_filter = len(logits.shape) == rank + 1
        event_weight = ops.reshape(weight, (ops.shape(weight)[0], -1))[:, 0]                                # (B,)
        cells = tuple(range(1, rank))
        if per_filter:
            target, labels = target[..., None], target[..., None] * ops.ones_like(logits)                  # the same target for every filter
        else:
            labels = target
        bce = ops.binary_crossentropy(labels, logits, from_logits=True)
        w_pos, w_neg = target, 1.0 - target
        pos = ops.divide_no_nan(ops.sum(bce * w_pos, axis=cells), ops.sum(w_pos, axis=cells))      # (B, [F])
        neg = ops.divide_no_nan(ops.sum(bce * w_neg, axis=cells), ops.sum(w_neg, axis=cells))
        total = pos + neg
        if per_filter:
            return ops.sum(total * event_weight[:, None], axis=-1)                                  # (B,)
        return total * event_weight
