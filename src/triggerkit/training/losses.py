"""Training losses for the trigger chain.

Threshold-invariant pairwise-AUC (Wilcoxon-Mann-Whitney) losses, single- and
multi-filter, plus the differentiable soft-OR that lets several branches train
jointly.
"""

import keras
from keras import ops


def _weighted_pairwise(y_true, y_pred, sharpness):
    """Pairwise-AUC loss with a weight per (positive, negative) pair, ``y_true`` = the ``(..., 4)`` ``npe_channels``.

    ``sum_ij w_pos_i * w_neg_j * softplus(-s * (score_i - score_j)) / (n_gamma * sum_j w_neg_j)``, per score column; the columns are summed
    (as in the unweighted multi-filter loss). The denominator does NOT depend on the weights of the gammas: it is the number of gammas
    times the (weighted) number of negatives of the batch, so a batch that holds few gammas of the n_pe range, or only weak ones, gives a
    small loss, as in the average over the whole data set (normalising by the weights themselves would give every batch the same scale and
    make the few weak gammas of a batch dominate the gradient). With weight 1 (gammas) / 1 (NSB) it is exactly the unweighted loss.
    A sample is never paired with itself (a gamma of the ramp is both a positive, weight w, and a negative, weight 1 - w). 0 when the batch
    has no gamma or no negative.
    """
    from triggerkit.training.npe_weighting import LABEL, N_CHANNELS, NEG_WEIGHT, POS_WEIGHT

    y_pred = ops.cast(y_pred, "float32")
    if len(y_pred.shape) == 1:
        y_pred = y_pred[:, None]
    elif len(y_pred.shape) == 3:
        y_pred = ops.reshape(y_pred, [-1, y_pred.shape[-1]])
    channels = ops.reshape(ops.cast(y_true, "float32"), [-1, N_CHANNELS])
    pos, neg = channels[:, POS_WEIGHT], channels[:, NEG_WEIGHT]
    n_pairs = ops.sum(channels[:, LABEL]) * ops.sum(neg)
    pair_weight = pos[:, None] * neg[None, :] * (1.0 - ops.eye(ops.shape(pos)[0]))  # (B, B), no sample against itself
    diff = y_pred[:, None, :] - y_pred[None, :, :]                                # (B, B, F)
    terms = ops.softplus(-sharpness * diff)
    # a pair of weight 0 is not read (an infinite score against itself gives inf - inf, and NaN * 0 would be NaN)
    per_col = ops.sum(pair_weight[:, :, None] * ops.where(pair_weight[:, :, None] > 0.0, terms, ops.zeros_like(terms)), axis=(0, 1))
    return ops.where(n_pairs > 0.0, ops.sum(per_col) / ops.maximum(n_pairs, 1e-12), 0.0)


def _pairwise(y_true, y_pred, sharpness):
    """Unweighted pairwise-AUC loss of scores ``(B, F)`` and 0/1 labels ``(B,)``: per column, the mean of ``softplus(-s * (score_i - score_j))`` over the
    (positive i, negative j) pairs; the columns are summed. 0 when the batch has no positive or no negative.

    Every pair of the batch is computed and the ones that are not (positive, negative) get a weight 0: no array whose size depends on the labels, so the loss
    compiles under every backend (JAX cannot compile a ``boolean_mask``). The value is the one of the mean over the extracted pairs, up to the order of the sums.
    """
    y_true = ops.cast(y_true, "float32")
    pos, neg = ops.cast(y_true > 0.5, "float32"), ops.cast(y_true < 0.5, "float32")
    n_pairs = ops.sum(pos) * ops.sum(neg)
    diff = y_pred[:, None, :] - y_pred[None, :, :]                                # (B, B, F)
    pair, terms = (pos[:, None] * neg[None, :])[:, :, None], ops.softplus(-sharpness * diff)
    per_col = ops.sum(ops.where(pair > 0.0, terms, ops.zeros_like(terms)), axis=(0, 1))     # a pair that is not (positive, negative) is not read
    return ops.where(n_pairs > 0.0, ops.sum(per_col) / ops.maximum(n_pairs, 1.0), 0.0)


class _NoSampleWeight:
    """Mixin of the pairwise-AUC losses: they return ONE number per batch, so a Keras ``sample_weight`` would multiply it (``reduction="sum"``: by the sum of the weights) and never exclude a sample.
    Weight the pairs with ``weighted=True`` and the ``npe_channels`` of ``TriggerDataset(npe_weighting=...)`` instead."""

    def __call__(self, y_true, y_pred, sample_weight=None):
        if sample_weight is not None:
            raise ValueError(f"{type(self).__name__} returns one value per batch and cannot use a sample_weight; use weighted=True with the npe_channels labels (TriggerDataset(npe_weighting=...))")
        return super().__call__(y_true, y_pred)


@keras.utils.register_keras_serializable(package="triggerkit")
class PairwiseAUCLoss(_NoSampleWeight, keras.losses.Loss):
    """Serializable form of the pairwise-AUC loss.

    A closure returned by a factory cannot be saved: Keras stores the *name*
    ``loss`` and has nothing to rebuild it from, so a compiled model fails to
    reload with "Could not locate function 'loss'". Holding ``sharpness`` on a
    registered class instead makes the compiled model round-trip.

    ``reduction="sum"`` is a no-op on the scalar ``call`` returns; it is set so
    no reduction can rescale the value away from the closure's.

    ``weighted=True``: ``y_true`` is the ``(..., 4)`` ``npe_channels`` of ``TriggerDataset(npe_weighting=...)`` and every
    (positive, negative) pair counts with ``positive weight x negative weight``, divided by the number of gammas times the (weighted)
    number of negatives of the batch (see ``_weighted_pairwise`` and ``triggerkit.training.npe_weighting``).
    With weights 1 (gammas) / 1 (NSB) it is exactly the unweighted loss.
    """

    def __init__(self, sharpness=1.0, name="pairwise_auc", reduction="sum", weighted=False, **kwargs):
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.sharpness = float(sharpness)
        self.weighted = bool(weighted)

    def call(self, y_true, y_pred):
        s = self.sharpness
        if self.weighted:
            return _weighted_pairwise(y_true, y_pred, s)
        return _pairwise(ops.reshape(y_true, (-1,)), ops.reshape(ops.cast(y_pred, "float32"), (-1, 1)), s)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(sharpness=self.sharpness, weighted=self.weighted)
        return cfg


@keras.utils.register_keras_serializable(package="triggerkit")
class PairwiseAUCLossMulti(_NoSampleWeight, keras.losses.Loss):
    """Serializable multi-filter pairwise-AUC loss. See ``PairwiseAUCLoss`` (``weighted`` included)."""

    def __init__(self, sharpness=1.0, name="pairwise_auc_multi", reduction="sum", weighted=False, **kwargs):
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.sharpness = float(sharpness)
        self.weighted = bool(weighted)

    def call(self, y_true, y_pred):
        s = self.sharpness
        y_pred = ops.cast(y_pred, "float32")
        if len(y_pred.shape) == 1:
            y_pred = y_pred[:, None]
        elif len(y_pred.shape) == 3:      # (B, boards, F) with (B, boards) labels: one sample per board
            y_pred = ops.reshape(y_pred, [-1, y_pred.shape[-1]])
        if self.weighted:
            return _weighted_pairwise(y_true, y_pred, s)
        return _pairwise(ops.reshape(y_true, (-1,)), y_pred, s)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(sharpness=self.sharpness, weighted=self.weighted)
        return cfg


@keras.utils.register_keras_serializable(package="triggerkit")
class SoftOr(keras.layers.Layer):
    """Probabilistic OR of several branches' pre-threshold scores.

    Replaces a ``Lambda`` wrapping a closure: Keras refuses to deserialize a
    Lambda holding a Python lambda (arbitrary-code-execution risk), which made
    every soft-OR model unloadable. The gates live in the config instead.
    """

    def __init__(self, taus, temps, **kwargs):
        super().__init__(**kwargs)
        self.taus = [float(t) for t in taus]
        self.temps = [float(t) for t in temps]

    def call(self, scores):
        not_fired = None
        for s, tau, temp in zip(scores, self.taus, self.temps):
            s = ops.cast(s, "float32")
            if len(s.shape) == 1:
                s = s[:, None]
            p = ops.sigmoid((s - tau) * temp)
            term = 1.0 - p
            not_fired = term if not_fired is None else not_fired * term
        return 1.0 - not_fired

    def get_config(self):
        cfg = super().get_config()
        cfg.update(taus=self.taus, temps=self.temps)
        return cfg



def make_pairwise_auc_loss(sharpness=1.0, weighted=False):
    """Wilcoxon-Mann-Whitney soft AUC loss (= 1 - soft_AUC).

    For every (gamma, NSB) pair in a batch, penalize when score_NSB >= score_gamma.
    Threshold-invariant: only the *ranking* of gamma vs NSB matters, so the loss
    doesn't fight ``tau`` and isn't sensitive to absolute score scale.

    ``sharpness`` controls how steeply the softplus saturates. Set so
    ``sharpness * typical_gamma_minus_NSB_gap`` is O(1).

    ``weighted=True``: the labels are the ``npe_channels`` of ``TriggerDataset(npe_weighting=...)`` and the pairs are weighted (see
    ``triggerkit.training.npe_weighting``).
    """
    return PairwiseAUCLoss(sharpness=sharpness, weighted=weighted)


def make_pairwise_auc_loss_multi(sharpness=1.0, weighted=False):
    """Multi-filter version of ``make_pairwise_auc_loss``.

    ``y_pred`` is the pooled score with one column per TDSCAN filter, shape
    ``(B, F)``. Each filter is an independent random-restart of the same tiny
    model. We compute the pairwise-AUC loss per column and SUM over columns: the
    sum keeps the filters' gradients independent (column ``f``'s loss only depends
    on column ``f``'s weights), so the F filters train as F parallel restarts in a
    single forward/backward pass. Pick the best one after training.

    ``weighted=True``: see ``make_pairwise_auc_loss``.
    """
    return PairwiseAUCLossMulti(sharpness=sharpness, weighted=weighted)


def soft_or_scores(branch_scores, taus, temps, name="soft_or"):
    """Differentiable soft-OR of several branches' pre-threshold scores.

    Each ``branch_scores[i]`` is a pooled pre-threshold score of shape ``(B, F)``
    (F = parallel TDSCAN filters). We gate each branch through its calibrated
    threshold with a sigmoid -- ``p_i = sigmoid((score_i - tau_i) * temp_i)`` --
    and combine the branches with the probabilistic OR ``1 - prod_i (1 - p_i)``,
    returning a single ``(B, F)`` tensor: filter column ``f`` of the OR couples
    column ``f`` of *every* branch.

    Feed the result to ``make_pairwise_auc_loss_multi`` / the per-filter metrics
    exactly as you would a single chain's pooled score. Because the loss for
    column ``f`` then depends on filter ``f`` of all branches at once, the
    branches train *jointly*: a branch is only rewarded for separating gamma from
    NSB on events the others do not already separate, which is what pushes the
    branches to be complementary rather than redundant.

    ``taus``/``temps`` are per-branch python floats (the calibrated gate of each
    branch). They are gating constants here, not trained: the branches' TDSCAN
    weights move, the gates that define "fire" stay put, so the OR keeps a fixed
    meaning while the score distributions are reshaped under it.
    """
    if not isinstance(branch_scores, (list, tuple)) or len(branch_scores) < 2:
        raise ValueError("soft_or_scores expects a list of >= 2 branch score tensors.")
    if not (len(branch_scores) == len(taus) == len(temps)):
        raise ValueError("branch_scores, taus and temps must have the same length.")

    return SoftOr(taus=taus, temps=temps, name=name)(list(branch_scores))


# ---------------------------------------------------------------------------
# Autoencoder-style training: reconstruct the true Cherenkov image
# ---------------------------------------------------------------------------

def collapse_to_image(y_pred):
    """Reduce a chain output to a per-pixel image ``(B, P)`` by summing over time.

    ``(B, N, T, C)`` -> sum over T, then over C; ``(B, N, T)`` -> sum over T;
    ``(B, N)`` is already an image; anything else is flattened per sample.
    """
    y_pred = ops.cast(y_pred, "float32")
    rank = len(y_pred.shape)
    if rank == 4:
        img = ops.sum(y_pred, axis=2)                    # (B, N, C)
        return ops.squeeze(img, axis=-1) if img.shape[-1] == 1 else ops.sum(img, axis=-1)
    if rank == 3:
        return ops.sum(y_pred, axis=2)                   # (B, N)
    if rank == 2:
        return y_pred
    return ops.reshape(y_pred, (ops.shape(y_pred)[0], -1))


def _per_sample_reconstruction_mse(y_true, y_pred):
    y_true = ops.cast(y_true, "float32")
    if len(y_true.shape) > 2:
        y_true = ops.reshape(y_true, (ops.shape(y_true)[0], -1))
    return ops.mean(ops.square(y_true - collapse_to_image(y_pred)), axis=-1)


@keras.utils.register_keras_serializable(package="triggerkit")
class ReconstructionMSE(keras.losses.Loss):
    """Per-sample MSE between the true image and the time-summed chain output.

    A registered class (not a closure inside ``compile_chain_autoencoder``), so a
    compiled autoencoder model can be saved AND reloaded.
    """

    def __init__(self, name="reconstruction_mse", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        return _per_sample_reconstruction_mse(y_true, y_pred)


@keras.utils.register_keras_serializable(package="triggerkit")
class ReconstructionMSEMetric(keras.metrics.Mean):
    """Running mean of :class:`ReconstructionMSE` (the autoencoder's monitored metric)."""

    def __init__(self, name="recon_mse_metric", **kwargs):
        super().__init__(name=name, **kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(_per_sample_reconstruction_mse(y_true, y_pred), sample_weight)
