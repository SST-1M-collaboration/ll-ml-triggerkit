from keras import ops


def compute_trig_rate_from_pred(y_true, y_pred, window_size_sec, hard=True, from_logits=False):
    """``(rate in Hz, triggered background events, background events)`` of a batch: the background events (label 0) whose prediction is above 0.5 (``hard``), or
    the sum of their predictions (a differentiable count), over their number and the duration of a window.

    The background is selected with a 0/1 weight, not extracted: no array whose size depends on the labels (JAX cannot compile a ``boolean_mask``)."""
    y_true = ops.reshape(ops.cast(y_true, "float32"), (-1,))
    y_pred = ops.reshape(ops.cast(y_pred, "float32"), (-1,))

    # Convert logits -> probabilities if needed
    if from_logits:
        y_pred = ops.sigmoid(y_pred)

    background = ops.cast(ops.equal(y_true, 0.0), "float32")           # 1 for a background event
    if hard:
        trig = ops.cast(y_pred > 0.5, "float32")                       # non-differentiable
    else:
        trig = y_pred                                                  # differentiable proxy (soft count)

    # where, not a product: the prediction of a signal event is not read at all (a NaN there does not reach the rate, as with the former boolean_mask)
    total_trig_bg_events = ops.sum(ops.where(background > 0, trig, ops.zeros_like(trig)))
    total_bg_events = ops.sum(background)

    rate_hz = (total_trig_bg_events / (total_bg_events + 1e-6)) / ops.cast(window_size_sec, "float32")
    return rate_hz, total_trig_bg_events, total_bg_events
