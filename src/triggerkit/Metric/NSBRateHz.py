import keras
from keras import ops
from keras.saving import register_keras_serializable
from triggerkit.Helper.NSBRate import compute_trig_rate_from_pred

@register_keras_serializable(package="Trigger")
class NSBRateHz(keras.metrics.Metric):
    """NSB trigger rate in Hz over the batches seen: the fraction of the NSB events (label 0) that fire, divided by the duration of one window.

    ``window_size_sec``: the duration of the window the chain looks at, in SECONDS (``chain.window_size``, e.g. 82 x 4 ns = 3.28e-7).
    ``hard``: an event fires when ``y_pred > 0.5`` (a probability; with a threshold layer of ``comparison="ge"`` a score exactly at tau is not counted);
    otherwise ``y_pred`` itself is summed (a soft count, differentiable). ``window_size_ns``: the former name of ``window_size_sec``, kept so that models
    saved with it still load; despite its name it always held SECONDS.
    """

    def __init__(self, window_size_sec=None, name="nsb_rate_hz", hard=False, window_size_ns=None, **kwargs):
        super().__init__(name=name, **kwargs)
        if window_size_sec is None:
            window_size_sec = window_size_ns
        if window_size_sec is None:
            raise TypeError("NSBRateHz needs window_size_sec, the duration of a window in seconds (e.g. chain.window_size)")
        self.window_sec = float(window_size_sec)
        self.hard = hard
        self.trig_sum = self.add_weight(name="trig_sum", initializer="zeros")
        self.bg_count = self.add_weight(name="bg_count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        rate_hz, total_trig_bg_events, total_bg_events = compute_trig_rate_from_pred(y_true, y_pred, window_size_sec=self.window_sec, hard=self.hard)

        self.trig_sum.assign_add(total_trig_bg_events)
        self.bg_count.assign_add(total_bg_events)

    def result(self):
        p_bg = self.trig_sum / (self.bg_count + 1e-6)
        return p_bg / self.window_sec

    def reset_state(self):
        self.trig_sum.assign(0.0)
        self.bg_count.assign(0.0)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'window_size_sec': self.window_sec,
            'hard': self.hard
        })
        return config