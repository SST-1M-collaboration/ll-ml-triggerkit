"""What a model does with each type of particle, at the cut that keeps a given fraction of the NSB, once per epoch.

A loss and a metric for the gammas against the NSB say nothing about protons and muons. This callback scores the validation stream and
the watched sources (``TriggerDataset(watch=[...]).watch_datasets()``, protons and muons that are NOT learned from) with the model in
inference mode, sets the cut on the NSB (the achievable cut whose NSB fraction is closest to ``nsb_fraction``,
:func:`triggerkit.Statistics.metrics.pick_threshold_from_scores`, as the statistics do) and prints the fraction of every type above it::

    PARTICLES epoch=3 cut=-8.123 nsb=0.0100 gamma=0.3612 proton=0.0214 muon=0.4033

The datasets yield ``(inputs, targets)`` as ``ExactMetrics`` expects, and ``targets`` must also hold the event type code
(``features["particle"]``) under ``particle_key``. The values go to ``logs`` as ``val_<type>_at_nsb`` (and ``val_cut``).
"""
import numpy as np
import keras

from triggerkit.data.simulation import PARTICLES
from triggerkit.data.keras_dataset import first_batches
from triggerkit.Statistics.metrics import pick_threshold_from_scores

NAMES = {code: name for name, code in PARTICLES.items()}


class ParticleRates(keras.callbacks.Callback):
    """Print the fraction of every type of particle above the cut that keeps ``nsb_fraction`` of the NSB, once per epoch (see the module docstring).

    Parameters
    ----------
    val_ds : batches (a numpy loader of ``triggerkit.data.keras_dataset``, or a ``tf.data.Dataset``)
        Batches ``(inputs, targets)`` of the validation stream; ``targets[particle_key]`` is the type code of every event (``features["particle"]``).
        The cut is set on its NSB events.
    watch : dict {name: batches} or None
        Sources that are scored with the same cut and not learned from (``triggerkit.data.keras_dataset.watch_batches(dataset)``, or ``TriggerDataset.watch_datasets()``), printed under their name.
    output : str
        Name of the model output that holds the score, when the model returns a dict.
    particle_key : str
        Name of the type code in ``targets``.
    nsb_fraction : float
        Fraction of the NSB events the cut keeps (0.01: 1 %), strictly between 0 and 1.
    batches : int
        Batches scored per dataset and per epoch.

    The values go to ``logs`` as ``val_<type>_at_nsb`` and ``val_cut``.
    """

    def __init__(self, val_ds, watch=None, output="trigger", particle_key="particle", nsb_fraction=0.01, batches=100):
        super().__init__()
        if not 0.0 < nsb_fraction < 1.0:
            raise ValueError(f"nsb_fraction must be in (0, 1), got {nsb_fraction}")
        self.val_ds, self.watch, self.output, self.particle_key = val_ds, dict(watch or {}), output, particle_key
        self.nsb_fraction, self.batches = float(nsb_fraction), int(batches)

    def _score(self, dataset):
        scores, particles = [], []
        for x, y in first_batches(dataset, self.batches):
            if not len(np.asarray(y[self.particle_key]).reshape(-1)):          # a batch every event of which an upstream trigger dropped
                continue
            out = self.model.predict_on_batch(x)               # a compiled call, as ExactMetrics: the eager call of the quantized hexagonal layers failed at random on the GPU
            out = out[self.output] if isinstance(out, dict) else out
            scores.append(np.asarray(out).reshape(len(out), -1)[:, 0])
            particles.append(np.asarray(y[self.particle_key]).reshape(-1))
        if not scores:
            return np.zeros(0), np.zeros(0, dtype=int)
        return np.concatenate(scores), np.concatenate(particles).astype(int)

    def on_epoch_end(self, epoch, logs=None):
        scores, particles = self._score(self.val_ds)
        nsb = scores[particles == PARTICLES["nsb"]]
        if nsb.size == 0:
            print(f"PARTICLES epoch={epoch + 1} no NSB event in the validation stream: no cut", flush=True)
            return
        cut, _fraction, _mode = pick_threshold_from_scores(nsb, self.nsb_fraction, "gt")       # a quantile undershoots on quantized scores
        fractions = {"nsb": float((nsb > cut).mean())}
        for code in sorted(set(particles) - {PARTICLES["nsb"]}):
            fractions[NAMES[code]] = float((scores[particles == code] > cut).mean())
        for name, dataset in self.watch.items():
            watched, _ = self._score(dataset)
            fractions[name] = float((watched > cut).mean()) if watched.size else float("nan")
        text = " ".join(f"{name}={value:.4f}" for name, value in fractions.items())
        print(f"PARTICLES epoch={epoch + 1} cut={cut:.4g} {text}", flush=True)
        if logs is not None:
            logs["val_cut"] = cut
            for name, value in fractions.items():
                logs[f"val_{name}_at_nsb"] = value
