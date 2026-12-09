"""Train on simulated showers merged ON THE FLY with REAL noise: reject the protons, catch the muons, care about a range of n_pe.

WARNING: NOT VALIDATED YET: do not use RealNoise for now. The merge of simulated showers on real noise, its alignment and the efficiencies it gives are still being tested; train and evaluate on the simulated NSB (for example nsb_triggerless of dataset_hdf5_v1) instead. The other parts of this recipe (protons, muons, NpeWeighting, ExactMetrics) are those of
train_boards_triggerless.py, which uses the simulated NSB.

One script for the training options of ``TriggerDataset`` that go together:

* ``RealNoise``: nothing is written. The noise-free signal of every simulated shower (``true_signal_r0`` of files converted with
  ``triggerkit-convert --true-signal``) is added to the RAW pixels of one real pedestal event, then the FADC of that event is run. The NSB rows
  (label 0) are the real pedestal events themselves. Gammas, protons and muons go through the same merge.
* ``train_on`` + ``negative_weights``: the PROTONS are read as negatives of the loss (label 0, like the NSB), with the weight ``PROTON_WEIGHT``
  (1: as much as a NSB event; 0: read, not learned from).
* ``positive_types``: the MUONS are positives (label 1, like the gammas).
* ``NpeWeighting``: only the showers with ``N_LOW <= n_pe <= N_HIGH`` push the model up. Outside the range a gamma or a muon keeps its label and has
  weight 0 (``below="ignore"``); ``n_cut`` / ``n_max`` give the metrics the same range. The NSB and the protons are never weighted by n_pe.
* ``split_nsb``: the real noise FILES are split between training and validation like the gamma files, so a validation shower never sits on a
  noise event the training saw. It needs enough noise files for the split: with ``PERCENT_VALIDATION = 0.2``, at least 5 (fewer round to no
  validation file: a warning, and no validation split).
* ``gamma_rotations``: every training shower is turned by 0, 120 or 240 degrees at random.
* ``ExactMetrics`` and ``ParticleRates``: every epoch, the exact AUC and the efficiency at 1 % of the NSB (all showers, and those of the n_pe range),
  and the fraction of gammas, protons and muons above that cut.

The model is deliberately small (a few convolutions along the time of each patch, no neighbours): it is there to make the script run,
replace ``make_model`` with yours. For the per-board targets (``split="board"``) see ``train_hexcnn_boards.py``.

The files::

    triggerkit-convert --to-process-file gamma_200000.simtel.gz --output-hdf5-file gammas/gamma_200000.hdf5 --true-signal      # same for protons, muons
    triggerkit-convert --to-process-file SST1M2_20261114_0050.fits.fz --output-hdf5-file noise/noise_0050.hdf5 --waveform r0 --no-emulated --pedestal-only

Use the pedestal events of OBSERVATION files: the pedestal events of a dark run (camera closed) are noise too, but not the night sky.

Run it::

    python examples/train_realnoise.py "gammas/*.hdf5" "protons/*.hdf5" "muons/*.hdf5" "noise/*.hdf5"

It prints, every epoch::

    EXACT epoch=3 train_auc=... train_eff1=... val_auc=... val_eff1=... train_zone_auc=... train_zone_eff1=... val_zone_auc=... val_zone_eff1=... train_n=... val_n=...
    PARTICLES epoch=3 cut=... nsb=0.0100 gamma=... proton=... muon=...

and saves ``trigger_realnoise.keras``.
"""
import glob
import sys

import tensorflow as tf
from tensorflow import keras

from triggerkit.cascade import Fixed
from triggerkit.data import RealNoise, Simulation, TriggerDataset
from triggerkit.data.simulation import PARTICLES
from triggerkit.training import NpeWeighting, ParticleRates, bce_target_and_weight, eval_targets
from triggerkit.training.exact_metrics import ExactMetrics

# --- Config ------------------------------------------------------------------
N_LOW, N_HIGH = 50.0, 200.0                     # the n_pe range the training cares about
PROTON_WEIGHT = 1.0                             # weight of a proton as a negative (0: read, not learned from)
TARGET_SAMPLE = 25                              # the sample of the 50 real ones where the peak of every shower lands
T = 16                                          # samples the model takes
WINDOW = Fixed(TARGET_SAMPLE - T // 2, T)       # samples 17..32, the peak in the middle: derived from TARGET_SAMPLE, so that changing one moves the other
N_PATCHES = 432
BATCH_SIZE = 64
EPOCHS = 30
MAX_SAMPLES = 50_000                            # events read per type to train on (1/4 of it to validate)
PERCENT_VALIDATION = 0.2
SEED = 1337


def in_range(n_pe):
    """1 for a shower with N_LOW <= n_pe <= N_HIGH, else 0: the ``shape`` of the ``NpeWeighting`` (a window, where "ramp" and "hard" have no upper end)."""
    return tf.cast(tf.logical_and(n_pe >= N_LOW, n_pe <= N_HIGH), tf.float32)


def make_dataset(gammas, protons, muons, noise):
    sim = Simulation(gamma=gammas, proton=protons, muon=muons,
                     nsb=RealNoise(noise, simulated_charge_drop=0.950, signal="true-signal", target_sample=TARGET_SAMPLE, seed=SEED))
    weighting = NpeWeighting(N_LOW, N_HIGH, shape=in_range, below="ignore", n_cut=N_LOW, n_max=N_HIGH)
    return TriggerDataset(
        sim, batch_size=BATCH_SIZE, tel_id_only=1, percent_validation=PERCENT_VALIDATION, seed=SEED,
        train_on=("gamma", "nsb", "proton", "muon"),            # protons and muons are read as well
        negative_weights={"proton": PROTON_WEIGHT},             # ... the protons as negatives, with this weight
        positive_types=("muon",),                               # ... the muons as positives
        npe_weighting=weighting,                                # adds features["npe_channels"]: [label, positive weight, negative weight, in zone]
        split_nsb=True,                                         # the noise files are split like the gamma files
        window=WINDOW, nsb_roll=False,                          # a roll would only touch the NSB rows, never the merged showers
        gamma_rotations=(0, 120, 240), load_ram=False,
        max_gamma_samples_train=MAX_SAMPLES, max_gamma_samples_val=MAX_SAMPLES // 4,
        max_nsb_samples_train=MAX_SAMPLES, max_nsb_samples_val=MAX_SAMPLES // 4,
        max_extra_samples_train=MAX_SAMPLES, max_extra_samples_val=MAX_SAMPLES // 4)


def make_model():
    """Patches x samples -> one logit. Convolutions along the time of each patch (the same weights for every patch), then the strongest patch and the mean
    over the camera (how much of it is lit) decide. No patch knows its neighbours: a real trigger model does better."""
    inputs = keras.Input((N_PATCHES, T), name="waveform")
    x = keras.layers.Rescaling(1.0 / 32.0)(inputs)
    x = keras.layers.Reshape((N_PATCHES, T, 1))(x)
    x = keras.layers.Conv2D(8, (1, 5), padding="same", activation="relu")(x)
    x = keras.layers.Conv2D(8, (1, 5), padding="same", activation="relu")(x)
    x = keras.layers.MaxPooling2D(pool_size=(1, T))(x)                         # the strongest response in time, per patch: (432, 1, 8)
    x = keras.layers.Dense(8, activation="relu")(x)
    x = keras.layers.Concatenate()([keras.layers.GlobalMaxPooling2D()(x), keras.layers.GlobalAveragePooling2D()(x)])
    x = keras.layers.Dense(16, activation="relu")(x)
    return keras.Model(inputs, {"trigger": keras.layers.Dense(1, name="trigger")(x)})      # (B, 1), a logit


def weighted_bce(y_true, y_pred):
    """Binary cross-entropy on a logit. ``y_true`` is ``(B, 2)`` = ``[target, weight]`` (see ``pack``): the mean is over the weights, so a batch of ignored showers does not count."""
    target, weight = y_true[..., 0], y_true[..., 1]
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=y_pred[..., 0])
    return tf.math.divide_no_nan(tf.reduce_sum(weight * bce), tf.reduce_sum(weight))


def waveform(features):
    return tf.reshape(tf.cast(features["waveform"], tf.float32), (-1, N_PATCHES, T))


def pack(features, label):
    """What the loss reads. Gamma or muon in the range: target 1, weight 1; outside it: weight 0. NSB: target 0, weight 1. Proton: target 0, weight PROTON_WEIGHT."""
    target, weight = bce_target_and_weight(features["npe_channels"])
    return waveform(features), {"trigger": tf.stack([target, weight], axis=-1)}


def pack_eval(features, label):
    """What ``ExactMetrics`` reads: the hard label (1 for a gamma or a muon) and the flag "in the n_pe range". The protons are left out, so that its cut
    and its AUC are those of the showers to catch against the NSB alone; ``ParticleRates`` says what the protons do."""
    keep = features["particle"] != PARTICLES["proton"]
    targets = eval_targets(features["npe_channels"])
    return tf.boolean_mask(waveform(features), keep), {name: tf.boolean_mask(value, keep) for name, value in targets.items()}


def pack_particles(features, label):
    """What ``ParticleRates`` reads: the type of every event."""
    return waveform(features), {"particle": features["particle"]}


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    gammas, protons, muons, noise = (sorted(glob.glob(pattern)) for pattern in sys.argv[1:])
    for name, files in (("gamma", gammas), ("proton", protons), ("muon", muons), ("noise", noise)):
        if not files:
            sys.exit(f"no {name} file matches its pattern")
    print(f"gammas {len(gammas)} files, protons {len(protons)}, muons {len(muons)}; real noise {len(noise)} file(s)", flush=True)
    keras.utils.set_random_seed(SEED)

    dataset = make_dataset(gammas, protons, muons, noise)
    raw_train, raw_val = dataset.train_val_datasets()
    train_ds, val_ds = (d.map(pack, num_parallel_calls=tf.data.AUTOTUNE) for d in (raw_train, raw_val))
    eval_train, eval_val = (d.map(pack_eval, num_parallel_calls=tf.data.AUTOTUNE) for d in (raw_train, raw_val))
    particles_val = raw_val.map(pack_particles, num_parallel_calls=tf.data.AUTOTUNE)

    model = make_model()
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"trigger": weighted_bce})
    callbacks = [ExactMetrics(eval_train, eval_val, batches=300),          # EXACT ...: exact AUC and efficiency at 1 % of the NSB, all and in the n_pe range
                 ParticleRates(particles_val, batches=100)]                # PARTICLES ...: gammas, protons and muons above the cut that keeps 1 % of the NSB
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)
    model.save("trigger_realnoise.keras")


if __name__ == "__main__":
    main()
