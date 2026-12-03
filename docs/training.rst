Training: n_pe weighting, particles, and maps of the true signal
================================================================

This page covers the training-side tools of :mod:`triggerkit.training` and the dataset options they read. The data pipeline is in :doc:`dataset`.

Which events are learned from
-----------------------------

``TriggerDataset`` reads gammas (label 1) and NSB (label 0). Protons and muons are optional:

``train_on=("gamma", "nsb", "proton", "muon")``
   the sources the training reads. Protons and muons are extra **negatives** (unless ``positive_types`` says otherwise): the binary label stays gamma = 1 against everything else = 0, and each batch carries
   ``features["particle"]`` (the type code: 0 NSB, 1 gamma, 2 proton, 3 muon) and ``features["particle_weight"]`` (the latter only when an extra type is trained).
``negative_weights={"proton": 0.3, "muon": 0.0}``
   the weight of an extra type as a negative (default 1). With ``npe_weighting`` it multiplies their negative weight in ``features["npe_channels"]``; without
   it, use ``features["particle_weight"]`` as the sample weight. 0 reads the type without learning from it.
``positive_types=("muon",)``
   extra types of ``train_on`` that are **positives** (label 1, like the gammas): the trigger is trained to fire on them. They are weighted by ``npe_weighting`` like a gamma, are
   never down-weighted, and have no ``negative_weights``. ``features["particle"]`` still tells the types apart.
``watch=["proton", "muon"]``, ``watch_max=N``
   sources that are **evaluated, not learned from**. ``dataset.watch_datasets()`` gives one ``tf.data`` per entry, read like the validation gammas (no shuffle,
   no NSB). ``watch_max`` caps the events read per source: a statistic that divides by the simulated total must scale it by the same fraction. A type the
   training also reads (``"gamma"``, or a type of ``train_on``) is watched on its validation files only.

The :class:`~triggerkit.training.particle_rates.ParticleRates` callback prints, every epoch, what the model does with each type at the cut that keeps a given fraction of the NSB::

   PARTICLES epoch=3 cut=-8.123 nsb=0.0100 gamma=0.3612 proton=0.0214 muon=0.4033

and logs ``val_<type>_at_nsb``.

Rejecting the protons and catching the muons, in a range of n_pe
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The options above together, with a binary cross-entropy. The protons are negatives, the muons positives, and only the showers with 50 to 200 p.e. push the model up
(``n_cut`` / ``n_max`` give the metrics the same range):

.. code-block:: python

   import tensorflow as tf
   from triggerkit.data import Simulation, TriggerDataset
   from triggerkit.data.simulation import PARTICLES
   from triggerkit.training import NpeWeighting, ParticleRates, bce_target_and_weight, eval_targets
   from triggerkit.training.exact_metrics import ExactMetrics

   def in_range(n_pe):                                             # a window: "ramp" and "hard" have no upper end
       return tf.cast(tf.logical_and(n_pe >= 50.0, n_pe <= 200.0), tf.float32)

   sim = Simulation(gamma=gamma_files, proton=proton_files, muon=muon_files, nsb=nsb_files)
   dataset = TriggerDataset(sim, batch_size=64, tel_id_only=1,
                            train_on=("gamma", "nsb", "proton", "muon"),
                            negative_weights={"proton": 1.0},       # a proton counts as much as a NSB event; 0: read, not learned from
                            positive_types=("muon",),               # label 1, like the gammas
                            npe_weighting=NpeWeighting(50, 200, shape=in_range, below="ignore", n_cut=50, n_max=200))
   raw_train, raw_val = dataset.train_val_datasets()

   def pack(features, label):                                      # what the loss reads: [target, weight] per event
       target, weight = bce_target_and_weight(features["npe_channels"])
       return features["waveform"], {"trigger": tf.stack([target, weight], axis=-1)}

   def weighted_bce(y_true, y_pred):                               # the model gives a logit, (B, 1), under the name "trigger"
       target, weight = y_true[..., 0], y_true[..., 1]
       bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=y_pred[..., 0])
       return tf.math.divide_no_nan(tf.reduce_sum(weight * bce), tf.reduce_sum(weight))

   def pack_eval(features, label):                                 # ExactMetrics: hard label and "in the range", the protons left out of the negatives
       keep = features["particle"] != PARTICLES["proton"]
       return (tf.boolean_mask(features["waveform"], keep),
               {name: tf.boolean_mask(value, keep) for name, value in eval_targets(features["npe_channels"]).items()})

   def pack_particles(features, label):                            # ParticleRates: the type of every event
       return features["waveform"], {"particle": features["particle"]}

   model.compile(optimizer="adam", loss={"trigger": weighted_bce})
   model.fit(raw_train.map(pack), validation_data=raw_val.map(pack), epochs=30,
             callbacks=[ExactMetrics(raw_train.map(pack_eval), raw_val.map(pack_eval)), ParticleRates(raw_val.map(pack_particles))])

What each event weighs in that loss: a gamma or a muon of the range, target 1 and weight 1; outside the range, weight 0 (it does not count in the loss: the model is free; its label stays 1 for the metrics); a NSB event, target 0 and
weight 1; a proton, target 0 and its ``negative_weights``. ``examples/train_realnoise.py`` is this recipe as a script that runs, on real noise merged on the fly (``RealNoise``: not validated yet, do not use for now; :doc:`real_noise`). For a model that decides board by board (the n_pe of a shower is then counted
on the patches each FPGA board owns) see :doc:`boards` and ``examples/train_hexcnn_boards_npe.py``.

Exact metrics per epoch
~~~~~~~~~~~~~~~~~~~~~~~

Keras' ``AUC(from_logits=True)`` bins the sigmoid of the logit between 0 and 1; the logits of a trigger are very negative, almost every event falls in the first bin and the metric says
little. The :class:`~triggerkit.training.exact_metrics.ExactMetrics` callback scores a fixed number of batches of the training stream and of the validation set once per epoch and prints the exact
AUC and ``eff1``, the efficiency on the positives at the cut that keeps 1 % of the negatives::

   EXACT epoch=3 train_auc=0.7551 train_eff1=0.3840 val_auc=0.7569 val_eff1=0.3900 train_zone_auc=... train_zone_eff1=... val_zone_auc=... val_zone_eff1=... train_n=19200 val_n=19200

The ``zone`` values count only the positives in the n_pe zone of the ``NpeWeighting`` (against all the negatives): the numbers to follow for a model trained on a range. Its datasets give
``(inputs, targets)`` with the HARD label under the name of the model output and, optionally, ``in_zone``: :func:`~triggerkit.training.npe_weighting.eval_targets` builds both from
``features["npe_channels"]``. The values go to ``logs`` as ``<split>_exact_auc``, ``<split>_exact_eff1``, ``<split>_exact_zone_auc`` and ``<split>_exact_zone_eff1``. It is imported from
``triggerkit.training.exact_metrics`` (``triggerkit.training`` does not re-export it).

.. note::
   Efficiencies are *triggered / simulated*. Nothing weights the types by their natural flux, so no rate of protons or muons in Hz follows from them.

Weighting the gammas by their photoelectrons
--------------------------------------------

Here "gamma" means every event of label 1 (the ``positive_types`` too) and "NSB" every event of label 0 (protons too); the NSB side is never weighted by n_pe, protons keep ``negative_weights``. The zone of the metrics has a lower bound (``n_cut``) and an optional upper one (``n_max``): a weight window such as 50-200 needs ``n_cut=50, n_max=200`` so that the metrics count what the loss fires on.

See :class:`~triggerkit.training.npe_weighting.NpeWeighting` and :doc:`dataset`. The dataset adds ``features["npe_channels"]``, ``(B, 4)`` = ``[label, positive weight,
negative weight, in zone]``. Use :func:`~triggerkit.training.npe_weighting.bce_target_and_weight` to turn them into the soft target and sample weight of a binary
cross-entropy, :func:`~triggerkit.training.npe_weighting.zone_labels` for the metrics (the gammas of the zone against the NSB).

Maps of the true signal
-----------------------

The event label says that a gamma is there. The true signal (``targets=("class", "true_signal")``, files converted with ``--true-signal``, see :doc:`conversion`)
says **where and when**. A head that predicts a map of it, trained next to the trigger score, tells the model what to look at, like the ``true_image`` mask of
a CNN. :mod:`triggerkit.training.signal_maps` has the pieces:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Name
     - What it does
   * - ``signal_mask(true_signal, min_adc, reduce_time=False)``
     - 0/1 map of the cells above ``min_adc`` ADC: ``(B, N, T)`` (patch and sample), or ``(B, N)`` with ``reduce_time=True`` (any sample of the window).
   * - ``receptive_field_dilation(tdscan_layer)``
     - returns ``dilate(mask)``: a cell is positive when the signal is anywhere in the window of the layer (the patch, its neighbours,
       ``t - eps_t .. t + eps_t``). A sliding window gives a score map with that blur, not the mask of one sample.
   * - ``map_target(channels, mask)``
     - ``(B, ..., 2)`` = ``[target, weight]`` with the event's n_pe weight; an NSB event has an all-zero target.
   * - ``MapLogit``
     - ``scale * (map - bias)`` per filter, training only: the score of a TDSCAN has no scale of its own.
   * - ``BalancedMapBCE``
     - BCE where, per event (and filter), the mean over the signal cells and the mean over the other cells are added, so a few signal cells do not drown.
       Works on ``(B, N, T, F)`` maps (one per filter) and on ``(B, N)`` maps.

A TDSCAN with a map head, trained with the pairwise AUC loss on its pooled score:

.. code-block:: python

   import keras
   from triggerkit import training
   from triggerkit.training import (BalancedMapBCE, MapLogit, NpeWeighting, map_target, receptive_field_dilation, signal_mask)

   dataset = TriggerDataset(sim, batch_size=32, tel_id_only=1, targets=("class", "true_signal"),
                            npe_weighting=NpeWeighting(30, 50, shape="ramp", below="ignore"), window=Fixed(16, 50))
   dilate = receptive_field_dilation(tdscan_layer)
   score = threshold_layer.input                                   # (B, F): the pooled score, what the trigger compares with its threshold
   logits = MapLogit(name="map")(tdscan_layer.output)              # (B, N, T, F): the map that is pooled
   model = keras.Model(chain.model_inputs(), {"score": score, "map": logits})
   model.compile(optimizer="adam",
                 loss={"score": training.make_pairwise_auc_loss_multi(sharpness=1.0, weighted=True), "map": BalancedMapBCE()},
                 loss_weights={"score": 1.0, "map": 1.0})

   def pack(features, label):
       channels = features["npe_channels"]
       mask = dilate(signal_mask(features["true_signal"], min_adc=16.0))          # 16 ADC: the first edge of the score quantizer
       return features["waveform"], {"score": channels, "map": map_target(channels, mask)}

A CNN with a mask head that gives one logit per patch needs no dilation (it has no sliding window)::

   mask = signal_mask(features["true_signal"], 16.0, reduce_time=True)       # (B, N): the patches that carry signal INSIDE the window
   y = {"mask": map_target(features["npe_channels"], mask)}                  # with loss BalancedMapBCE() on the "mask" output

This differs from ``true_image >= n``, which counts the photoelectrons of the whole readout, whatever the window the model sees.

Pitfalls
--------

* The first edge of the TDSCAN score quantizer is 16 ADC: below it the TDSCAN sees nothing, so a mask with a lower cut asks it for what it cannot see.
* ``true_signal`` is the model of the noise-free signal, validated on bright showers only; gammas with fewer than 9 stored photoelectrons have zeros.
* The NSB events of the validation are all among the training ones (:doc:`dataset`): a validation NSB metric is optimistic for a model that can learn noise windows.
* A validation set of one NSB file makes the AUC jump from epoch to epoch (single epochs reach 0.97 to 1.0 on a model that holds 0.91 the rest of the time).
  Judge the trend, or use more NSB files, not the best epoch.
