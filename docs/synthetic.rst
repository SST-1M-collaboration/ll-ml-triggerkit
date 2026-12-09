Synthetic events: ``triggerkit.synthetic``
==========================================

:mod:`triggerkit.synthetic` draws gammas, protons, muons and night-sky background (NSB) for the SST-1M trigger without running CORSIKA or
sim_telarray. The showers come from statistical laws fitted on the simulated productions (no event list is stored: the laws are tables of
distributions); the NSB follows the sim_telarray recipe with the numbers of its configuration. Each event is new, so a training can draw a fresh
event for every step instead of reading files.

.. warning::

   **Protons and muons have known gaps.** They are validated on what the trigger sees and by a training test, but not everywhere: big synthetic
   protons (above ~200-300 p.e.) are too spread and a network can tell them from simulated ones; faint synthetic muons (12-30 p.e.) are less
   ring-like than simulated ones. Read the table below and the docstrings of :mod:`triggerkit.synthetic.protons` and
   :mod:`triggerkit.synthetic.muons` before using them. Creating a :class:`~triggerkit.synthetic.ProtonGenerator` or a
   :class:`~triggerkit.synthetic.MuonGenerator` emits a :class:`~triggerkit.synthetic.KnownGapsWarning` that says the same.

What a generator gives
----------------------

A shower generator (:class:`~triggerkit.synthetic.GammaGenerator`, :class:`~triggerkit.synthetic.ProtonGenerator`,
:class:`~triggerkit.synthetic.MuonGenerator`) gives, for each ``event()``:

* the noise-free signal ``(432, 82)`` float32 in ADC, per patch, BEFORE the FADC clip: the same thing as ``true_signal_r0_alpha`` in a converted
  simulation (``triggerkit-convert --true-signal``), on the same time axis (the p.e. start around sample 19.5);
* the true p.e. per patch ``(432,)`` int32 (``true_image``);
* a dict of what was drawn (n_pe, position, orientation, the numbers of the law, and every p.e.: ``pixel``, start ``time``, ``amplitude``).

By default the event sits where the production put it: the p.e. start around sample 19.5 (gammas 5-95 % 15.9-20.8, protons 15.7-21.7, muons
19.0-19.9). ``event(t0=...)`` places it elsewhere: all the p.e. move together so that the median of their start times is ``t0`` (samples, may be
fractional), the delays inside the shower are kept, and what falls outside the 82 samples is cut. The other draws are the same with or without
``t0``.

:class:`~triggerkit.synthetic.NsbGenerator` gives the signed patch sums ``(432, 82)`` int16 of a noise event, before the clip. Adding the two,
rounding and clipping gives an ``r0alpha``:

.. code-block:: python

   import numpy as np
   from triggerkit.synthetic import GammaGenerator, NsbGenerator, PATTERN_EVENTS

   gammas, nsb = GammaGenerator(seed=1), NsbGenerator(seed=2)
   events = []
   for i in range(10_000):
       if i and i % PATTERN_EVENTS == 0:
           nsb.new_pattern()                     # new efficiency, gain and pedestal per pixel: a new sim_telarray run
       signal, true_image, info = gammas.event()
       events.append(np.clip(np.rint(nsb.event() + signal), 0, 255).astype(np.uint8))

The laws fitted on ``dataset_hdf5_v1`` (2026-12-07 / 08) are shipped with the package and are the default; ``law=`` takes another one
(``ShowerLaw.load(path)``, ``ProtonLaw.load(path)``, ``MuonLaw.load(path)``). A generator works in one process; for a training stream, start
worker processes and give each its own generators and seeds (the NSB generator uses numba's random generator, which is global to a process).

What was validated
------------------

All against the simulated events of ``dataset_hdf5_v1``, on files never used by the fits.

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Kind
     - Validated
     - Not reproduced
   * - Gammas
     - The hex CNN of the full camera trained on an infinite stream of synthetic gammas on synthetic NSB: 1.102 % efficiency at 50 kHz on the
       simulated test set, against 1.099 % trained on the simulation (4 seeds); per n_pe bin within about 1 point.
     - No known gap at that level. Not modelled: the per-pixel gain spread, the rounding of each pixel before the sum.
   * - NSB
     - Signed patch sums: sd 14.310 against 14.317, same skewness, kurtosis and autocorrelation; thresholds at 50 kHz patch7 222 / 221, TDSCAN
       1028 / 1032. All-synthetic training 1.094 +- 0.002 % against 1.099 +- 0.002 %.
     - Nothing beyond the sim_telarray configuration (no voltage drop, no afterpulses beyond the single-p.e. table).
   * - Protons
     - Brightest patch7 (p.e. and ADC), patches >= 1 and >= 3 p.e. within a few % from 12 to ~300 p.e. Training test: a CNN trained to reject
       synthetic protons rejects simulated ones as well as one trained on simulated protons (AUC gamma vs proton 0.547 / 0.553).
     - Events above ~200-300 p.e. too spread (brightest patch 55 against 95 p.e. above 300 p.e.); a network separates big synthetic protons
       from gammas better than simulated ones (AUC 0.84-0.91 against 0.70-0.72). A few too many islands at 50-300 p.e. Diffuse time spread a
       little too wide.
   * - Muons
     - Brightest patch7, patches >= 1 and >= 3 p.e. within a few % from 12 to > 200 p.e. Training test: AUC gamma vs muon 0.707 / 0.710; the
       network finds nothing that tells synthetic muons from simulated ones overall.
     - Faint muons (12-30 p.e.) less ring-like: rejected less well by a network trained on them (AUC 0.33 / 0.44 against 0.42 / 0.48). A few too
       many muons above 500 p.e. No events below the Cherenkov threshold (0.4 % of the production), no time gradient along the ring.

The training test used for protons and muons: the same hex CNN trained to keep the gammas and reject the NSB, the protons and the muons, once with
simulated protons and muons, once with synthetic ones, everything else identical; both judged on the same simulated test protons and muons. One
seed each (60 and 25 epochs).

Refitting a law on another production
--------------------------------------

:mod:`triggerkit.synthetic.measure` measures the noise-free truth of converted simulations (``--true-signal``); the laws are fitted on it:

.. code-block:: python

   from triggerkit.synthetic import Library, MuonLaw, ProtonLaw, ShowerLaw
   from triggerkit.synthetic.measure import measure_gammas, measure_muons, measure_protons

   gamma_law = ShowerLaw.fit(Library(measure_gammas(gamma_files)))
   gamma_law.save("gamma_law.npz")
   proton_measures = measure_protons(proton_files)
   proton_law = ProtonLaw.fit(proton_measures, gamma_law.kernel)
   proton_law.size_closure(proton_measures)               # corrects the size of the main islands (a few minutes)
   proton_law.save("proton_law.npz")
   muon_law = MuonLaw.fit(measure_muons(muon_files, law=MuonLaw.load()), gamma_law.kernel)
   muon_law.save("muon_law.npz")

The muons need a first law for their measurement (the camera map and the Cherenkov angle of the production, to measure the light around the known
ring): the shipped one for an SST-1M production; for another camera or optics, fit a first law on a first pass with any law, measure again with it,
and fit again. Keep the test files out of the fits. A refitted law is only as validated as the checks you run on it: the numbers above are for the
shipped laws.
