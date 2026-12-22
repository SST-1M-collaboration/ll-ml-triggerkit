Synthetic events: ``triggerkit.synthetic``
==========================================

:mod:`triggerkit.synthetic` draws gammas, protons, muons and night-sky background (NSB) for the SST-1M trigger without running CORSIKA or
sim_telarray. The showers come from statistical laws fitted on the simulated productions (no event list is stored: the laws are tables of
distributions); the NSB follows the sim_telarray recipe with the numbers of its configuration. Each event is new, so a training can draw a fresh
event for every step instead of reading files.

.. warning::

   **Protons have known gaps, muons a smaller one.** Both are validated on what the trigger sees and by a training test. Big synthetic protons
   (above ~200-300 p.e.) are too spread and a network can tell them from simulated ones. The muons are realistic overall: the network finds nothing
   that tells them from simulated ones; the gap that matters is the faint muons (12-30 p.e., 3 muons in 10), less ring-like than simulated ones.
   Read the table below and the docstrings of :mod:`triggerkit.synthetic.protons` and :mod:`triggerkit.synthetic.muons` before using them. Creating
   a :class:`~triggerkit.synthetic.ProtonGenerator` or a :class:`~triggerkit.synthetic.MuonGenerator` emits a
   :class:`~triggerkit.synthetic.KnownGapsWarning` that says the same.

One event in five lines
-----------------------

A shower generator gives the noise-free light of one shower, the NSB generator gives one noise event; their sum, rounded and clipped, is an
``r0alpha`` event like the one of a converted simulation:

.. code-block:: python

   import numpy as np
   from triggerkit.synthetic import GammaGenerator, NsbGenerator

   gammas, nsb = GammaGenerator(seed=1), NsbGenerator(seed=2)
   signal, true_image, info = gammas.event()             # the gamma, without noise
   r0alpha = np.clip(np.rint(nsb.event() + signal), 0, 255).astype(np.uint8)     # (432, 82) uint8

The two sections below say what each array holds, then :ref:`synthetic-stream` puts the generators in a training stream.

The NSB generator
-----------------

``NsbGenerator(seed=None).event()`` returns the **signed patch sums** of one noise event: ``(432, 82)`` int16, one row per patch, one column
per 4 ns sample. For each of the 1296 pixels it draws the photoelectrons of the night sky (0.120 p.e./ns, the rate of the sim_telarray
configuration), adds the single-p.e. pulse of each one, removes the mean NSB level (the pedestal the trigger subtracts contains it), adds the
electronic noise (1.2 ADC per sample), truncates to an integer and adds the fractional part of the pedestal of the pixel. Then the three pixels of
a patch are summed. The values are signed (they go below zero) and not clipped: the FADC clip to [0, 255] comes after the shower is added. The
module docstring (:mod:`triggerkit.synthetic.nsb`) gives the recipe line by line, with the sim_telarray file and parameter of each step.

On its own, ``np.clip(nsb.event(), 0, 255).astype(np.uint8)`` is a noise-only ``r0alpha``: the NSB class of a training.

**The pixel pattern and** ``new_pattern()``. Three numbers of each pixel do not change from one event to the next in sim_telarray: they are drawn
once per simulation run.

* its relative efficiency (Gaussian, 3 % spread): how many NSB p.e. it sees;
* its relative gain (Gaussian, 1.6 % spread): how many ADC one p.e. gives;
* the fractional part of its pedestal (uniform in [0, 1) plus a small Gaussian): a constant of up to one ADC that every sample of the pixel
  carries.

Together they are the *pattern* of the camera. The pattern sets, for example, the mean of each patch: 1.5 ADC on average, with a spread of 0.67
ADC between patches. ``NsbGenerator`` draws one pattern when it is created and keeps it: ``event()`` never changes it, so every event of one
generator comes from the same "run". ``new_pattern()`` draws a new pattern (new efficiency, gain and pedestal constant for every pixel): the next
events come from a new run. The simulated NSB of a production mixes many runs. A training stream that never calls ``new_pattern()`` shows the
network a single camera, whose fixed patch offsets it could learn. Call ``new_pattern()`` every ``PATTERN_EVENTS`` events (2000, the value used
in the trainings of 2026-12) to mix runs as a production does. Calling it does not restart the random stream.

**Other NSB levels:** ``rate``. ``NsbGenerator()`` is the sim_telarray configuration: 0.120 p.e./ns per pixel at the nominal amplitude 6.57
ADC, with no voltage drop. ``NsbGenerator(rate=r)`` draws the NSB at ``r`` p.e./ns per pixel, and the amplitude then follows the gain of the REAL
camera at that rate:

.. code-block:: python

   from triggerkit.synthetic import NsbGenerator
   from triggerkit.synthetic.nsb import gain_at_rate

   moon = NsbGenerator(seed=2, rate=0.7)        # 700 MHz per pixel, sim_telarray p.e. convention
   moon.fadc_amplitude                          # 6.57 x gain_at_rate(0.7) = 5.31 ADC per p.e.

On real pixels a higher NSB lowers the gain (the voltage drop). The law ``gain_at_rate(r) = 1.026 / (1 + 0.384 ns x r)`` was measured on 16
windows of real SST1M2 pedestal events (Sep-Nov 2026, 0.062 to 2.2 p.e./ns): in each window the rate and the gain were fitted on the variance and
the skewness of the pixels. It falls about twice as fast as sst1mpipe's ``gain_drop_th``. A simulation at a high rate with the nominal gain would
have too much variance: x1.5 at 0.7 p.e./ns. A shower added to this noise must be lowered too, with ``event(nsb_mhz=...)`` of the
next section. That level is in the sst1mpipe convention and has no fixed ratio to ``rate`` (last-but-one limit below): for a level given in MHz,
``RealNsbGenerator`` is simpler, the same number goes to both.

.. list-table:: ``NsbGenerator(rate=r)`` against the real windows: threshold at 50 kHz, simulator / real - 1 (law fitted without the window tested)
   :header-rows: 1
   :widths: 30 35 35

   * - Rate (p.e./ns)
     - patch7
     - TDSCAN
   * - 0.06-0.2
     - -3 to 0 %
     - **-6 to -1 %** (known gap)
   * - 0.22-1.4
     - -1 to +3 % (+7.6 % at 1.17)
     - -2 to +1.5 % (+3.4 % at 1.17)
   * - 2.2
     - -2.0 %
     - -3.7 %

Read the limits before using it:

* **Below ~0.2 p.e./ns, TDSCAN is too easy to trigger**: its threshold at 50 kHz is 4-6 % below the real one. Part of the gap is the non-uniformity
  of the real camera (stars, pixel differences: with each pixel's measured rate it shrinks to 2-4 %); the rest is not explained yet.
* The window at 1.17 p.e./ns lies off the law (its gain is 5 % below it).
* Outside 0.06-2.2 p.e./ns the law is extrapolated.
* ``rate`` is the p.e. rate of sim_telarray. sst1mpipe gives more for the same real data, and the gap is not understood yet: about 2.7 times in the
  16 windows of this law; in the table of ``RealNsbGenerator``, another fit, 2.3 to 2.5 times up to 1000 MHz and 1.8 at 1958 MHz. Say which
  convention a level is quoted in.
* One telescope (SST1M2), one law for all pixels; the nights were picked stable within 1 %.

**Seeds and processes.** ``seed`` takes anything ``numpy.random.default_rng`` takes. It sets the patterns, the Poisson numbers of p.e. (numba's
generator) and the times, amplitudes and noise (a splitmix64 state of the generator). numba's generator is global to a process: two
``NsbGenerator`` in one process share it, and creating the second one reseeds it. Give each worker process its own generator. One event takes
about 2 ms on one core.

The NSB of the real camera
--------------------------

.. warning::

   **Good for training, to be used with caution for anything else.** :class:`~triggerkit.synthetic.RealNsbGenerator` is tuned on real pedestal
   events of one telescope (SST1M2, tel 22) and checked on what the trigger sees. Do not quote a trigger rate or a threshold of the real
   instrument from it: measure those on real pedestal events. Creating one emits a :class:`~triggerkit.synthetic.KnownGapsWarning` that says
   the same; the known gaps are in the docstring of :mod:`triggerkit.synthetic.nsb_real`.

``NsbGenerator`` is the sim_telarray configuration: one NSB level, a uniform camera. ``RealNsbGenerator(nsb_mhz, seed=None)`` gives the same
kind of output, the signed patch sums ``(432, 82)`` int16, for the NSB the **real** camera sees at any level from 101.5 to 3967 MHz. The level
is the one sst1mpipe writes for a real run (MHz, from the variance of the pedestal events), not the p.e. rate of sim_telarray::

    from triggerkit.synthetic import GammaGenerator, RealNsbGenerator
    level = 1000.0                                                  # MHz: a dark night is 100-200, a moon night 1000-4000
    gammas, nsb = GammaGenerator(seed=1), RealNsbGenerator(level, seed=2)
    signal, true_image, info = gammas.event(nsb_mhz=level)          # the voltage drop of the shower at this level
    r0alpha = np.clip(np.rint(nsb.event() + signal), 0, 255).astype(np.uint8)

**Give the level to both.** ``RealNsbGenerator`` lowers the amplitude of its own p.e. when the NSB rises, but it knows nothing of the shower you add. The
signal of the shower generators (gammas, protons, muons) has the voltage drop of the production their laws were fitted on (``NSBmed4``, 300 MHz: a
charge of 0.950 of the nominal one). ``event(nsb_mhz=level)`` multiplies it by the charge drop of sst1mpipe's model at ``level`` over the one at 300 MHz
(:func:`~triggerkit.synthetic.gammas.voltage_drop_factor`): 1.035 at 100 MHz, 0.889 at 1000, 0.754 at 2000. Without it the shower is right at 300 MHz
only: 3 % too low at 100 MHz, 13 % too high at 1000 MHz, 33 % at 2000 MHz. It is the correction of :class:`~triggerkit.data.RealNoise` and
``triggerkit-merge``, with one factor for the camera instead of one per pixel; ``true_image`` and ``info`` do not change.

What it has that sim_telarray does not, each measured on real pedestal events:

* **the gain falls when the NSB rises** (voltage drop): 6.86 ADC per p.e. at 101 MHz, 6.58 at 297 MHz, 4.6 at 1958 MHz. The NSB level sets both
  the rate of p.e. and this amplitude, from a table of 54 levels;
* **the tail of the pulse**: the real samples stay correlated up to 190 ns (the template stops 64 ns after its peak);
* **the pixels are not alike**: a measured gain map (6.3 % of spread) and, for the rate of each pixel, the pattern of one real pedestal file
  near the requested NSB: stars, vignetting, dead and noisy pixels come with it. This is what sets the far tail of the trigger rates;
* **the baseline subtraction of DigiCam**: the mean of the last 1024 samples of the pixel, with its own noise, and only its integer part.

``new_pattern()`` draws another real file (and new pedestals); as for ``NsbGenerator``, ``event()`` never changes the pattern, so call it every
``PATTERN_EVENTS`` events. ``events(n)`` gives ``n`` events at once, the same ones as ``n`` calls of ``event()``; ``threads=N`` shares them
between N cores without changing them. ``pixel_events(n)`` gives the 1296 pixels before the patch sum, and ``r0_events(n)`` the raw r0 as a real file holds it: the ADC
``(n, 1296, n_samples)`` uint16 with the pedestal, and the DigiCam baseline ``(n, 1296)`` in 1/16 ADC (``adc - baseline // 16`` is what the
trigger sees). The raw r0 is to be used with caution before that subtraction: the slow component of the real signal that the baseline removes
is not generated. It is slower than ``NsbGenerator``
(every p.e. of the 252 ns pulse is followed exactly): 210 events/s per core at 300 MHz with 50 samples, 2400 with 24 threads; the time is
proportional to the NSB.

.. figure:: img/nsb_real_three_sources.png
   :width: 100%

   The three trigger stages at 12 NSB levels (one colour per level). Thick lines: real pedestal events of tel 22; thin dashed lines:
   ``RealNsbGenerator`` at the same NSB; orange dots: sim_telarray, which exists at one of these levels only. Top: fraction of patch samples
   above a value at the FADC output, and rate of the events above a patch7 or TDSCAN threshold. Bottom: the difference to the real events in
   %. Counted values only, nothing is interpolated. The real curves stop where the events run out (4000 per level).

On a bench of 80 groups of real events (12 nights, 101 to 3967 MHz) the thresholds at 50 kHz are within about 1 % on average: patch7 -0.5 %
(rms between groups 1.2 %), TDSCAN -1.1 % (rms 1.5 %). The least good part is below 250 MHz: 5 to 8 % of the largest patch values are missing
and the TDSCAN threshold is 1.6-1.7 % low. See the module docstring for the full list and for what the three nights kept apart do and do not
prove.

The shower generators
---------------------

:class:`~triggerkit.synthetic.GammaGenerator`, :class:`~triggerkit.synthetic.ProtonGenerator` and :class:`~triggerkit.synthetic.MuonGenerator`
share their arguments and their output:

* ``law``: the statistical law to draw from. None (default): the law shipped with the package, fitted on ``dataset_hdf5_v1`` (2026-12-07 / 08);
  otherwise ``ShowerLaw.load(path)``, ``ProtonLaw.load(path)`` or ``MuonLaw.load(path)`` (see :ref:`synthetic-refit`);
* ``seed``: anything ``numpy.random.default_rng`` takes; the same seed gives the same events;
* ``spe``: True (default) draws the amplitude of each p.e. from the single-p.e. spectrum of the production (mean 1, with its cross-talk tail);
  False gives every p.e. an amplitude of exactly 1.

``event(t0=None, nsb_mhz=None, npe_min=None)`` returns a tuple ``(signal, true_image, info)``:

``signal``
   ``(432, 82)`` float32, ADC per patch and per sample, noise-free and before the FADC clip: the same thing as ``true_signal_r0_alpha`` in a
   simulation converted with ``triggerkit-convert --true-signal``. Each p.e. adds ``amplitude x pulse(sample - time)`` to the patch of its pixel
   (times the voltage-drop factor when ``nsb_mhz`` is given);
   the pulse is the sim_telarray template, scaled and placed on the mean response of a patch to one p.e. measured in the production. There is no
   pedestal and no noise in it: add an NSB event.

``true_image``
   ``(432,)`` int32, the true number of p.e. per patch: the p.e. of ``info["pixel"]`` counted per patch. It counts every p.e. of the event, also
   one whose pulse falls outside the 82 samples when ``t0`` pushes the event to an edge.

``info``
   A dict of what was drawn: the numbers of the event, and every p.e. The keys depend on the kind; the tables below list them. Times are in
   samples (sample ``k`` = 4k to 4k + 4 ns of the 82-sample window, the axis of ``signal``), positions in cm in the camera frame of
   :func:`triggerkit.camera.sst1m.pixel_positions`, angles in radians.

**Every p.e.**, in all three kinds. The three arrays have one entry per p.e., in the same order, and their length is ``info["npe"]``:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Content
   * - ``npe``
     - the number of p.e. in the camera (int); ``true_image.sum()`` is the same number
   * - ``pixel``
     - ``(npe,)`` int, the pixel id (0-1295) each p.e. landed on; :func:`triggerkit.camera.sst1m.patch_of_pixel` gives its patch
   * - ``time``
     - ``(npe,)`` float, the start time of the pulse of each p.e. (samples, fractional); after the shift of ``t0`` when ``t0`` is given
   * - ``amplitude``
     - ``(npe,)`` float, the amplitude of each p.e. in p.e. (mean 1; all 1 with ``spe=False``), before the voltage-drop factor: the pulse it adds is
       scaled by it

**Gammas** (:meth:`GammaGenerator.event <triggerkit.synthetic.GammaGenerator.event>`). A gamma image is a CORE, a skewed ellipse with a time
gradient along its major axis, and a HALO, the light around it (module docstring of :mod:`triggerkit.synthetic.gammas`). The p.e. arrays list the
core first, then the halo:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Content
   * - ``cx``, ``cy``
     - the centre of the core (cm), uniform over the camera
   * - ``psi``
     - the orientation of the major axis (rad), uniform
   * - ``n_core``
     - the number of p.e. drawn in the core (the first ``n_core`` entries of the p.e. arrays); the rest is the halo
   * - ``x``, ``y``
     - ``(npe,)`` float, the drawn position of each p.e. (cm) before it is assigned to the nearest pixel
   * - ``p_core_share``
     - share of the p.e. in the core (0-1)
   * - ``p_length``, ``p_width``
     - rms length and width of the core along and across its major axis (cm)
   * - ``p_skew``
     - skewness of the core along its major axis
   * - ``p_t0``
     - start time of the core at its centre (samples), as drawn by the law; NOT moved by ``t0`` (``info["time"]`` is)
   * - ``p_grad``
     - time gradient along the major axis (samples per cm)
   * - ``p_sig_t``
     - time spread of the core p.e. around the gradient (samples)

The seven ``p_*`` are the numbers the law draws given n_pe (:class:`~triggerkit.synthetic.ShowerLaw`, ``NAMES``).

**Protons** (:meth:`ProtonGenerator.event <triggerkit.synthetic.ProtonGenerator.event>`). A proton image is a MAIN island, K - 1 SATELLITE
islands and DIFFUSE light; an island is a connected group of pixels of >= 1 p.e. each, holding >= 3 p.e. in all (module docstring of :mod:`triggerkit.synthetic.protons`). The
p.e. arrays list the main island, then the satellites in the order of ``sat_counts``, then the diffuse light:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Content
   * - ``n_islands``
     - K, the number of islands drawn (main + satellites); 0 for an image without any island (all its light diffuse)
   * - ``main``
     - p.e. in the main island (0 without island)
   * - ``sat_counts``
     - list of the p.e. of each satellite, in decreasing order of drawn share (empty without satellite)
   * - ``diffuse``
     - p.e. of the diffuse light; ``main + sum(sat_counts) + diffuse == npe``

The proton info gives no position or orientation: the main island is placed like a gamma core (centre uniform over the camera, orientation
uniform), but these numbers are not returned.

**Muons** (:meth:`MuonGenerator.event <triggerkit.synthetic.MuonGenerator.event>`). A muon image is the Cherenkov ring of the muon, whole or an
arc, blurred by the optics (module docstring of :mod:`triggerkit.synthetic.muons`):

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Content
   * - ``energy``
     - muon energy (GeV)
   * - ``offset``
     - angle between the muon direction and the optical axis (rad)
   * - ``rho``
     - impact distance / mirror radius; above 1 the muon passes outside the mirror and the image is an arc
   * - ``phi0``
     - azimuth of the impact point (rad): the side of the ring that gets the most light
   * - ``cx``, ``cy``
     - centre of the ring (cm): the camera image of the muon direction
   * - ``radius``
     - radius of the ring (cm): the Cherenkov angle at that energy times the focal scale, times a ratio drawn by the law
   * - ``spread``
     - Gaussian width of the blur of the light around the ring (cm)

**Placing the event in time:** ``t0``. By default the event sits where the production put it: the median start of its p.e. is around sample 19.5
(5-95 %: gammas 15.9-20.8, protons 15.7-21.7, muons 19.0-19.9). ``event(t0=...)`` places it elsewhere. All the p.e. move together so that the
median of their start times is ``t0`` (samples, may be fractional), and the delays inside the shower are kept. The pulse of a p.e. lasts about 16
samples; what falls outside samples 0-81 is cut from ``signal``, and ``true_image`` still counts it. The other draws are the same with or without
``t0``: ``event()`` and ``event(t0=30)`` from the same seed give the same pixels, amplitudes and true image, shifted in time.

**Only the bright events:** ``npe_min``. ``event(npe_min=100)`` gives an event with at least 100 p.e. in the camera (``info["npe"] >= 100``). Its number of
p.e. is drawn directly from the part of the law above the limit: the events are those a cut on ``info["npe"]`` would keep, without drawing the others.
For a range, cut the top yourself. The protons above ~200-300 p.e. are too spread (table below): a high ``npe_min`` keeps mostly those.
For the muons keep ``npe_min`` below ~270: only 0.1 % of the simulated muons are above, and the law spreads them evenly up to its largest one
(7762 p.e.), far too bright.

**Protons and muons warn.** Creating a :class:`~triggerkit.synthetic.ProtonGenerator` or a :class:`~triggerkit.synthetic.MuonGenerator` emits a
:class:`~triggerkit.synthetic.KnownGapsWarning` that names the validated range and the gaps (see the table below). Once you have read it:
``warnings.filterwarnings("ignore", category=KnownGapsWarning)``.

.. _synthetic-on-real-noise:

Synthetic showers on real noise
-------------------------------

The noise does not have to come from a generator: a synthetic gamma, proton or muon is only a signal, and it can be added to any noise event that is
**signed** (not clipped at 0). Here, synthetic muons on the pedestal events of a real file. Convert the real file once, with its raw pixels::

    triggerkit-convert --to-process-file SST1M2_20261114_0030.fits.fz --output-hdf5-file noise.hdf5 \
        --waveform r0 --no-emulated --pedestal-only

Then:

.. code-block:: python

   import numpy as np
   from triggerkit.camera import sst1m, voltage_drop
   from triggerkit.data.real_noise import load_pool
   from triggerkit.synthetic import MuonGenerator
   from triggerkit.synthetic.gammas import LAW_NSB_MHZ

   pool = load_pool("noise.hdf5")                       # the real pedestal events: raw ADC (n, 1296, 50) and their baseline
   muons, rng = MuonGenerator(seed=1), np.random.default_rng(2)
   triplets = sst1m.patch_triplets()                    # (432, 3): the pixels of each patch
   in_law = voltage_drop.charge_drop_at_rate(22, LAW_NSB_MHZ)               # 0.950: the voltage drop already in the synthetic signal

   def muon_on_real_noise():
       row = int(rng.integers(len(pool)))
       noise = pool.waveforms[row].astype(np.int32) - np.floor(pool.pedestal[row]).astype(np.int32)[:, None]
       noise = noise[triplets].sum(axis=1)              # (432, 50): the signed patch sums of the real event
       k = voltage_drop.factor(pool.charge_drop[pool.chunk[row]], in_law)   # (1296,): the voltage drop measured on this noise
       k[pool.off[row]] = 0.0                           # a pixel without data in the real event gets no signal
       signal, true_image, info = muons.event()         # without nsb_mhz: k replaces it
       signal = signal[:, :noise.shape[1]] * k[triplets].mean(axis=1)[:, None]                # 82 samples cut to the 50 of the real window
       return np.clip(np.rint(noise + signal), 0, 255).astype(np.uint8), true_image, info

   r0alpha, true_image, info = muon_on_real_noise()     # (432, 50) uint8

* **The voltage drop comes from the noise itself.** ``k`` is the correction of :class:`~triggerkit.data.RealNoise`: the charge drop of each pixel in its chunk
  of 100 pedestal events, over the one of the laws. Do not give ``nsb_mhz`` as well: the drop would be applied twice. The signal is per patch, so the
  factor is the mean of the 3 pixels.
* **The window.** A real event has 50 samples. By default the light of a muon starts around sample 19.5 and its pulse lasts about 16 samples, so it
  fits; with ``event(t0=...)``, keep ``t0`` below about 30.
* **Not from an** ``r0alpha``. It is clipped at 0: the noise below 0 is lost, and a signal added on top gives too high a value. Start from raw pixels.
* **Check that the file has a sky.** The first files of a night can be dark runs, with the electronic noise only: the median of ``pool.variance`` is
  then about 2 ADC², against 35 for this file (182 MHz with sst1mpipe).
* Bright nights: ``load_pool`` leaves out the events whose variance is out of the range of the voltage-drop model, and refuses a file that has no other.

.. _synthetic-stream:

A training stream
-----------------

Each event is new, so a training can draw a fresh batch at every step instead of reading files. A sketch with the four classes of the trigger
trainings (gamma on NSB, NSB only, proton on NSB, muon on NSB), a new NSB pattern every ``PATTERN_EVENTS`` events, and one set of generators per
worker process:

.. code-block:: python

   import numpy as np
   from triggerkit.synthetic import PATTERN_EVENTS, GammaGenerator, MuonGenerator, NsbGenerator, ProtonGenerator

   def worker(seed, n_events):
       """Yields (r0alpha (432, 82) uint8, label): 0 = NSB only, 1 = gamma, 2 = proton, 3 = muon."""
       rng = np.random.default_rng(seed)
       nsb = NsbGenerator(seed=seed)
       showers = {1: GammaGenerator(seed=seed + 1), 2: ProtonGenerator(seed=seed + 2), 3: MuonGenerator(seed=seed + 3)}
       for i in range(n_events):
           if i and i % PATTERN_EVENTS == 0:
               nsb.new_pattern()                       # a new sim_telarray "run": new efficiency, gain and pedestal per pixel
           noise = nsb.event()
           label = int(rng.integers(4))
           signal = showers[label].event()[0] if label else 0.0
           yield np.clip(np.rint(noise + signal), 0, 255).astype(np.uint8), label

Run one ``worker`` per process (``multiprocessing``, or a ``tf.data`` / PyTorch loader with worker processes), each with its own seed: numba's
generator is global to a process, so two ``NsbGenerator`` must not share one. Draw ``t0`` and pass it to ``event(t0=...)`` to move the events in
the window. This stream is at 300 MHz; for another level, use ``RealNsbGenerator(level)`` and ``event(nsb_mhz=level)``. The protons and muons have known gaps: read the table below before using them as a background class.

What was validated
------------------

All against the simulated events of ``dataset_hdf5_v1``, on files never used by the fits, except the NSB of the real camera.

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
   * - NSB of the real camera
     - Against REAL pedestal events of tel 22 (not the simulation), 80 groups from 101 to 3967 MHz: pixel variance -0.2 %, thresholds at 50 kHz
       patch7 -0.5 % (rms 1.2 %), TDSCAN -1.1 % (rms 1.5 %). No training test yet.
     - Below 250 MHz: 5-8 % of the patch samples >= 64 ADC missing, TDSCAN threshold 1.6-1.7 % low. Successive samples 1-2 % less correlated
       below 250 MHz. One telescope; what the DigiCam baseline removes is not generated.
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

Simulated and synthetic images side by side
-------------------------------------------

In each figure the two upper rows are sim_telarray showers from files the laws were not fitted on, the two lower rows synthetic ones. The events are
drawn at random in each range of n_pe, not chosen: compare the kind of image, not one event with the one below it. One hexagon is one pixel, filled
with its charge without noise; nothing is interpolated. The reference is the simulation: there are no real showers of a known kind to show. Two
events per range illustrate, they prove nothing: the comparison with numbers is the table above. Script: ``docs/make_synthetic_figures.py``.

.. figure:: img/synthetic_gammas.png
   :alt: Eight simulated gammas above eight synthetic gammas, from 20 to 500 photoelectrons

   Gammas: a bright core and a faint halo around it, in both.

.. figure:: img/synthetic_protons.png
   :alt: Eight simulated protons above eight synthetic protons, from 20 to 500 photoelectrons

   Protons: islands and scattered light. Known gap: above ~200-300 p.e. the light of the synthetic ones is spread over a smooth ellipse, where the
   simulated ones have a brighter centre (last column).

.. figure:: img/synthetic_muons.png
   :alt: Eight simulated muons above eight synthetic muons, from 20 to 300 photoelectrons

   Muons: whole rings above ~150-200 p.e., arcs below, a few pixels for the faintest. The known gap of the faint muons (12-30 p.e.) is a difference of
   proportions (more synthetic images on which no ring can be fitted): it cannot be seen on two events.

.. _synthetic-refit:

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
