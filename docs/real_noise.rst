Simulated gammas on real noise, merged on the fly: ``RealNoise``
================================================================

.. warning::

   **Not validated yet: do not use** ``RealNoise`` **for results.** Train and evaluate on the simulated NSB instead (for example ``nsb_triggerless`` of
   ``dataset_hdf5_v1``, see :doc:`dataset`). This page describes the code as it is, for those who work on its validation.

:class:`triggerkit.data.RealNoise` keeps the pedestal events of real files in memory, as raw pixels, and adds every simulated shower to one of them when the batch is
read. Nothing is written; :doc:`merge` writes the same merge in a file (last example).

The merge
---------

``i``: pixel (1296), ``t``: sample (50, the real window), ``p``: patch (432, 3 pixels).

.. code-block:: text

   s_i(t)   signal of the shower alone, ADC above the pedestal
   R_i(t)   raw ADC of the real pedestal event (baseline + NSB + electronic noise)
   b_i      baseline stored by the camera with the real event
   v_i      variance (ADC²) of pixel i in the chunk of 100 pedestal events of the real event

   # 1. signal (it already holds the gain, the PDE and the crosstalk of the SIMULATED camera)
   signal="true-signal":  s_i(t) = rint( g_i x FADC_AMPLITUDE x sum_j a_j x pulse(t - t_j) )     # j: the p.e. of pixel i
   signal="r0":           s_i(t) = r0_i(t) - pedestal_i                                          # raw r0 of a noise-free simulation, its stored pedestal

   # 2. time: whole samples, no interpolation, what leaves the window is cut
   shift   = target_sample - argmax_t( sum_i s_i(t) ) + randint(-max_shift, max_shift)
   s'_i(t) = s_i(t - shift)

   # 3. voltage drop (sst1mpipe SiPMVoltageDropModel)
   B(v)  = baseline shift (ADC) at the variance v                      # spline of the telescope (21 or 22)
   c(v)  = 1 + (gain_drop_slope + pde_drop_slope) x B(v)               # charge drop = gain AND PDE; NaN out of the range of the spline
   k_i   = c(v_i) / simulated_charge_drop

   # 4. addition on the raw pixels, BEFORE the FADC (the real noise is never scaled)
   M_i(t) = clip( rint( R_i(t) + k_i x s'_i(t) ), 0, 4095 )            # R_i(t) alone for a pixel flagged without data

   # 5. FADC of sst1mpipe (TriggerEmulator._compute_trigger_traces), baseline of the REAL event
   alpha_p(t)       = clip( sum_{i in p} min( M_i(t) - floor(b_i), 4095 ), 0, 255 )      # features["waveform"]
   true_signal_p(t) = sum_{i in p} rint( k_i x s'_i(t) )                                 # features["true_signal"], with targets=("class", "true_signal")

.. list-table::
   :widths: 25 75

   * - ``FADC_AMPLITUDE``
     - gain of the simulation, ADC per p.e. at the pulse peak: 6.68 ("low" tuning), 6.57 (``NSBmed4``)
   * - ``g_i``
     - relative gain of the pixel (``1 / flat_fielding``, mean 1, 1.6 % rms)
   * - ``a_j``, ``t_j``
     - charge (single-p.e. spectrum, a Borel distribution: it holds the optical crosstalk) and time of a p.e.
   * - slopes (gain, PDE)
     - per ADC of baseline shift: telescope 22 -0.00118 and -0.000663; telescope 21 -0.00487 and -0.00317
   * - ``simulated_charge_drop``
     - ``c`` ALREADY in the simulation (required): 1.0 for nominal (dark) parameters, 0.970 for "low" (TEL2, 177 MHz), 0.950 for ``NSBmed4`` (TEL2, 300 MHz)

Worked example, telescope 22 at 300 MHz, a simulation tuned "low":

.. code-block:: text

   v = 53.5 ADC²  ->  B = 26.9 ADC  ->  gain x 0.968, PDE x 0.982  ->  c = 0.950  ->  k = 0.950 / 0.970 = 0.979

.. code-block:: python

   from triggerkit.camera import voltage_drop

   voltage_drop.charge_drop_at_rate(22, 177)                      # 0.970: simulated_charge_drop of a simulation tuned for TEL2 at 177 MHz
   noise = RealNoise(["noise_0585.hdf5"], simulated_charge_drop=0.970, signal="r0")
   pool = noise.pools()[0]
   len(pool), pool.n_dropped, pool.tel_id, pool.chunk_usable      # 67 events in the pool, 0 left out, telescope 22, [True]
   file_index, row, _ = noise.pair("gamma_100000.hdf5", 1234)     # the noise event of this gamma
   pool = noise.pools()[file_index]
   k = voltage_drop.factor(pool.charge_drop[pool.chunk[row]], noise.simulated_charge_drop)      # (1296,), here 0.85 to 1.03

Not modelled: the crosstalk is not rescaled (it falls with the voltage: 5 to 8 % too much charge under a bright sky); the PDE scales the amplitude, the p.e. are not
removed (mean charge right, fluctuations a little small); one ``k`` per chunk of 100 pedestal events, not per event; ``n_pe`` and ``true_image`` stay those of the
simulation, and the batches do not carry ``k``. The values of ``simulated_charge_drop`` and the check of a real file before a run: :doc:`merge`, *The voltage drop*.

Example: training and validation sets merged on the fly
-------------------------------------------------------

Noise-free gammas tuned "low" (``...NSBno.simtel.gz``) on the pedestal events of real FITS files. Convert once:

.. code-block:: bash

   # real noise: the pedestal events as raw pixels (78 kB per pedestal event)
   for f in /data/real/SST1M2_20260121_*.fits.fz; do
       triggerkit-convert --to-process-file "$f" --output-hdf5-file "noise/$(basename "$f" .fits.fz).hdf5" --waveform r0 --no-emulated --pedestal-only
   done
   # noise-free gammas: their raw r0 is the signal
   for f in /data/sim/gamma_*.NSBno.simtel.gz; do
       triggerkit-convert --to-process-file "$f" --output-hdf5-file "gammas/$(basename "$f" .simtel.gz).hdf5" --waveform r0
   done

.. code-block:: python

   from glob import glob
   from triggerkit.cascade import Fixed
   from triggerkit.camera import voltage_drop
   from triggerkit.data import RealNoise, Simulation, TriggerDataset

   noise = RealNoise(sorted(glob("noise/*.hdf5")),
                     simulated_charge_drop=voltage_drop.charge_drop_at_rate(22, 177),     # 0.970; 1.0 for nominal parameters
                     signal="r0", target_sample=25, max_shift=0, seed=1337)
   sim = Simulation(gamma=sorted(glob("gammas/*.hdf5")), nsb=noise)
   dataset = TriggerDataset(sim, batch_size=64, tel_id_only=1, seed=1337,
                            percent_validation=0.2, split_nsb=True,       # gamma FILES and noise FILES split 80 / 20 (at least 5 noise files)
                            window=Fixed(17, 16),                         # samples 17..32: 16 samples around target_sample
                            nsb_roll=False, load_ram=False)
   train_ds, val_ds = dataset.train_val_datasets()                        # tf.data
   for features, label in train_ds.take(1):
       features["waveform"]       # (64, 1, 432, 16) uint16; label 1: a gamma merged on a real pedestal event, label 0: a real pedestal event alone

An ordinary simulation (with its NSB and noise): only the conversion of the showers and two arguments change.

.. code-block:: bash

   triggerkit-convert --to-process-file gamma_200000.simtel.gz --output-hdf5-file gamma_200000.hdf5 --true-signal

.. code-block:: python

   noise = RealNoise(sorted(glob("noise/*.hdf5")), simulated_charge_drop=0.950, signal="true-signal", seed=1337)      # NSBmed4

Protons and muons (``train_on``, ``watch``) are merged the same way, on the same pool, and keep their label. Full script: ``examples/train_realnoise.py``
(:doc:`training`).

Example: the same merge written in a file
-----------------------------------------

``triggerkit-merge`` (:doc:`merge`) reads the simtel files and the real files (FITS, or the ``noise/*.hdf5`` above) and writes ONE file, read as a gamma file:

.. code-block:: bash

   triggerkit-merge --simulated-charge-drop 0.970 --signal r0 \
       --simtel /data/sim/gamma_*.NSBno.simtel.gz \
       --real /data/real/SST1M2_20260121_*.fits.fz \
       --output-hdf5-file gammas_on_real.hdf5 \
       --seed 1337 --true-signal

.. code-block:: python

   sim = Simulation(gamma=["gammas_on_real.hdf5"], ...)
   chunks = h5.root.merge.pedestal_chunks.tel_001.read()       # variance and charge_drop per pixel and chunk; an event names its chunk by (real_file, real_chunk)

Example: statistics
-------------------

The chain must be built for the merged window (50 samples), not for the 82 of the simulation files:

.. code-block:: python

   noise = RealNoise(sorted(glob("noise/*.hdf5")), simulated_charge_drop=0.950, signal="true-signal", seed=1337)
   sim = Simulation(gamma=gamma_files, nsb=noise)
   chain = TriggerChain(gamma_files, simtel_nsb_path=noise.files, datacube_samples=noise.n_samples)    # 50
   chain.compute_statistics(base_name="merged", folder="stats/merged", sim=sim, tel_id_only=1, ...)

Rules
-----

* **Pairing.** The pedestal event of a shower is a function of ``seed``, the BASE NAME of its file and its event number only: same pair in every epoch, run and process.
  Drawn from the whole pool with replacement. Two files with the same name and event numbers get the same noise.
* **One telescope.** The noise is that of ONE camera: use ``tel_id_only``. Real files of telescope 21 are accepted without a warning although the simulations are tuned
  for telescope 22.
* **Voltage drop.** A chunk of 100 pedestal events with one pixel out of the range of the model (variance above 74.2 ADC² for telescope 21, 339.9 for telescope 22) is
  dropped, as noise too (a warning); a file with no usable chunk raises. A bright night cannot be used: ``SST1M2_20261026_0028`` (1.6 GHz) has 0 usable chunk of 19.
* **Skipped.** A pixel flagged without data in the real event gets no signal. A shower with fewer than 9 p.e. (``"true-signal"``) or whose pulse leaves the window is skipped.
* **Window.** It must fit the 50 real samples: ``Fixed(16, 50)`` is refused, and so is a ``target_sample`` outside them.
* **NSB roll.** ``nsb_roll=True`` would roll the NSB rows only: a warning; pass ``nsb_roll=False``.
* **Rotations.** With ``gamma_rotations`` every training row is turned (NSB rows and other showers too): the merged gammas carry the real noise.
* **Validation.** Without ``split_nsb=True`` the training and the validation see the same noise events.
* **Never merged.** ``r0alpha`` and ``true_signal_r0_alpha``: the FPGA clips a real ``r0alpha`` at 0, the noise below 0 is lost.
* **Old files.** A ``true_signal`` table without ``true_signal_r0``, a real file without a raw ``r0``, or an ``r0`` of 432 patches is refused, with the command to convert it again.
* **Against** ``triggerkit-merge``. Same arithmetic (``merge.merge_pixels``): 0 cell differs for the same pair, peak and shift (checked on ``SST1M2_20261026_0012``, 14 gammas).
  With ``"true-signal"`` the shift can differ by one sample for a few percent of the events (peak taken on the rounded signal here, on the float signal there).
* **Cost.** 130 kB per pedestal event in memory (871 events: 113 MB); about 0.22 ms per merged shower.
* **float16.** ``features["true_signal"]`` went through a float16: whole numbers above 2048 are rounded to 2 ADC.
