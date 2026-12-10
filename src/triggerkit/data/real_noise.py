"""``RealNoise``: simulated gammas on REAL noise, merged when the batches are read.

WARNING: NOT VALIDATED YET: do not use RealNoise for now. The merge of simulated showers on real noise, its alignment and the efficiencies it gives are still being tested; train and evaluate on the simulated NSB (for example nsb_triggerless of dataset_hdf5_v1) instead.

``triggerkit-merge`` writes one file per (simulated gammas, real files) pair. Here nothing is written: the real noise is a pool of events that stays in memory, and every
simulated gamma is added to one of them when it is read. The same gammas can meet any real file without being stored again::

    sim = Simulation(
        gamma=sorted(glob("sim/gammas/*.hdf5")),                              # simulated, converted with ``triggerkit-convert --true-signal``
        nsb=RealNoise(sorted(glob("real/*.hdf5")), simulated_charge_drop=0.950, signal="true-signal"),     # real, converted with ``triggerkit-convert --waveform r0``
    )
    dataset = TriggerDataset(sim, tel_id_only=1, window=Full(), nsb_roll=False, ...)      # the merged events have the 50 samples of the real data

The two cases (the merge is always made on the RAW ``r0`` pixels, before the FADC; the real noise is the pedestal events of a real file converted with ``--waveform r0``, ``--pedestal-only`` keeps
only those: 871 events, 68.5 MB for a night)::

    triggerkit-convert --to-process-file SST1M2_20261026_0012.fits.fz --output-hdf5-file noise_0012.hdf5 --waveform r0 --no-emulated --pedestal-only

    # 1. an ordinary simulation (with NSB and noise): the signal is its true_signal_r0 (the raw r0 of these files is not needed)
    triggerkit-convert --to-process-file gamma_200000.simtel.gz --output-hdf5-file gamma_200000.hdf5 --true-signal
    nsb = RealNoise(["noise_0012.hdf5"], simulated_charge_drop=0.950, signal="true-signal")

    # 2. a simulation WITHOUT NSB or electronic noise: the signal is its raw r0 minus the pedestal stored with it (the file needs the raw r0)
    triggerkit-convert --to-process-file gamma_nonoise_200000.simtel.gz --output-hdf5-file gamma_nonoise_200000.hdf5 --waveform r0
    nsb = RealNoise(["noise_0012.hdf5"], simulated_charge_drop=0.970, signal="r0")

``r0alpha`` and ``true_signal_r0_alpha`` are never merged (a real ``r0alpha`` is clipped at 0 by the FPGA: the noise below 0 is lost, an addition could not be exact); to write the merged events in a file, use
``triggerkit-merge``.

The merge, step by step
-----------------------
Notation: ``i`` a pixel (1296), ``t`` a sample of the real window (50), ``p`` a patch (432, 3 pixels each). For one simulated shower and the real pedestal event it is paired with::

    s_i(t)   the signal of the shower alone, in ADC above the pedestal, in the window of the simulation
    R_i(t)   the raw ADC of the real pedestal event (0..4095): electronic baseline + night-sky background + electronic noise
    b_i      the baseline the camera stored with that real event
    v_i      the variance (ADC²) of pixel i in the chunk of 100 pedestal events that holds the real event

1. The signal of the shower. With ``signal="true-signal"`` it is rebuilt from the photoelectrons of the simulation (:mod:`triggerkit.camera.true_signal`)::

       s_i(t) = rint( g_i x FADC_AMPLITUDE x sum over the p.e. j of pixel i of  a_j x pulse(t - t_j) )

   ``FADC_AMPLITUDE`` is the gain of the simulation (ADC per p.e. at the peak of the pulse: 6.68 for the "low" tuning, 6.57 for ``NSBmed4``), ``g_i`` the relative gain of the pixel (``1 / flat_fielding``, mean 1,
   1.6 % rms), ``a_j`` a draw of the single-p.e. spectrum of the simulation (mean about 1) and ``t_j`` the time of the p.e. With ``signal="r0"`` it is the raw ADC of a noise-free simulation minus its stored
   pedestal, ``s_i(t) = r0_i(t) - pedestal_i``: the same quantity, written by sim_telarray itself. In both cases the signal already holds the response of the SIMULATED camera: its gain (``FADC_AMPLITUDE``),
   its PDE (the QE file: it sets how many p.e. there are), its optical crosstalk and its charge resolution (both in the single-p.e. spectrum, a Borel distribution). None of these is modelled again here.

2. The time. The signal is moved by a whole number of samples (no interpolation, a part that leaves the window is cut)::

       shift   = target_sample - argmax over t of ( sum over i of s_i(t) ) + a random integer in [-max_shift, max_shift]
       s'_i(t) = s_i(t - shift)                     # 0 where the simulation has no sample

3. The voltage drop (:mod:`triggerkit.camera.voltage_drop`). The simulation has the response of ONE NSB level, the real event that of its own sky. The signal of each pixel is scaled to the sky of the real event::

       B(v)     = baseline shift (ADC) of the telescope at the variance v         # the spline of sst1mpipe's SiPMVoltageDropModel
       c(v)     = 1 + (gain_drop_slope + pde_drop_slope) x B(v)                   # the charge drop: gain AND PDE
       k_i      = c(v_i) / simulated_charge_drop
       s''_i(t) = k_i x s'_i(t)

   The two slopes are the relative loss of gain and of PDE per ADC of baseline shift (telescope 22: -0.00118 and -0.000663; telescope 21: -0.00487 and -0.00317). Example, telescope 22 at 300 MHz:
   ``v`` = 53.5 ADC², ``B`` = 26.9 ADC, gain x 0.968, PDE x 0.982, ``c`` = 0.950; with a simulation tuned for 177 MHz (``simulated_charge_drop`` = 0.970), ``k`` = 0.950 / 0.970 = 0.979. ``simulated_charge_drop``
   is ``c`` at the NSB level the simulation was tuned for (1.0 for nominal, dark, parameters): dividing by it takes the simulated drop out before the real one is put in. The gain and the PDE are NOT applied
   separately: one factor multiplies the amplitude. That is exact for the gain; for the PDE it gives the right MEAN charge, but a lower PDE means FEWER photoelectrons, which are not removed, so the
   fluctuations of a faint signal are a little too small.

4. The addition, on the raw pixels and BEFORE the FADC::

       M_i(t) = clip( rint( R_i(t) + s''_i(t) ), 0, 4095 )                      # R_i(t) alone for a pixel the camera flagged without data

   The noise is never scaled: ``R`` is real, it already has the gain, the PDE and the crosstalk of its sky. Only the shower is.

5. The FADC of sst1mpipe (``TriggerEmulator._compute_trigger_traces``), with the baseline of the REAL event::

       alpha_p(t) = clip( sum over the 3 pixels i of patch p of  min( M_i(t) - floor(b_i), 4095 ),  0, 255 )

   This is what the trigger reads (432 patches x 50 samples, 0..255). It is not linear (the clip at 0 hides a negative noise, the clip at 255 saturates a bright patch): that is why the sum is made on
   the pixels and not on the patches. The target of a batch (``true_signal``) is the scaled shower alone: ``sum over the 3 pixels of patch p of rint( s''_i(t) )``, with no clip.

What is NOT in these formulas: the optical crosstalk is not rescaled (it also falls with the voltage, so the simulated signal keeps 5 to 8 % too much charge under a bright sky, C. Alispach); the
shape of the pulse and the times are unchanged; the factor of a pixel is that of a chunk of 100 pedestal events, not of the event; ``n_pe`` and the other features stay those of the simulation
(they are not multiplied by ``k``).

Example: training and validation sets merged on the fly
-------------------------------------------------------
The case: gammas simulated WITHOUT noise (no NSB, no electronic noise) with the "low" tuning of the camera (TEL2, 177 MHz: ``...NSBno.simtel.gz``), and real pedestal events from the FITS files
of a night. Two conversions with ``triggerkit-convert``, once per file, then nothing else is written::

    # 1. the real noise: the pedestal events of each FITS file, as raw pixels (68.5 MB for a file of 871 pedestal events)
    for f in /data/real/SST1M2_20260121_*.fits.fz; do
        triggerkit-convert --to-process-file "$f" --output-hdf5-file "noise/$(basename "$f" .fits.fz).hdf5" --waveform r0 --no-emulated --pedestal-only
    done

    # 2. the noise-free gammas: their raw r0 (it IS the signal, on a constant pedestal that is stored with it)
    for f in /data/sim/gamma_*.NSBno.simtel.gz; do
        triggerkit-convert --to-process-file "$f" --output-hdf5-file "gammas/$(basename "$f" .simtel.gz).hdf5" --waveform r0
    done

Then, in Python::

    from glob import glob
    from triggerkit.cascade import Fixed
    from triggerkit.camera import voltage_drop
    from triggerkit.data import RealNoise, Simulation, TriggerDataset

    c_low = voltage_drop.charge_drop_at_rate(22, 177)             # 0.970: the charge drop already in a simulation tuned for TEL2 at 177 MHz (1.0 for nominal parameters)
    noise = RealNoise(sorted(glob("noise/*.hdf5")),
                      simulated_charge_drop=c_low, signal="r0",   # "r0": the signal is the raw r0 of the noise-free simulation minus its stored pedestal
                      target_sample=25, max_shift=0, seed=1337)   # the peak of every gamma at sample 25 of the 50 real ones
    sim = Simulation(gamma=sorted(glob("gammas/*.hdf5")), nsb=noise)
    dataset = TriggerDataset(
        sim, batch_size=64, tel_id_only=1, seed=1337,
        percent_validation=0.2,                                   # 20 % of the gamma FILES go to the validation
        split_nsb=True,                                           # ... and 20 % of the noise FILES: a validation gamma never sits on a pedestal event the training saw (5 noise files at least)
        window=Fixed(17, 16),                                     # samples 17..32 of the 50: 16 samples around target_sample
        nsb_roll=False,                                           # a roll would touch the NSB rows only, never the merged gammas
        load_ram=False)
    train_ds, val_ds = dataset.train_val_datasets()               # tf.data pipelines
    for features, label in train_ds.take(1):
        features["waveform"]                                      # (64, 1, 432, 16) uint16, 64 events x 432 patches x 16 samples: label 1 = a gamma merged on a real pedestal event, label 0 = a real pedestal event alone

Every gamma is merged when its batch is read (steps 1 to 5 above), always with the same pedestal event for a given ``seed``; the label 0 rows are the pedestal events of the same split, through the
same FADC. A real file with no usable chunk is refused and the pedestal events of a dropped chunk give a warning (see "Limits"). For an ordinary simulation (with NSB and noise), convert the gammas with
``--true-signal`` instead, pass ``signal="true-signal"`` and the charge drop of ITS tuning (0.950 for ``NSBmed4``). A full training script, with protons and muons: ``examples/train_realnoise.py``.

The same merge written in a file: ``triggerkit-merge``
------------------------------------------------------
For the same case, ``triggerkit-merge`` does steps 1 to 5 once and writes the merged gammas in ONE HDF5 file (nothing has to be converted first: it reads the simtel files, and the real files as
FITS or as the converted ``noise/*.hdf5`` above)::

    triggerkit-merge --simulated-charge-drop 0.970 --signal r0 \\
        --simtel /data/sim/gamma_*.NSBno.simtel.gz \\
        --real /data/real/SST1M2_20260121_*.fits.fz \\
        --output-hdf5-file gammas_on_real.hdf5 \\
        --seed 1337 --true-signal

``--seed`` draws the pedestal event of each gamma at random among the usable ones (without it they are paired in order); ``--true-signal`` also writes the scaled gamma alone (the target; with ``--signal r0`` a warning says that it is derived from the ``r0``, not rebuilt from the photoelectrons). The file is
read as a gamma file (``Simulation(gamma=["gammas_on_real.hdf5"], ...)``), holds the chunk of each event (``real_chunk``) and the table ``/merge/pedestal_chunks/tel_001`` (variance and charge drop of
each pixel per chunk), from which the factor ``k`` of every event can be read again (:mod:`triggerkit.camera.voltage_drop`, "How to use it"). Which one to use: ``RealNoise`` when the same gammas must
meet several nights or seeds without storing them again, and for a split of the noise files; ``triggerkit-merge`` for a fixed file to keep, to share or to look at event by event. All its options:
``docs/merge.rst``.

What a batch holds
------------------
* The NSB events (label 0) are the pedestal events of the real files themselves, through the FADC: random triggers, real night-sky background with no trigger bias.
* A gamma event is the signal of the simulated gamma added to the RAW pixels of ONE pedestal event of the pool, then the FADC of that event (its own pedestal): 432 patches x the samples
  of the real data (50). It is what ``triggerkit-merge`` makes, pixel by pixel, BEFORE the FADC (which is not linear: it clips each triplet sum at 0 and 255). The other features
  (``n_pe``, energy, core, ``true_image``) are those of the simulation. With ``targets=("class", "true_signal")`` the ``true_signal`` of the batch is the gamma alone in that
  window (the sum of the 3 pixels of each patch), moved like the signal that was added.
* Every SHOWER type the training reads or watches (``proton`` and ``muon`` as well as ``gamma``, with ``train_on`` / ``watch``) is merged the same way, on the same pool, and keeps its own label and ``features["particle"]``: a merged proton is a row of label 0, a muon one of label 0 or 1 (``positive_types``). Their files must also be converted with ``--true-signal`` (or ``--waveform r0`` for ``signal="r0"``).

Which noise a gamma gets
------------------------
The pair is a function of ``seed``, the BASE NAME of the gamma's file and its event number, and of nothing else: the same gamma meets the same noise in every epoch, every run
and every process, so a statistic and a training see the same pairs, and a file read from another folder gives the same pairs. The noise is drawn from the whole pool (all the
real files together) WITH replacement: a pool smaller than the number of gammas is reused, and two gammas can share a noise event. Consequences to keep in mind: two files with
the same name and the same event numbers get the same noise; a gamma seen by several telescopes (``tel_id_only=None``) gets the same noise for each of them, and the real noise is
that of ONE camera: use ``tel_id_only``.

The signal
----------
The names of the tables say what they hold (:mod:`triggerkit.FileIO.layout`): ``r0`` is the raw 1296-pixel waveform, ``r0alpha`` the 432 patches after the FADC. ``signal`` says where the
signal of a gamma comes from:

``"true-signal"``  the ``true_signal_r0`` column of the ``true_signal`` table of an ORDINARY simulation (with its noise) converted with ``--true-signal``: the noise-free signal of each pixel,
                    in integer ADC, rebuilt from the photoelectrons. Gammas with fewer than 9 p.e. have no signal and are skipped. A table written before this column existed is refused, with
                    the command to convert it again.
``"r0"``           the raw ``r0`` table (``triggerkit-convert --waveform r0``) of a simulation made WITHOUT noise (no NSB, no electronic noise): its raw ADC is already the signal on a constant
                    pedestal and is taken as it is, pixel by pixel, after subtracting the pedestal stored with it (its ``pedestal`` column, 0 for ``FADC_PEDESTAL 0``: nothing is estimated), as ``triggerkit-merge --signal r0``.

The signal is moved by a whole number of samples (nothing is interpolated) so that its peak, the sample of the maximum of the signal summed over the camera, lands on
``target_sample`` (25, the middle of the 50 real samples), plus, if ``max_shift`` is not 0, a random whole shift in ``[-max_shift, max_shift]`` that is also a function of the
seed and the event: the pulse is then not always at the same sample. A part of the pulse that leaves the window is cut, never wrapped.

How exact it is
---------------
The sum ``raw + k x signal`` (``k``: the voltage drop factor of each pixel) is rounded to an integer ADC, clipped to 0..4095 and given to the FADC of sst1mpipe (``TriggerEmulator._compute_trigger_traces``) with the pedestal stored with the real event: the same arithmetic
as ``triggerkit.tools.merge.merge_pixels``, so the two agree event by event for the same pair, the same peak and the same shift. A pixel the camera flagged without data (``pixels_flags`` 0) gets no
signal, as in ``triggerkit-merge`` (its raw ADC was replaced by its pedestal when the real file was converted). Where they can still differ: (i) the peak of a gamma is the first of two samples
whose camera-summed signals are close: here the peak is taken on the signal already rounded per pixel (``true_signal_r0``, integers), in ``triggerkit-merge`` on the float signal, and the rounding of up to 1296 pixels adds a few ADC to the camera sum, so the two peaks differ by one sample for a few percent of the events (3.4 % on synthetic gaussian pulses; not measured on the production), and the gamma is then shifted by one sample more or less than in ``triggerkit-merge``, both being valid; (ii) a shift that asks for a pulse starting before sample 0 of the simulation table
(``triggerkit-merge`` re-evaluates the model there, a table cannot). Measured with the patch-level version of this merge, on 1773 gammas against the pixel-level merge of the same pairs: 4 events in 1773
(the two causes above), no decision of the patch7 or the TDSCAN changed side.

Limits
------
* The voltage drop of the SiPMs is applied as in ``triggerkit-merge`` (``simulated_charge_drop``, required: see :mod:`triggerkit.camera.voltage_drop`): the signal of each pixel is multiplied by the charge drop of that pixel in the
  chunk of 100 pedestal events of the real event over ``simulated_charge_drop``; the pedestal events of a chunk the model does not cover are not in the pool, and a file without a usable chunk is refused: a bright night (about 1.6 GHz for telescope 22) cannot be used
  ("Limit: a bright sky" in that module). Apart from it, the gain of the simulated telescope is assumed to be that of the camera.
* The window of the dataset must fit the samples of the REAL data (50), not the 82 of the simulation files: ``Fixed(16, 50)`` does not fit and is refused at once.
* ``nsb_roll=True`` (the default of ``TriggerDataset``) would roll the pixels of the NSB rows only, never of the merged gammas: the two classes would differ by broken neighbour
  correlations. A warning is given; pass ``nsb_roll=False``.
* The pool lives in the memory of the process, as raw pixels: 130 kB per pedestal event (a night file: 871 events, 113 MB), against 78 kB per event on disk (zlib).
* The merge adds about 0.22 ms per gamma (pixel level, sst1mpipe's FADC, 82 samples, measured on the GPU box on 2026-12-07; 0.41 ms with the FADC of 0.3.0). A patch-level addition, which no longer exists, is not possible: a real ``r0alpha`` is clipped at 0 by the FPGA, so it cannot be added to exactly.
* ``features["true_signal"]`` of a batch is a float32 whose values went through a float16 in the reader, as for every true signal: whole numbers above 2048 are rounded to 2 ADC (2049 gives 2048), which does not matter for the 16 ADC threshold of the maps and does for an exact comparison with ``true_signal_r0_alpha`` of a bright patch.
* A gamma whose whole pulse leaves the window (a large ``max_shift``) is skipped; ``target_sample`` outside the real window is refused at once, and a ``target_sample`` +- ``max_shift`` that can leave it gives a warning.
* Validation: ``TriggerDataset`` splits the gamma files between training and validation but by default NOT the NSB (here the pool): training and validation then see the same noise events. ``TriggerDataset(split_nsb=True)`` splits the real FILES like the gamma files and each split's showers meet only the noise of its own files (several real files needed).
"""
import os
import warnings
import zlib

import numpy as np

from triggerkit.FileIO import layout
from triggerkit.camera import sst1m, voltage_drop
from triggerkit.data.simulation import NsbSet

SIGNALS = ("true-signal", "r0")
ADC_MAX = 4095                     # clip of a raw pixel, as triggerkit.tools.merge
TARGET_SAMPLE = 25                 # the sample of the real window where the peak of the gamma lands (triggerkit-merge: the middle of 50 samples)
REAL_TABLE = "real/event/telescope/tel_001"


def shift_signal(signal, shift, n_samples):
    """``signal`` (n, ns) moved by the integer ``shift`` into a window of ``n_samples``: sample k of the result is sample k - shift of ``signal`` (0 where there is none)."""
    out = np.zeros((signal.shape[0], n_samples), dtype=signal.dtype)
    lo, hi = max(0, shift), min(n_samples, signal.shape[1] + shift)
    if hi > lo:
        out[:, lo:hi] = signal[:, lo - shift:hi - shift]
    return out


class NoisePool:
    """The pedestal events of one converted real file, as raw pixels: ``waveforms`` ``(n, 1296, T)`` uint16, ``pedestal`` ``(n, 1296)`` float32, ``off`` ``(n, 1296)`` bool (a pixel the camera
    flagged without data), and their ``event_id``. Only the rows of the pedestal events (``event_type`` with the bit ``PEDESTAL_BIT``) are read from the file.

    The voltage drop (:mod:`triggerkit.camera.voltage_drop`): the pedestal events are cut in chunks of 100 in file order; ``tel_id`` is the telescope of the file (21 or 22), ``chunk`` ``(n,)`` the
    chunk of each event kept, ``variance`` and ``charge_drop`` ``(n_chunks, 1296)`` the pedestal variance of each pixel in each chunk and the charge drop of the model there, ``chunk_usable``
    ``(n_chunks,)``. The events of a chunk with a pixel out of the range of the model are NOT in the pool (``n_dropped`` events, a warning says so): the pool holds only noise a shower can be merged on."""

    def __init__(self, path):
        import h5py
        import hdf5plugin  # noqa: F401  (registers the compression filters)

        self.path = path
        raw = layout.group_name(layout.R0) + "/tel_001"
        with h5py.File(path, "r") as f:
            if raw not in f:
                raise KeyError(f"{path}: no raw r0 table {raw!r}: convert the real file again with `triggerkit-convert --waveform r0` (or both).")
            table = f[raw]
            layout.check_r0_is_raw(table.dtype["waveform"].shape, repr(path))
            if REAL_TABLE not in f:
                raise KeyError(f"{path}: no table {REAL_TABLE!r} (event_type of the events): this is not a converted real file.")
            event_type, real_ids = f[REAL_TABLE]["event_type"], f[REAL_TABLE]["event_id"]
            if len(event_type) != len(table) or not np.array_equal(real_ids, table["event_id"]):
                raise ValueError(f"{path}: the r0 table and the real/event/telescope table do not hold the same events")
            rows = np.flatnonzero(layout.is_pedestal(event_type))               # an empty event_type (-1) is not a pedestal event
            if len(rows) == 0:
                raise ValueError(f"{path}: the real file has no pedestal event (event_type with the bit {layout.PEDESTAL_BIT:#x}) among those converted, so it has no noise to offer")
            if "tel_id" not in (f[REAL_TABLE].dtype.names or ()):
                raise KeyError(f"{path}: the table {REAL_TABLE!r} has no tel_id column (the telescope, 21 or 22, sets the voltage drop model): convert the real file again")
            tel_ids = np.unique(f[REAL_TABLE]["tel_id"][rows.tolist()])
            if len(tel_ids) != 1:
                raise ValueError(f"{path}: the pedestal events are of several telescopes ({tel_ids.tolist()})")
            self.tel_id = int(tel_ids[0])
            chosen = table[rows.tolist()]
        self.waveforms = np.ascontiguousarray(chosen["waveform"])
        self.pedestal = np.ascontiguousarray(chosen["pedestal"], dtype=np.float32)
        self.off = (np.asarray(chosen["pixels_flags"]) == 0) if "pixels_flags" in (chosen.dtype.names or ()) else np.zeros(self.pedestal.shape, dtype=bool)
        self.event_id = np.array(chosen["event_id"])                 # a COPY: a view of the structured array would keep all of it (the raw pixels twice over) alive for as long as the pool lives
        del chosen
        if self.waveforms.ndim != 3 or self.waveforms.shape[1] != sst1m.N_PIXELS:
            raise ValueError(f"{path}: the raw waveforms have shape {self.waveforms.shape}, expected (events, {sst1m.N_PIXELS}, samples)")
        # the voltage drop: one variance per pixel and chunk of 100 pedestal events, the events of a chunk out of the range of the model are dropped
        stds = np.stack([voltage_drop.event_std(waveform) for waveform in self.waveforms])
        chunks = voltage_drop.chunks_of(stds, self.off, self.tel_id)
        self.variance, self.charge_drop, self.chunk_usable = chunks.variance, chunks.charge_drop, chunks.usable
        keep = chunks.usable[chunks.chunk]
        self.n_dropped = int((~keep).sum())
        if self.n_dropped:
            if not keep.any():
                raise ValueError(f"{path}: every chunk of pedestal events has a pixel whose variance is out of the range of the voltage drop model of telescope {self.tel_id} "
                                 f"({voltage_drop.model().variance_range(self.tel_id)[1]:.1f} ADC² at most; highest here {np.nanmax(self.variance):.1f}): no noise a shower can be merged on")
            warnings.warn(f"{path}: {int((~chunks.usable).sum())} of {len(chunks.usable)} chunks of pedestal events ({self.n_dropped} of {len(keep)} events) are not used: a pixel has a variance out of the "
                          f"range of the voltage drop model of telescope {self.tel_id} ({voltage_drop.model().variance_range(self.tel_id)[1]:.1f} ADC² at most)", UserWarning, stacklevel=2)
            self.waveforms, self.pedestal, self.off, self.event_id = (np.ascontiguousarray(a[keep]) for a in (self.waveforms, self.pedestal, self.off, self.event_id))
        self.chunk = chunks.chunk[keep]

    def __len__(self):
        return len(self.waveforms)

    @property
    def n_samples(self):
        return self.waveforms.shape[2]

    def alpha(self, row):
        """The FADC output of a noise event alone, ``(432, T)`` uint8."""
        from sst1mpipe.trigger import TriggerEmulator
        return TriggerEmulator._compute_trigger_traces(self.waveforms[row], self.pedestal[row])


_POOLS = {}


def load_pool(path):
    """The :class:`NoisePool` of a file, read once per process (read again if the file was written again since: the old pool is dropped, not kept)."""
    key, mtime = os.path.abspath(path), os.path.getmtime(path)
    if key not in _POOLS or _POOLS[key][0] != mtime:
        _POOLS[key] = (mtime, NoisePool(path))
    return _POOLS[key][1]


class RealNoise(NsbSet):
    """The real NSB of a ``Simulation``, and the noise the gammas are merged onto. See the module docstring.

    WARNING: NOT VALIDATED YET: do not use RealNoise for now. The merge of simulated showers on real noise, its alignment and the efficiencies it gives are still being tested; train and evaluate on the simulated NSB (for example nsb_triggerless of dataset_hdf5_v1) instead.

    Parameters
    ----------
    files : paths of real files converted with ``triggerkit-convert --waveform r0`` (path, glob pattern or list).
    signal : ``"true-signal"`` or ``"r0"``, where the signal of a gamma comes from.
    target_sample : the sample of the real window where the peak of each gamma lands.
    max_shift : 0, or the largest whole number of samples the pulse is moved around ``target_sample`` (a random shift per gamma, from the seed).
    seed : makes the gamma / noise pairs and the shifts reproducible.
    simulated_charge_drop : REQUIRED. The charge drop (voltage drop of the SiPMs) already in the simulated signal, one number in (0, 1]: 1.0 for a simulation made with the nominal (dark)
        parameters; 0.970 for the noise-free gammas tuned "low" (TEL2, 177 MHz), 0.950 for ``NSBmed4`` (TEL2, 300 MHz) (``voltage_drop.charge_drop_at_rate(22, 177)``). The signal of every
        pixel is multiplied by the charge drop of that pixel in the real pedestal events (from their variance, per chunk of 100) over this number: :mod:`triggerkit.camera.voltage_drop`.
        The pedestal events of a chunk with a pixel out of the range of the model are left out of the pool (a warning), a file with no usable chunk raises ``ValueError``: bright nights are not covered.
        How to find the value for a simulation, check a real file first and read the factor a gamma got (``pools()[i].charge_drop[pools()[i].chunk[row]]`` of its :meth:`pair`): the module docstring of
        :mod:`triggerkit.camera.voltage_drop`. ``n_pe`` stays the simulated one; real files of telescope 21 are accepted although the simulations are tuned for telescope 22.
    """

    def __init__(self, files, *, simulated_charge_drop, signal="true-signal", target_sample=TARGET_SAMPLE, max_shift=0, seed=1337):
        super().__init__(files)
        self.simulated_charge_drop = voltage_drop.check_simulated_charge_drop(simulated_charge_drop)
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
        if int(target_sample) < 0 or int(max_shift) < 0 or int(seed) < 0:
            raise ValueError(f"target_sample, max_shift and seed must be >= 0, got {target_sample}, {max_shift} and {seed}")
        self.signal, self.target_sample, self.max_shift, self.seed = signal, int(target_sample), int(max_shift), int(seed)

    def subset(self, files):
        """A :class:`RealNoise` with the same settings on only ``files`` (the pools are the ones already loaded: nothing is read twice)."""
        return RealNoise(list(files), simulated_charge_drop=self.simulated_charge_drop, signal=self.signal, target_sample=self.target_sample, max_shift=self.max_shift, seed=self.seed)

    # ---- the pool
    def pools(self):
        """The pools of the real files, loaded at the first call and kept by this object (not looked up again for every gamma: a file written again afterwards is not seen by this ``RealNoise``)."""
        if getattr(self, "_pools", None) is None:
            pools = [load_pool(path) for path in self.files]
            if len({pool.n_samples for pool in pools}) > 1:
                raise ValueError(f"the real files do not have the same number of samples: {sorted({pool.n_samples for pool in pools})}")
            self._pools = pools
        return self._pools

    @property
    def n_samples(self):
        return self.pools()[0].n_samples

    def size(self):
        return sum(len(pool) for pool in self.pools())

    def simulated(self):
        """Events of the pool: the denominator of a rate of NSB triggers is the number of NSB events read."""
        return self.size()

    def written(self, tel_id_only=None):
        return self.size()

    # ---- the pairs
    def pair(self, gamma_file, event_id):
        """``(noise file index, row in its pool, extra shift)`` the gamma ``event_id`` of ``gamma_file`` is merged with: a function of the seed and these two only."""
        rng = np.random.default_rng([self.seed, zlib.crc32(os.path.basename(str(gamma_file)).encode()), int(event_id) & 0xFFFFFFFF])
        pools = self.pools()
        index = int(rng.integers(sum(len(pool) for pool in pools)))
        extra = int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift else 0
        for file_index, pool in enumerate(pools):
            if index < len(pool):
                return file_index, index, extra
            index -= len(pool)
        raise AssertionError("unreachable")

    def merge(self, gamma_file, event_id, waveform, true_signal_r0=None, r0_pedestal=None):
        """The gamma merged with its noise: ``(alpha (1, 432, T) uint16, signal (432, T) float16)``, or ``None`` when the event has no signal to add.

        The signal of the gamma is, with ``signal="true-signal"``, ``true_signal_r0`` ``(1296, Ts)`` (the column of the ``true_signal`` table: integer ADC per pixel, ``None`` when the file has
        no such table) and, with ``signal="r0"``, ``waveform``, the raw ``r0`` ``(1, 1296, Ts)`` (or ``(1296, Ts)``) of a noise-free simulation, minus ``r0_pedestal`` ``(1296,)``, the pedestal stored with it (the
        ``pedestal`` column of its ``r0`` table; 0 for a production with ``FADC_PEDESTAL 0``, which then changes nothing). The pedestal is required: no estimate (a median) is made.
        ``alpha`` is the FADC of the real pedestal event plus that signal; ``signal`` the gamma alone in the window of the real event, summed over the 3 pixels of each patch
        (each pixel rounded to an integer first), as ``triggerkit-merge --true-signal`` writes it.

        The voltage drop: the signal of each pixel is first multiplied by ``k`` = the charge drop of that pixel in the chunk of the pedestal event / ``simulated_charge_drop``
        (:mod:`triggerkit.camera.voltage_drop`); both ``alpha`` and ``signal`` hold the scaled gamma. The peak (hence the shift) is the one of the signal BEFORE the scaling.
        """
        if self.signal == "true-signal":
            if true_signal_r0 is None:
                raise ValueError("signal='true-signal' needs the true_signal_r0 column of the true_signal table: convert the simulation with `triggerkit-convert --true-signal`")
            pixels = np.asarray(true_signal_r0, dtype=np.int32)
        else:
            raw = np.asarray(waveform, dtype=np.float64)
            raw = raw.reshape(-1, raw.shape[-1])
            if r0_pedestal is None:
                raise ValueError("signal='r0' needs the pedestal stored with the raw r0 of the simulation (the `pedestal` column of its r0 table): it is subtracted as it is, never estimated")
            pedestal = np.asarray(r0_pedestal, dtype=np.float64).reshape(-1)
            if pedestal.shape[0] != raw.shape[0]:
                raise ValueError(f"the pedestal has {pedestal.shape[0]} values for {raw.shape[0]} pixels")
            pixels = raw - pedestal[:, None]
        if pixels.shape[0] != sst1m.N_PIXELS:
            raise ValueError(f"the simulated signal has {pixels.shape[0]} pixels, expected {sst1m.N_PIXELS}: {'give a raw r0 (convert with --waveform r0)' if self.signal == 'r0' else 'a true_signal_r0 table'} of the camera")
        if not pixels.any():
            return None                                       # fewer than 9 p.e. (no model), or nothing in the file
        file_index, row, extra = self.pair(gamma_file, event_id)
        pool = self.pools()[file_index]
        n_samples = pool.n_samples
        shift = self.target_sample - int(np.argmax(pixels.sum(axis=0))) + extra
        placed = shift_signal(pixels, shift, n_samples)                                                 # the gamma alone in the window of the real event
        if not placed.any():
            return None                                       # the pulse is entirely outside the window (a large shift): a gamma with no signal, not a gamma on pure noise
        placed = placed * voltage_drop.factor(pool.charge_drop[pool.chunk[row]], self.simulated_charge_drop)[:, None]      # the voltage drop of each pixel under the sky of this pedestal event
        patches = np.rint(placed)[sst1m.patch_triplets()].sum(axis=1)                                   # the target: every pixel, flagged or not
        placed[pool.off[row]] = 0                             # a pixel without data in the real event gets no signal, as in triggerkit-merge
        merged = np.clip(np.rint(pool.waveforms[row].astype(np.float64) + placed), 0, ADC_MAX).astype(np.int16)
        from sst1mpipe.trigger import TriggerEmulator
        alpha = TriggerEmulator._compute_trigger_traces(merged, pool.pedestal[row])
        limit = np.finfo(np.float16).max
        return alpha.astype(np.uint16)[None], np.clip(patches, -limit, limit).astype(np.float16)


class RealNoiseOpener:
    """Reads the pedestal events of a converted real file as NSB events, with the interface of the other openers (the 10-tuple per event)."""

    accepts_native_waveform = True

    def __init__(self, path, **_ignored):
        self.pool = load_pool(path)
        self._row = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        return None

    def __iter__(self):
        self._row = 0
        return self

    def __next__(self):
        if self._row >= len(self.pool):
            raise StopIteration
        row, self._row = self._row, self._row + 1
        stat = {"telescope": 1, "event_id": int(self.pool.event_id[row])}
        alpha = self.pool.alpha(row)
        return ([1], [alpha], [alpha], None, None, None, None, [np.zeros(sst1m.N_PATCHES, dtype=np.int32)], [stat], row)     # the same alpha at both waveform levels
