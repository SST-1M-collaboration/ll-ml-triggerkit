r"""``RealNoise``: simulated showers on REAL noise, merged when the batches are read.

WARNING: NOT VALIDATED YET: do not use RealNoise for results. Train and evaluate on the simulated NSB (for example nsb_triggerless of dataset_hdf5_v1) instead.

The real noise (pedestal events of real files) stays in memory as raw pixels; every simulated shower is added to one of them when it is read. Nothing is written
(``triggerkit-merge`` writes the same merge in a file, see the last example).

The merge
---------
``i``: pixel (1296), ``t``: sample (50, the real window), ``p``: patch (432, 3 pixels)::

    s_i(t)   signal of the shower alone, ADC above the pedestal            R_i(t)   raw ADC of the real pedestal event (baseline + NSB + electronic noise)
    b_i      baseline stored by the camera with the real event            v_i      variance (ADC²) of pixel i in the chunk of 100 pedestal events of the real event

    # 1. signal (it already holds the gain, the PDE and the crosstalk of the SIMULATED camera)
    signal="true-signal":  s_i(t) = rint( g_i x FADC_AMPLITUDE x sum_j a_j x pulse(t - t_j) )        # j: the p.e. of pixel i; triggerkit.camera.true_signal
    signal="r0":           s_i(t) = r0_i(t) - pedestal_i                                             # raw r0 of a noise-free simulation, its stored pedestal

    # 2. time: whole samples, no interpolation, what leaves the window is cut
    shift   = target_sample - argmax_t( sum_i s_i(t) ) + randint(-max_shift, max_shift)
    s'_i(t) = s_i(t - shift)

    # 3. voltage drop (triggerkit.camera.voltage_drop; sst1mpipe SiPMVoltageDropModel)
    B(v)  = baseline shift (ADC) at the variance v                         # spline of the telescope (21 or 22)
    c(v)  = 1 + (gain_drop_slope + pde_drop_slope) x B(v)                  # charge drop = gain AND PDE; NaN out of the range of the spline
    k_i   = c(v_i) / simulated_charge_drop

    # 4. addition on the raw pixels, BEFORE the FADC (the real noise is never scaled)
    M_i(t) = clip( rint( R_i(t) + k_i x s'_i(t) ), 0, 4095 )               # R_i(t) alone for a pixel flagged without data

    # 5. FADC of sst1mpipe (TriggerEmulator._compute_trigger_traces), baseline of the REAL event
    alpha_p(t)       = clip( sum_{i in p} min( M_i(t) - floor(b_i), 4095 ), 0, 255 )       # the batch: 432 x 50, uint16
    true_signal_p(t) = sum_{i in p} rint( k_i x s'_i(t) )                                  # the target, with targets=("class", "true_signal")

=========================  ==========================================================================================================
``FADC_AMPLITUDE``         gain of the simulation, ADC per p.e. at the pulse peak: 6.68 ("low" tuning), 6.57 (``NSBmed4``)
``g_i``                    relative gain of the pixel (``1 / flat_fielding``, mean 1, 1.6 % rms)
``a_j``, ``t_j``           charge (single-p.e. spectrum, a Borel distribution: it holds the optical crosstalk) and time of a p.e.
slopes (gain, PDE)         per ADC of baseline shift: tel 22 -0.00118, -0.000663; tel 21 -0.00487, -0.00317
``simulated_charge_drop``  ``c`` ALREADY in the simulation: 1.0 nominal (dark) parameters, 0.970 "low" (TEL2, 177 MHz), 0.950 ``NSBmed4`` (TEL2, 300 MHz)
=========================  ==========================================================================================================

Worked example, telescope 22 at 300 MHz, a simulation tuned "low"::

    v = 53.5 ADC²  ->  B = 26.9 ADC  ->  gain x 0.968, PDE x 0.982  ->  c = 0.950  ->  k = 0.950 / 0.970 = 0.979

    voltage_drop.charge_drop_at_rate(22, 177)        # 0.970: simulated_charge_drop of a simulation tuned for TEL2 at 177 MHz
    file_index, row, _ = noise.pair(gamma_file, event_id)
    pool = noise.pools()[file_index]
    k = voltage_drop.factor(pool.charge_drop[pool.chunk[row]], noise.simulated_charge_drop)      # (1296,): the factor this gamma gets

Not modelled: the crosstalk is not rescaled (it falls with the voltage: 5 to 8 % too much charge under a bright sky); the PDE scales the amplitude, the p.e. are not
removed (mean charge right, fluctuations a little small); one ``k`` per chunk of 100 pedestal events, not per event; ``n_pe`` stays the one of the simulation.

Example: training and validation sets merged on the fly
-------------------------------------------------------
Noise-free gammas tuned "low" (``...NSBno.simtel.gz``) on the pedestal events of real FITS files. Convert once::

    # real noise: the pedestal events as raw pixels (78 kB per pedestal event)
    for f in /data/real/SST1M2_20260121_*.fits.fz; do
        triggerkit-convert --to-process-file "$f" --output-hdf5-file "noise/$(basename "$f" .fits.fz).hdf5" --waveform r0 --no-emulated --pedestal-only
    done
    # noise-free gammas: their raw r0 is the signal
    for f in /data/sim/gamma_*.NSBno.simtel.gz; do
        triggerkit-convert --to-process-file "$f" --output-hdf5-file "gammas/$(basename "$f" .simtel.gz).hdf5" --waveform r0
    done

Then::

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
    train, val = dataset.train_val_datasets()                               # numpy batches (keras.utils.PyDataset)
    features, label = train[0]
    features["waveform"]           # (64, 1, 432, 16) uint16; label 1: a gamma merged on a real pedestal event, label 0: a real pedestal event alone

An ordinary simulation (with NSB and noise): convert the showers with ``--true-signal``, pass ``signal="true-signal"`` and the charge drop of its tuning. Protons and muons
(``train_on``, ``watch``) are merged the same way and keep their label. Full script: ``examples/train_realnoise.py``.

Example: the same merge written in a file
-----------------------------------------
``triggerkit-merge`` reads the simtel files and the real files (FITS, or the ``noise/*.hdf5`` above) and writes ONE file, read as a gamma file::

    triggerkit-merge --simulated-charge-drop 0.970 --signal r0 \
        --simtel /data/sim/gamma_*.NSBno.simtel.gz \
        --real /data/real/SST1M2_20260121_*.fits.fz \
        --output-hdf5-file gammas_on_real.hdf5 \
        --seed 1337 --true-signal

    # or with the real files converted first (the ``noise/*.hdf5`` above): the same command with
        --real noise/*.hdf5

    sim = Simulation(gamma=["gammas_on_real.hdf5"], ...)
    chunks = h5.root.merge.pedestal_chunks.tel_001.read()       # variance and charge_drop per pixel and chunk; an event names its chunk by (real_file, real_chunk)

The simulated side is always the simtel files (showers converted to HDF5 are not read by ``triggerkit-merge``: with both sides converted, the merge is ``RealNoise``).
Options and tables: ``docs/merge.rst``; the formulas typeset: ``docs/real_noise.rst``. ``r0alpha`` is never merged (the FPGA clips it at 0: the noise below 0 is lost).

Rules
-----
* Pairing: the pedestal event of a shower is a function of ``seed``, the BASE NAME of its file and its event number only (same pair in every epoch, run and process). Drawn
  from the whole pool with replacement. Two files with the same name and event numbers get the same noise; the noise is that of ONE camera: use ``tel_id_only``.
* Voltage drop: a chunk of 100 pedestal events with one pixel out of the range of the model (variance above 74.2 ADC² for tel 21, 339.9 for tel 22) is dropped (a warning); a
  file with no usable chunk raises. A bright night cannot be used: ``SST1M2_20261026_0028`` (1.6 GHz) has 0 usable chunk of 19.
* A pixel flagged without data in the real event gets no signal. A shower with fewer than 9 p.e. (``"true-signal"``) or whose pulse leaves the window is skipped.
* The window must fit the 50 real samples: ``Fixed(16, 50)`` is refused. ``target_sample`` outside the window is refused.
* ``nsb_roll=True`` would roll the NSB rows only: a warning; pass ``nsb_roll=False``.
* Without ``split_nsb=True`` the training and the validation see the same noise events.
* Same arithmetic as ``triggerkit-merge`` (``merge.merge_pixels``). The two can differ by one sample of shift for a few percent of the events with ``"true-signal"``
  (peak taken on the rounded signal here, on the float signal there): 4 events in 1773 measured, no patch7 or TDSCAN decision changed.
* Memory: 130 kB per pedestal event (871 events: 113 MB). Time: about 0.22 ms per merged shower.
* ``features["true_signal"]`` went through a float16: whole numbers above 2048 are rounded to 2 ADC.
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
