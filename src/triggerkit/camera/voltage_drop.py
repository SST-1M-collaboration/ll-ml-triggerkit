r"""The voltage drop of the SiPMs, for simulated showers merged on REAL pedestal events.

The night-sky background makes a current in each SiPM; through the bias resistor it lowers the voltage of the pixel, hence its gain and its photon detection efficiency: the same shower gives a
smaller signal under a bright sky. A real pedestal event carries the noise of its sky, but a simulated shower added to it was made with the response of ONE fixed NSB level (sim_telarray has no
voltage drop: it is put in by tuning the camera for a level). Before it is added, the signal of the shower is therefore multiplied, pixel by pixel, by::

    k_i = charge_drop(tel, v_i) / simulated_charge_drop

* ``v_i`` is the variance (ADC²) of the samples of pixel ``i`` in the pedestal events around the one the shower is merged on: the pedestal events of a real file are cut, in file order, in chunks
  of ``CHUNK_SIZE`` (100) consecutive events (:func:`chunk_slices`), and ``v_i`` is the square of the mean, over the events of the chunk, of the std of the samples of each event (:func:`variance`:
  the definition of sst1mpipe's ``PedestalWaveformAggregator``). The bias circuit is slow (an RC filter): the drop follows the mean current, so one value per chunk and not per event.
* ``charge_drop`` is sst1mpipe's ``SiPMVoltageDropModel.charge_drop``: 1 + (gain slope + PDE slope) x the baseline shift given by the spline of the telescope (21 or 22) at that variance. About 1 in the
  dark (the model gives 1.003 at a variance of 0 and stays above 1 up to about 3 ADC² for telescope 22, 1 ADC² for telescope 21: a quiet pixel gets up to 0.3 % MORE signal; it is not limited to 1),
  about 0.95 at 300 MHz and 0.76 at 1.6 GHz for telescope 22.
* ``simulated_charge_drop`` is the charge drop ALREADY in the simulated signal, one number for the camera (a simulation is tuned for one level, the same in every pixel): 1.0 for a production made
  with the nominal (dark) parameters. It is a temporary correction for the productions tuned for an NSB level (C. Alispach, 2026-12-09: the noise-free simulations are to be made again with the
  nominal parameters); for those, the value of the model at the level of the tuning, :func:`charge_drop_at_rate`: 0.970 for the "low" tuning (TEL2, 177 MHz) of the noise-free gammas, 0.950 for
  ``NSBmed4`` (TEL2, 300 MHz).

Out of the range of the model
-----------------------------
The spline of a telescope is defined up to a variance (74.2 ADC² for telescope 21, 339.9 for telescope 22: ``SiPMVoltageDropModel.variance_range``). sst1mpipe (0.32.0a2, 0.32.0b1) EXTRAPOLATES above it, down
to negative charge drops (telescope 21: -0.49 at 80 ADC²); here the charge drop is NaN there (:func:`charge_drop`), and a chunk with such a pixel is NOT USED at all (:func:`chunks_of`): neither for
the merge nor as noise alone. A pixel the camera flagged without data in every event of the chunk has no variance: it gets no signal in the merge anyway, and does not make the chunk unusable.

How to use it
-------------
1. Find the charge drop already in the simulation. The simtel file names the NSB level its camera was tuned for in the QE file of its history (``qe_SST1M_5477_ave_TEL2_NSB177.0.dat``: telescope 2,
   177 MHz; a file made with the nominal parameters has the plain ``qe_SST1M_5477_ave.dat``, and its value is 1.0)::

       import re
       from eventio import EventIOFile
       from eventio.simtel.objects import History

       def tuning(simtel_path):                       # [(telescope, NSB in MHz)] of the QE files named in the history of a simtel file
           for block in EventIOFile(simtel_path):
               if isinstance(block, History):
                   text = b""
                   for item in block:
                       try:
                           parsed = item.parse()
                       except Exception:              # some history entries of the productions cannot be parsed: skipped
                           continue
                       text += b" " + (parsed[1] if isinstance(parsed, tuple) else parsed)
                   return sorted(set(re.findall(rb"qe_SST1M_\w+?_TEL(\d)_NSB([\d.]+)\.dat", text)))

       tuning("gamma_..._100000.corsika.gz.NSBno.simtel.gz")       # [(b'2', b'177.0')]
       voltage_drop.charge_drop_at_rate(22, 177)                    # 0.970: the value of simulated_charge_drop (TEL2 of the simulation is telescope 22)

   Nothing checks that the value given matches the simulation: a wrong one scales every signal by the same wrong factor.

2. Check a real file before a long run (``triggerkit.tools.merge.pedestal_chunks`` reads its pedestal events once; a FITS file or a converted one)::

       info = merge.pedestal_chunks("SST1M2_20260121_0585.fits.fz")
       info.tel_id, len(info.rows)                                  # 22, 67 pedestal events
       info.chunks.usable                                           # [True]: one chunk, usable
       np.nanmedian(info.chunks.variance), np.nanmax(info.chunks.variance)       # 53 and 170 ADC² (the limit of telescope 22 is 339.9)
       k = info.chunks.charge_drop / 0.970                          # (n_chunks, 1296): the factor each pixel would get, here 0.85 to 1.03

3. Merge: ``triggerkit-merge --simulated-charge-drop 0.970 ...``, ``merge.merge(..., simulated_charge_drop=0.970)`` or ``RealNoise(files, simulated_charge_drop=0.970, ...)``.

4. Read the factor that was applied. In a file of ``triggerkit-merge`` (a chunk is numbered inside its real file: the pair ``(real_file, real_chunk)`` names it)::

       events = h5.root.merge.event.telescope.tel_001.read()
       chunks = h5.root.merge.pedestal_chunks.tel_001.read()
       settings = json.loads(h5.root.merge.event.telescope.tel_001.attrs.settings)
       row_of = {(int(c["real_file"]), int(c["chunk"])): i for i, c in enumerate(chunks)}
       rows = [row_of[int(e["real_file"]), int(e["real_chunk"])] for e in events]
       k = chunks["charge_drop"][rows] / settings["simulated_charge_drop"]        # (n_events, 1296); NaN: a pixel without data in the whole chunk (it got no signal)

   With ``RealNoise`` (nothing is written)::

       file_index, row, _ = noise.pair(gamma_file, event_id)
       pool = noise.pools()[file_index]
       k = voltage_drop.factor(pool.charge_drop[pool.chunk[row]], noise.simulated_charge_drop)      # (1296,)

To keep in mind
---------------
* The simulations are tuned for telescope 22 (TEL2). Real files of telescope 21 are accepted without a warning: the factor then mixes the model of telescope 21 (the real sky) with a signal
  that has the response of telescope 22.
* ``n_pe``, ``true_image`` and ``pe_count`` stay those of the simulation: an efficiency against ``n_pe`` now includes the loss of signal by the voltage drop (the same simulated ``n_pe`` gives
  a smaller signal under a brighter sky).
* A chunk never spans two real files, and a file with fewer than 200 pedestal events is one chunk. A file converted with ``--max-events`` gives the chunks of the events it holds.
* Every event with the pedestal bit is a pedestal event: a dark run (lid closed, variance about 1.6 ADC²) is accepted as noise and gives ``k`` about 1.03 with 0.970; do not give one for a sky.
* The model gives a charge drop slightly above 1 for a very quiet pixel (see above): ``k`` can exceed ``1 / simulated_charge_drop`` by 0.3 %.
* The gamma / noise pairs depend on the pedestal events that are used: leaving out a chunk changes the pairs of a seed.

Limit: a bright sky
-------------------
A whole chunk is refused for ONE pixel out of the model, so a bright night can have no usable pedestal event at all. Measured on 2026-12-09 with real files (first numbers: the variance of the
camera, median over the pixels; then the noisiest pixel):

* telescope 22, ordinary nights (2026-01-20 and 21, 200 and 300 MHz): 38 and 54 ADC², noisiest pixel 101 and 170 ADC² against the 339.9 of the model: every chunk usable;
* telescope 22, ``SST1M2_20261026_0028`` (the TDSCAN acquisition, about 1.6 GHz): 212 ADC², and in every chunk of 100 the same 4 to 6 pixels (501, 573, 609, 681, 886, sometimes 575) at 342 to
  475 ADC²: 0 usable chunk of 19, the file is refused (``NoisePool``: ``ValueError``; ``triggerkit-merge``: no usable pedestal event);
* telescope 21, 2026-01-20 (146 MHz): 22 ADC², noisiest pixel 48 to 57 ADC² against 74.2: every chunk usable, but with little margin: a brighter night of telescope 21 loses chunks early.

So the merge on real noise covers the ordinary nights and not the brightest ones; where the limit is between 300 MHz and 1.6 GHz for telescope 22 has not been measured. sst1mpipe's own calibration
(``CameraCoefficientsCalculator.charge_drop``) limits such a pixel to the end of the range instead; that is not done here (C. Alispach: out of the range the data are not usable).

What is not done: the optical crosstalk is not corrected (it also falls with the voltage: 5 to 8 % of signal, C. Alispach); the signal is scaled, its photoelectrons are not thinned (the PDE lowers
the NUMBER of photoelectrons: the mean charge is right, the fluctuations a little too small).
"""
from collections import namedtuple
from functools import lru_cache

import numpy as np

CHUNK_SIZE = 100                    # pedestal events per chunk: the default of sst1mpipe's pedestal statistics

# of the pedestal events of one real file: ``chunk`` (n_events,) the chunk of each pedestal event, ``variance`` and ``charge_drop`` (n_chunks, 1296), ``usable`` (n_chunks,) bool
Chunks = namedtuple("Chunks", "chunk variance charge_drop usable")


@lru_cache(maxsize=None)
def model():
    """sst1mpipe's ``SiPMVoltageDropModel`` of the SST-1M subarray (built once per process: it reads the subarray file)."""
    from sst1mpipe.utils.nsb_tools import SiPMVoltageDropModel
    from sst1mpipe.utils.utils import get_subarray
    return SiPMVoltageDropModel(subarray=get_subarray())


def chunk_slices(n_events, size=CHUNK_SIZE):
    """The chunks of ``n_events`` pedestal events in file order, as slices: ``size`` consecutive events each, the events left at the end (fewer than ``size``) joined to the last chunk; one chunk
    when there are fewer than ``2 * size`` events."""
    if n_events < 1:
        return []
    n_chunks = max(1, n_events // size)
    return [slice(k * size, (k + 1) * size if k < n_chunks - 1 else n_events) for k in range(n_chunks)]


def event_std(waveform):
    """The std of the samples of each pixel of ONE event, ``(1296,)`` float32, from its raw ``waveform`` ``(1296, T)``."""
    return np.asarray(waveform, dtype=np.float32).std(axis=-1)


def variance(stds, off=None):
    """The variance (ADC²) of each pixel over a chunk, ``(1296,)``: the square of the mean over the events of ``stds`` ``(n_events, 1296)``, the std of the samples of each event
    (:func:`event_std`). ``off`` ``(n_events, 1296)`` bool marks the pixels the camera flagged without data in an event (their raw ADC is not a measurement): they are left out of the mean, and a
    pixel off in every event is NaN."""
    stds = np.asarray(stds, dtype=np.float64)
    if off is None:
        return stds.mean(axis=0) ** 2
    on = ~np.asarray(off, dtype=bool)
    count = on.sum(axis=0)
    mean = np.where(count > 0, (stds * on).sum(axis=0) / np.maximum(count, 1), np.nan)
    return mean ** 2


def charge_drop(tel_id, variance):
    """The factor by which the charge of a shower is reduced at the pedestal ``variance`` (ADC², any shape) of telescope ``tel_id`` (21 or 22): sst1mpipe's ``SiPMVoltageDropModel.charge_drop``
    inside the range of its spline, NaN outside (sst1mpipe extrapolates there, down to negative values) and where the variance is NaN."""
    variance = np.asarray(variance, dtype=np.float64)
    low, high = model().variance_range(int(tel_id))
    inside = (variance >= low) & (variance <= high)                  # False for a NaN
    drop = np.full(variance.shape, np.nan)
    if inside.any():
        drop[inside] = model().charge_drop(int(tel_id), variance[inside])
    return drop


def charge_drop_at_rate(tel_id, rate_mhz):
    """The charge drop of the model at an NSB rate of photoelectrons ``rate_mhz`` (MHz) per pixel: the value of ``simulated_charge_drop`` for a simulation tuned for that level (the model has no
    such function: the variance that gives the rate is searched on its range). ``ValueError`` when the model does not reach the rate."""
    low, high = model().variance_range(int(tel_id))
    grid = np.linspace(low, high, 200001)
    rate = model().nsb_rate(int(tel_id), grid).to_value("MHz")
    if not rate[0] <= rate_mhz <= rate[-1]:
        raise ValueError(f"the voltage drop model of telescope {tel_id} covers {rate[0]:.0f} to {rate[-1]:.0f} MHz, not {rate_mhz} MHz")
    return float(model().charge_drop(int(tel_id), np.interp(rate_mhz, rate, grid)))


def chunks_of(stds, off, tel_id, size=CHUNK_SIZE):
    """The :class:`Chunks` of the pedestal events of one real file, in file order: ``stds`` ``(n_events, 1296)`` (:func:`event_std` of each), ``off`` ``(n_events, 1296)`` bool or None (the
    pixels flagged without data), ``tel_id`` 21 or 22. A chunk is ``usable`` when no pixel with a variance is out of the range of the model (see the module docstring)."""
    stds = np.asarray(stds)
    slices = chunk_slices(len(stds), size)
    chunk = np.zeros(len(stds), dtype=np.int32)
    variances = np.full((len(slices), stds.shape[1]), np.nan)
    for k, part in enumerate(slices):
        chunk[part] = k
        variances[k] = variance(stds[part], None if off is None else off[part])
    drop = charge_drop(tel_id, variances)
    usable = ~(np.isnan(drop) & ~np.isnan(variances)).any(axis=1)
    return Chunks(chunk, variances.astype(np.float32), drop.astype(np.float32), usable)


def check_simulated_charge_drop(value):
    """``value`` as a float, refused unless in (0, 1]: the charge drop already in the simulated signal (1.0: a nominal production)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"simulated_charge_drop must be a number in (0, 1] (1.0 for a simulation made with the nominal parameters), got {value!r}") from None
    if not 0 < number <= 1:
        raise ValueError(f"simulated_charge_drop must be in (0, 1] (1.0 for a simulation made with the nominal parameters), got {value!r}")
    return number


def factor(charge_drop_of_chunk, simulated_charge_drop):
    """``k`` ``(1296,)`` float64 by which the signal of each pixel is multiplied: the charge drop of the chunk over the one already in the simulation; 1 for a pixel without a variance (flagged
    without data in the whole chunk: it gets no signal anyway)."""
    k = np.asarray(charge_drop_of_chunk, dtype=np.float64) / simulated_charge_drop
    return np.where(np.isnan(k), 1.0, k)
