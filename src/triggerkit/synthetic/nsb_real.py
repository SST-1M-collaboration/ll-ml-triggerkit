"""Synthetic night-sky background of the REAL SST-1M camera, at any NSB level: what the DigiCam trigger sees on real pedestal events.

.. warning::

   Good for TRAINING, to be used with caution for anything else. The generator is tuned on real pedestal events of ONE telescope (SST1M2, tel 22) on
   12 nights of 2026, and what was checked is what the trigger sees (FADC output, patch7 and TDSCAN thresholds, VALIDATION below): the thresholds at
   50 kHz are within 1-2 % on average from 100 to 4000 MHz. Do not use it to quote a trigger rate or a threshold of the real instrument: measure those
   on real pedestal events. Known gaps are listed below (KNOWN GAPS). A :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` repeats this when a
   :class:`RealNsbGenerator` is created.

:class:`~triggerkit.synthetic.nsb.NsbGenerator` is the sim_telarray configuration (one NSB level, a uniform camera, no voltage drop). This
module starts from the same recipe and replaces, one by one, what the real pedestals contradicted. It was written from scratch in December
2026 (``digicam-tdscan-triggering/python-reference/nsb_generator_v2``, model v3) against a bench of real events.

THE NSB LEVEL is given in MHz in the sst1mpipe convention (``RealNsbGenerator(nsb_mhz)``): the value sst1mpipe's ``SiPMVoltageDropModel.nsb_rate``
gives for the variance of the pedestal events, the number written in the monitoring of a real run. It is NOT the p.e. rate of sim_telarray (for the
same events 2.3 to 2.5 times lower up to 1000 MHz, 1.8 at 1958 MHz): ``self.rate`` holds that one, in p.e./ns per pixel.

RECIPE, per pixel and per event:

* photoelectrons: Poisson, ``rate`` x the pixel's relative rate, uniform in time from one pulse length (252 ns) before the window to its end;
* amplitude of each p.e.: drawn from the single-p.e. table of the configuration (``SST-1M_Borel_SPE_TEL2_NSB300.0.dat``, last column: prompt
  and afterpulses, mean 1, the whole table up to 9.5 p.e.) x ``fadc_amplitude`` (ADC at the pulse peak) x the pixel's relative gain;
* pulse: the configuration template ``pulse_out_tel2.txt`` plus a TAIL measured on the real pedestals (their covariance between samples):
  about -3 % of the peak 8 ns after it, +2 % from 16 to 28 ns, +0.6 to +1 % from 56 to 144 ns, nothing after 190 ns; integral +6.1 % over the
  template. The covariance does not tell a tail of every pulse from delayed pulses: all of it is in the pulse shape;
* electronic noise: Gaussian, 1.2 ADC per sample (white); pedestal 181 ADC with a spread of 20.6 between pixels; the sample is rounded;
* the DigiCam baseline is subtracted as the camera does: the baseline of a pixel is the mean of its last 1024 samples, so it is the level of
  the pixel plus the noise of that mean (variance = (signal variance x 6.3 samples + 1.44) / 1024, drawn per event and per pixel), and the
  trigger sees the sample minus its integer part;
* then the FADC: the 3 pixels of each patch are summed.

THE NSB LEVEL SETS TWO NUMBERS, ``rate`` and ``fadc_amplitude``: the real gain falls when the NSB rises (voltage drop of the SiPM bias). They
come from a table of 54 levels from 101 to 3967 MHz (real events grouped by variance; in each group the rate and the gain were fitted on the
variance and the skewness of the pixels), read by linear interpolation in log(NSB). From 6.86 ADC and 0.042 p.e./ns at 101 MHz to 4.6 ADC and
1.09 p.e./ns at 1958 MHz. An NSB outside the table is refused.

THE PIXELS ARE NOT ALIKE, and that is what sets the far tail of the trigger rates: on real events the pixel variance has a spread of 11-14 %
(4 % with the sim_telarray settings), a few tens of pixels are far off (stars, dead or noisy pixels), and 1 % of the pixels hold 16-36 % of
the large samples. A PATTERN is:

* the GAIN MAP of the camera: the relative amplitude of one p.e. of each pixel, measured once (92 files of 6 nights below 600 MHz; spread
  6.3 %). It is nearly fixed in reality (1-2.4 % of change between dark nights) and fixed here;
* a RATE PATTERN: the relative rate of each pixel in ONE real pedestal file (159 files of 9 nights, 100-4150 MHz), drawn at random among the
  files whose NSB is within a factor 1.25 of the requested one (the 6 nearest when there are fewer). The rate pattern of the real camera
  moves within a night (stars drift: 2 % in 20 minutes, 6 % between nights), so call :meth:`RealNsbGenerator.new_pattern` every
  ``PATTERN_EVENTS`` events (2000) to mix them; :meth:`RealNsbGenerator.event` alone never changes it;
* a pedestal per pixel.

OUTPUT: the SIGNED patch sums ``(432, n_samples)`` int16 before the clip to [0, 255], as :class:`~triggerkit.synthetic.nsb.NsbGenerator`: add
a shower signal, round and clip to get an ``r0alpha``. The signal of the shower generators has the voltage drop of a 300 MHz sky: give them the
same level, ``GammaGenerator().event(nsb_mhz=nsb_mhz)``. :meth:`RealNsbGenerator.r0_events` gives the raw r0 (ADC of the 1296 pixels and
the DigiCam baseline, as a real r0 file); :meth:`RealNsbGenerator.pixel_events` gives the pixels before the patch sum.

VALIDATION (2026-12-14). A bench of real pedestal events of tel 22: 12 nights of 2026 grouped by variance into 80 targets from 101 to 3967 MHz
(up to 4000 events each; 54 from the 9 nights used for tuning, 26 from 3 nights kept apart: 2026-01-07, 09-29, 11-07). This class, given
only the NSB of each target, 12 000 events of 50 samples per target with a new pattern every 2000, against the real events (generated / real
- 1; nights used for tuning, and the nights kept apart in brackets):

* pixel variance: -0.2 % on average (-0.7 %), spread between targets 0.7 % (1.8 %);
* patch7 threshold at 50 kHz: -0.5 % (-0.1 %) on average, rms 1.2 %, worst target 3.2 %;
* TDSCAN threshold at 50 kHz (register units): -1.1 % (-0.9 %) on average, rms 1.5 % (1.4 %), worst target 3.9 %. By NSB: -1.6 % below 150 MHz,
  -1.7 % from 150 to 250, -1.0 % from 250 to 450, -0.4 % from 450 to 1500, -1.2 % above. The bootstrap error of one target is 0.7 to 2 %;
* fraction of patch samples >= 64 ADC at the FADC output: -7.5 % below 150 MHz, -5 % from 150 to 250, -2.5 % from 250 to 450, within 2 % above;
* variance of the mean of the 50 samples of an event: -1.5 % at low NSB to +0.3 % at high NSB (-11 to -15 % without the pulse tail and the
  baseline subtraction).

What "kept apart" means here: no rate pattern, and nothing of the gain map or of the pulse, comes from those 3 nights; but the table of levels
was fitted on the events of all the nights of each variance group. The agreement is partly by construction (the levels were fitted on these
events): it shows that one recipe holds from 100 to 4000 MHz, not that another night or another telescope would agree as well.
With the sim_telarray recipe at the same rate and gain (uniform camera, template pulse, fixed pedestal) the same bench gives: fraction of
samples >= 64 ADC -10 to -27 % below 250 MHz and +5 to +15 % above 450 MHz, TDSCAN threshold -2 to -5 % below 250 MHz.
The figure of ``docs/synthetic.rst`` (``img/nsb_real_three_sources.png``) shows the FADC output, patch7 and TDSCAN curves of the real events, of
this class and of sim_telarray at 12 NSB levels.

KNOWN GAPS:

* below about 250 MHz the far tail is short: 5 to 8 % of the patch samples >= 64 ADC are missing and the TDSCAN threshold is 1.6-1.7 % low (up
  to 3-4 % on single targets), the patch7 threshold 1.2 % low below 150 MHz. The cause is not found: it is not showers in the pedestal
  windows nor a separate population of large pulses; the count of large pulses is very sensitive to the amplitude of one p.e. (1 % of
  amplitude = 14 % of the pulses at 60 ADC);
* the correlation between two successive samples is 1.6 % too low below 250 MHz (the real electronic noise is not white), and the kurtosis of
  the pixels is 8 % too high above 1500 MHz;
* the real signal has a slow component (slower than 4 us, 0.2-0.3 % of the variance, origin not identified) that the DigiCam baseline follows
  and removes: it is not generated, the trigger does not see it. Do not use the generator for what happens BEFORE the baseline subtraction;
* one telescope (tel 22), 12 nights of 2026: another camera has another gain map; the gain map does not change with the NSB here, it does a
  little in reality (each pixel has its own voltage drop);
* above 2600 MHz the table has two levels only (3221 and 3967 MHz) and their fitted rate and gain are less sure;
* showers and muons that fall in a real pedestal window (2 events in 31 000) are not there.

SPEED (i7-13700KF, 50 samples per event): 480 events/s per core at 100 MHz, 210 at 300 MHz, 73 at 900 MHz: the time is proportional to the
number of p.e. ``threads=N`` shares the events of :meth:`RealNsbGenerator.events` between N cores (2400 events/s at 300 MHz with 24 threads).
Every event has its own random stream, so the output does not depend on the number of threads, and ``events(n)`` is ``n`` times ``event()``.
"""
import os
import warnings

import numba
import numpy as np
from numba import njit, prange

from triggerkit.camera import sst1m, true_signal
from triggerkit.synthetic.gammas import KnownGapsWarning
from triggerkit.synthetic.nsb import N_SAMPLES, PATTERN_EVENTS, SAMPLE_NS

__all__ = ["PATTERN_EVENTS", "RealNsbGenerator"]

FADC_NOISE = 1.2                                 # ADC, per sample
FADC_PEDESTAL, FADC_VAR_PEDESTAL = 181.0, 20.6   # ADC: mean and spread between pixels
N_BASELINE = 1024                                # samples of the DigiCam baseline
NSB_WINDOW, N_NEAREST = 1.25, 6                  # rate patterns: real files within this factor of the NSB asked, or the nearest ones
PATTERN_MEDIAN = 0.998                           # median pixel of rate x gain^2 the table of levels was fitted with
SPE_STARTS = 4096                                # intervals of the start-index table of the single-p.e. search: a power of 2 (exact products)
SPE_FILE = os.path.join(true_signal.DATA, "SST-1M_Borel_SPE_TEL2_NSB300.0.dat")
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "nsb_real.npz")
KNOWN_GAPS = ("synthetic NSB of the real camera: good for training, to be used with caution for anything else. Tuned on real pedestal events of "
              "one telescope (SST1M2) and checked on what the trigger sees (FADC output, patch7 and TDSCAN thresholds within 1-2 % on average from 100 to "
              "4000 MHz); known gaps: far tail short below ~250 MHz (TDSCAN threshold 1-2 % low), successive samples slightly less correlated "
              "than the real ones, nothing of what the DigiCam baseline removes. Do not quote a rate or a threshold of the real instrument from "
              "it. See the docstring of triggerkit.synthetic.nsb_real.")


def load_spe(path):
    """(amplitudes, cumulative) of the single-p.e. table as sim_telarray uses it for the NSB: the last column (prompt + afterpulses), amplitudes
    scaled to a mean of 1, cumulative probability at each amplitude (0 at the first one, 1 at the last)."""
    d = np.loadtxt(path, comments="#")
    x, p = d[:, 0], d[:, -1]
    mean = np.trapezoid(x * p, x) / np.trapezoid(p, x)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(x))])
    return np.ascontiguousarray(x / mean), np.ascontiguousarray(cdf / cdf[-1])


# The random numbers of one event: Mersenne Twister MT19937 with its state in an array (624 words and the read position), the polar method for
# the Gaussian numbers and the Poisson draw of numpy's legacy RandomState, written out from numba's _random.c. numba's own np.random gives the
# same numbers but costs 11 ns per uniform number and 29 ns per Gaussian one, half of the time of an event at low NSB; and it is one state
# per thread, where each event needs its own.
MT_N, MT_M = 624, 397


@njit(cache=True)
def _mt_seed(state, seed):
    s = seed & 0xffffffff
    for pos in range(MT_N):
        state[pos] = s
        s = (1812433253 * (s ^ (s >> 30)) + pos + 1) & 0xffffffff
    state[MT_N] = MT_N


@njit(cache=True)
def _mt_shuffle(state):
    for i in range(MT_N - MT_M):
        y = (state[i] & 0x80000000) | (state[i + 1] & 0x7fffffff)
        state[i] = state[i + MT_M] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
    for i in range(MT_N - MT_M, MT_N - 1):
        y = (state[i] & 0x80000000) | (state[i + 1] & 0x7fffffff)
        state[i] = state[i + MT_M - MT_N] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
    y = (state[MT_N - 1] & 0x80000000) | (state[0] & 0x7fffffff)
    state[MT_N - 1] = state[MT_M - 1] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)


@njit(cache=True, inline="always")
def _u32(state):
    i = state[MT_N]
    if i >= MT_N:
        _mt_shuffle(state)
        i = 0
    y = np.int64(state[i])
    state[MT_N] = i + 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >> 18
    return y


@njit(cache=True, inline="always")
def _uniform(state):
    a = _u32(state) >> 5
    b = _u32(state) >> 6
    return (a * 67108864.0 + b) / 9007199254740992.0


@njit(cache=True)
def _loggam(x):
    x0, n = x, 0
    if x == 1.0 or x == 2.0:
        return 0.0
    elif x <= 7.0:
        n = int(7 - x)
        x0 = x + n
    x2 = 1.0 / (x0 * x0)
    gl0 = -1.39243221690590e+00
    for c in (1.796443723688307e-01, -2.955065359477124e-02, 6.410256410256410e-03, -1.917526917526918e-03, 8.417508417508418e-04,
              -5.952380952380952e-04, 7.936507936507937e-04, -2.777777777777778e-03, 8.333333333333333e-02):
        gl0 *= x2
        gl0 += c
    gl = gl0 / x0 + 0.5 * np.log(2 * np.pi) + (x0 - 0.5) * np.log(x0) - x0
    if x <= 7.0:
        for _ in range(n):
            gl -= np.log(x0 - 1.0)
            x0 -= 1.0
    return gl


@njit(cache=True)
def _poisson(state, lam):
    if lam >= 10.0:                                  # transformed rejection (Hoermann 1992), as numba_poisson_ptrs
        slam = np.sqrt(lam)
        loglam = np.log(lam)
        b = 0.931 + 2.53 * slam
        a = -0.059 + 0.02483 * b
        invalpha = 1.1239 + 1.1328 / (b - 3.4)
        vr = 0.9277 - 3.6224 / (b - 2)
        while True:
            u = _uniform(state) - 0.5
            v = _uniform(state)
            us = 0.5 - abs(u)
            k = int(np.floor((2 * a / us + b) * u + lam + 0.43))
            if us >= 0.07 and v <= vr:
                return k
            if k < 0 or (us < 0.013 and v > us):
                continue
            if (np.log(v) + np.log(invalpha) - np.log(a / (us * us) + b)) <= (-lam + k * loglam - _loggam(k + 1.0)):
                return k
    if lam == 0.0:
        return 0
    enlam = np.exp(-lam)                             # product of uniform numbers (Knuth), as numba for lam < 10
    x = 0
    prod = 1.0
    while True:
        prod *= _uniform(state)
        if prod <= enlam:
            return x
        x += 1


@njit(cache=True, inline="always")
def _normal_pair(state):
    """Two Gaussian numbers in the order np.random.standard_normal gives them (polar method: the second one is its cached value)."""
    while True:
        x1 = 2.0 * _uniform(state) - 1.0
        x2 = 2.0 * _uniform(state) - 1.0
        r2 = x1 * x1 + x2 * x2
        if r2 < 1.0 and r2 != 0.0:
            break
    f = np.sqrt(-2.0 * np.log(r2) / r2)
    return f * x2, f * x1


@njit(cache=True)
def _tables(pulse, spe_cdf):
    """(slope of the pulse between two points, start index of the single-p.e. search for each of the SPE_STARTS intervals of the uniform number)."""
    slope = np.empty(len(pulse) - 1)
    for m in range(len(pulse) - 1):
        slope[m] = pulse[m + 1] - pulse[m]
    return slope, np.searchsorted(spe_cdf, np.arange(SPE_STARTS + 1) / SPE_STARTS)


@njit(cache=True, inline="always")
def _store(trace, k, x, out):
    v = np.floor(trace[k] + x + 0.5)
    out[k] = min(max(v, 0.0), 65535.0)


@njit(cache=True, inline="always")
def _event(state, spare, n_samples, rate, amplitude, noise, pedestal, pulse_dt, pulse, slope, spe_x, spe_cdf, start, trace, out):
    # One event, out (1296, n_samples) raw ADC. The amplitude of a p.e. is found in the single-p.e. table from a start index tabulated for 4096
    # intervals of the uniform number, not by a search in the whole table (9999 points); the last sample of a p.e. is found beforehand with
    # two tests in the usual case, so the loop over its samples has no test inside; the slope of the pulse between two points is tabulated.
    # ``spare``: (value, 1 or 0) the second Gaussian number of a pair not used yet (only when n_samples is odd).
    last = len(pulse) - 1
    t_pulse = last * pulse_dt
    t_end = n_samples * SAMPLE_NS
    for i in range(len(rate)):
        trace[:] = pedestal[i]
        for _ in range(_poisson(state, rate[i] * (t_pulse + t_end))):
            t = -t_pulse + (t_pulse + t_end) * _uniform(state)
            u = _uniform(state)
            j = start[int(u * SPE_STARTS)]              # u x 4096 and the edges are exact in floating point: the edge is never above u
            while spe_cdf[j] < u:                       # = np.searchsorted(spe_cdf, u)
                j += 1
            j -= 1
            if j < 0:
                j = 0
            w = spe_cdf[j + 1] - spe_cdf[j]
            a = spe_x[j] + (spe_x[j + 1] - spe_x[j]) * ((u - spe_cdf[j]) / w if w > 0 else 0.0)
            a *= amplitude[i]
            # Samples k0 .. k1 - 1: from the p.e. to the last sample before the end of the pulse (position in the table < last) or of the
            # window. The position grows with k, so two tests around the expected end g settle k1; otherwise it is searched from k0.
            k0 = int(np.ceil(t / SAMPLE_NS)) if t > 0 else 0
            g = int((t + t_pulse) / SAMPLE_NS)
            k1 = -1
            if g >= n_samples:
                if ((n_samples - 1) * SAMPLE_NS - t) / pulse_dt < last:
                    k1 = n_samples
            elif (g * SAMPLE_NS - t) / pulse_dt < last:
                if g + 1 == n_samples or ((g + 1) * SAMPLE_NS - t) / pulse_dt >= last:
                    k1 = g + 1
            if k1 < 0:
                k1 = k0
                while k1 < n_samples and (k1 * SAMPLE_NS - t) / pulse_dt < last:
                    k1 += 1
            for k in range(k0, k1):
                s = (k * SAMPLE_NS - t) / pulse_dt
                m = np.uintp(int(s))                    # unsigned: no test of a negative index
                trace[k] += a * (pulse[m] + slope[m] * (s - int(s)))
        k = 0
        if spare[1] > 0 and n_samples > 0:
            _store(trace, 0, noise * spare[0], out[i])
            spare[1] = 0.0
            k = 1
        while k + 1 < n_samples:
            x, y = _normal_pair(state)
            _store(trace, k, noise * x, out[i])
            _store(trace, k + 1, noise * y, out[i])
            k += 2
        if k < n_samples:
            x, y = _normal_pair(state)
            _store(trace, k, noise * x, out[i])
            spare[0], spare[1] = y, 1.0


@njit(cache=True, parallel=True)
def _events_threads(seeds, n_samples, rate, amplitude, noise, pedestal, pulse_dt, pulse, spe_x, spe_cdf, out):
    """One random stream per event (``seeds[e]``), the events shared between the threads: the output does not depend on the number of threads."""
    slope, start = _tables(pulse, spe_cdf)
    for e in prange(len(seeds)):
        state = np.empty(MT_N + 1, np.uint32)
        _mt_seed(state, seeds[e])
        _event(state, np.zeros(2), n_samples, rate, amplitude, noise, pedestal, pulse_dt, pulse, slope, spe_x, spe_cdf, start,
               np.empty(n_samples), out[e])


@njit(cache=True, parallel=True)
def _subtract(adc, base, patch_of_pixel, pixels, patches):
    """``adc`` (n, 1296, s) minus the integer baseline ``base`` (n, 1296): into ``pixels`` (n, 1296, s) int32 if it has events, else summed per
    patch into ``patches`` (n, 432, s) int16."""
    for e in prange(len(adc)):
        if len(pixels):
            for i in range(adc.shape[1]):
                for k in range(adc.shape[2]):
                    pixels[e, i, k] = np.int32(adc[e, i, k]) - base[e, i]
        else:
            patches[e, :, :] = 0
            for i in range(adc.shape[1]):
                p = patch_of_pixel[i]
                for k in range(adc.shape[2]):
                    patches[e, p, k] += np.int32(adc[e, i, k]) - base[e, i]


class RealNsbGenerator:
    """Synthetic NSB events of the real camera at ``nsb_mhz`` (sst1mpipe convention, 101.5 to 3967 MHz). Read the module docstring: what is
    generated, what was validated and the known gaps; a :class:`~triggerkit.synthetic.gammas.KnownGapsWarning` is emitted at creation.

    ``seed``: anything ``numpy.random.default_rng`` takes. ``n_samples``: samples per event (82 as the simulated events; the real pedestal events
    have 50). ``threads`` (default None = one core): cores used by :meth:`events`, :meth:`pixel_events` and :meth:`r0_events`; the output does not depend on it.
    ``self.rate`` (p.e./ns per pixel, sim_telarray convention) and ``self.fadc_amplitude`` (ADC) hold what the NSB level gives."""

    def __init__(self, nsb_mhz, seed=None, n_samples=N_SAMPLES, threads=None):
        warnings.warn(KNOWN_GAPS, KnownGapsWarning, stacklevel=2)
        d = np.load(DATA_FILE)
        lo, hi = float(d["level_nsb_mhz"][0]), float(d["level_nsb_mhz"][-1])
        if not lo <= nsb_mhz <= hi:
            raise ValueError(f"nsb_mhz must be between {lo:.1f} and {hi:.1f} MHz (sst1mpipe convention), got {nsb_mhz!r}")
        if threads is not None and not 1 <= int(threads) <= numba.config.NUMBA_NUM_THREADS:
            raise ValueError(f"threads must be between 1 and {numba.config.NUMBA_NUM_THREADS}, got {threads!r}")
        self.nsb_mhz, self.n_samples, self.threads = float(nsb_mhz), int(n_samples), 1 if threads is None else int(threads)
        x = np.log(d["level_nsb_mhz"])
        self.rate = float(np.exp(np.interp(np.log(nsb_mhz), x, np.log(d["level_rate"]))))
        self.fadc_amplitude = float(np.interp(np.log(nsb_mhz), x, d["level_amplitude"]))
        self.pulse_dt, self.pulse = float(d["pulse_dt"]), np.ascontiguousarray(d["pulse"], dtype=np.float64)
        self.spe_x, self.spe_cdf = load_spe(SPE_FILE)
        self.gain_map = np.asarray(d["gain_map"], dtype=np.float64)
        # The rate patterns of this level: variance of each pixel of a real file / its median pixel, divided by the gain map squared. Scaled
        # together so that the median, over the pixels of normal variance, of their mean x gain^2 is the one the table was fitted with.
        near = np.abs(np.log(d["pattern_nsb_mhz"] / nsb_mhz))
        pick = np.flatnonzero(near < np.log(NSB_WINDOW))
        if len(pick) < N_NEAREST:
            pick = np.sort(np.argsort(near)[:N_NEAREST])
        self.pattern_files = [str(f) for f in d["pattern_file"][pick]]
        rate = np.clip(d["pattern_var_rel"][pick].astype(np.float64) / self.gain_map ** 2, 0.01, 30.0)
        mean = (rate * self.gain_map ** 2).mean(axis=0)
        good = (mean > 0.6 * np.median(mean)) & (mean < 1.4 * np.median(mean))
        self.rate_patterns = rate * (PATTERN_MEDIAN / np.median(mean[good]))
        # What the baseline needs: mean and variance of the signal of one p.e. per ns, exact for the pulse and the table as they are drawn.
        h, dc = self.pulse, np.diff(self.spe_cdf)
        self._area = self.pulse_dt * (h.sum() - 0.5 * (h[0] + h[-1]))
        self._area2 = self.pulse_dt * (h[:-1] ** 2 + h[:-1] * h[1:] + h[1:] ** 2).sum() / 3
        self._a1 = float((0.5 * (self.spe_x[:-1] + self.spe_x[1:]) * dc).sum())
        self._a2 = float(((self.spe_x[:-1] ** 2 + self.spe_x[:-1] * self.spe_x[1:] + self.spe_x[1:] ** 2) / 3 * dc).sum())
        self._length = (h.sum() * self.pulse_dt) ** 2 / (np.dot(h, h) * self.pulse_dt) / SAMPLE_NS       # correlation length, in samples
        self.patch_of_pixel = np.ascontiguousarray(sst1m.patch_of_pixel(), dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.new_pattern()

    def new_pattern(self):
        """Draw a new pattern: the rate of every pixel from another real file of this NSB level (``self.pattern_file`` names it) and new
        pedestals; the gain map stays. :meth:`event` never changes the pattern; call this every ``PATTERN_EVENTS`` events to mix the real
        patterns in a stream."""
        i = int(self.rng.integers(len(self.rate_patterns)))
        self.pattern_file = self.pattern_files[i]
        self.pixel_rate = self.rate * self.rate_patterns[i]
        self.pixel_amplitude = self.fadc_amplitude * self.gain_map
        self.pedestal = self.rng.normal(FADC_PEDESTAL, FADC_VAR_PEDESTAL, sst1m.N_PIXELS)
        signal = self.pixel_rate * self.pixel_amplitude ** 2 * self._a2 * self._area2
        self.level = self.pedestal + self.pixel_rate * self.pixel_amplitude * self._a1 * self._area
        self.baseline_std = np.sqrt((signal * self._length + FADC_NOISE ** 2) / N_BASELINE)

    def _generate(self, n, mode):
        """``mode``: "patches", "pixels" or "r0". The same random numbers in the same order for the three: they give the same events."""
        seeds = np.empty(n, np.uint32)
        z = np.empty((n, sst1m.N_PIXELS))
        for e in range(n):                              # per event: its seed, then its baseline noise (so events(n) is n times event())
            seeds[e] = self.rng.integers(2 ** 32, dtype=np.uint32)
            z[e] = self.rng.standard_normal(sst1m.N_PIXELS)
        adc = np.empty((n, sst1m.N_PIXELS, self.n_samples), np.uint16)
        # The DigiCam baseline in 1/16 ADC, as the camera stores it; the trigger subtracts its integer part, baseline // 16 (16 x is exact in
        # floating point, so floor(floor(16 x) / 16) = floor(x)).
        baseline = np.floor(16.0 * (self.level[None, :] + self.baseline_std[None, :] * z)).astype(np.int32)
        pixels, patches = mode == "pixels", mode == "patches"
        out_pixels = np.empty((n if pixels else 0, sst1m.N_PIXELS, self.n_samples), np.int32)
        out_patches = np.empty((n if patches else 0, sst1m.N_PATCHES, self.n_samples), np.int16)
        before = numba.get_num_threads()
        numba.set_num_threads(self.threads)
        try:
            _events_threads(seeds, self.n_samples, self.pixel_rate, self.pixel_amplitude, FADC_NOISE, self.pedestal, self.pulse_dt, self.pulse,
                            self.spe_x, self.spe_cdf, adc)
            if mode != "r0":
                _subtract(adc, baseline // 16, self.patch_of_pixel, out_pixels, out_patches)
        finally:
            numba.set_num_threads(before)               # the caller's own numba code keeps its number of threads
        return {"patches": out_patches, "pixels": out_pixels, "r0": (adc, baseline)}[mode]

    def event(self):
        """Signed patch sums ``(432, n_samples)`` int16 of one noise event."""
        return self._generate(1, "patches")[0]

    def events(self, n):
        """Signed patch sums ``(n, 432, n_samples)`` int16 of ``n`` noise events with the current pattern: the same as ``n`` calls of :meth:`event`."""
        return self._generate(n, "patches")

    def pixel_events(self, n):
        """``(n, 1296, n_samples)`` int32: the pixels of ``n`` events, raw ADC minus the integer part of the DigiCam baseline (before the patch
        sum). They are the next events of the stream, as :meth:`events` would give them."""
        return self._generate(n, "pixels")

    def r0_events(self, n):
        """The raw r0 of ``n`` events, as a real r0 file holds them: ``(adc, baseline)``.

        * ``adc`` ``(n, 1296, n_samples)`` uint16: the raw ADC of every pixel, pedestal (181 ADC on average, a spread of 20.6 between pixels) and
          mean NSB level included;
        * ``baseline`` ``(n, 1296)`` int32: the DigiCam baseline of each pixel in each event, in 1/16 ADC (the unit of the camera).

        What the trigger sees is ``adc - baseline // 16`` (what :meth:`pixel_events` gives), then the patch sums (:meth:`events`). These are the
        next events of the stream: the same ones as :meth:`events` or :meth:`pixel_events` would give.

        Use with caution BEFORE the baseline subtraction: the real signal has a slow component (slower than 4 us, 0.2-0.3 % of the variance)
        that the baseline follows and removes, and it is not generated. Here the level of a pixel is the same in every event of a pattern, and
        the baseline is drawn independently of the window (its noise is that of a mean of 1024 samples)."""
        return self._generate(n, "r0")
