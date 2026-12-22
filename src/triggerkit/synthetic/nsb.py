"""Synthetic night-sky background for the SST-1M trigger, with the recipe and the numbers of the sim_telarray configuration (no sim_telarray run).

For each of the 1296 pixels (``sim_signal.c``, REVISED_NSB_HANDLING, and ``SST1M_showers_NSBmed4_flat.cfg``):

* photoelectrons: Poisson, RATE = 0.120 p.e./ns x the pixel's relative efficiency (Gaussian, QE_VARIATION 3 %), times uniform;
* each adds amplitude x FADC_AMPLITUDE (6.57 ADC) x the pixel's relative gain (GAIN_VARIATION 1.6 %) x pulse(t - t_pe), amplitude drawn from the
  single-p.e. table (mean 1, with its cross-talk peak), pulse = ``pulse_out_tel2.txt`` (peak 1);
* the FADC is DC coupled and the pedestal the trigger subtracts contains the mean NSB level: the mean of the p.e. signal is removed;
* electronic noise: Gaussian, FADC_NOISE 1.2 ADC per sample; then the sample is truncated to an integer;
* a constant per pixel in [0, 1) + a small Gaussian (OFFSET_EXTRA; the fractional part of the pedestal: on the simulated NSB the mean signed patch
  sum is 1.51 with a spread of 0.67 between patches).

Then the FADC: the 3 pixels of each patch are summed. The output is the SIGNED patch sums ``(432, 82)`` int16 before the clip to [0, 255]: add a
shower signal (:mod:`triggerkit.synthetic.gammas`, ``protons``, ``muons``), round and clip to get an ``r0alpha``. The showers have the voltage drop of
a 300 MHz sky, the level of this configuration: with another ``rate`` give them ``event(nsb_mhz=...)``.

The efficiency, gain and constant of the pixels are a PATTERN: sim_telarray draws them once per run. Call :meth:`NsbGenerator.new_pattern` every
PATTERN_EVENTS events (2000, the trainings of 2026-12) to get many runs in one stream; :meth:`NsbGenerator.event` alone never changes it.

Algorithm (numba): each photoelectron adds its pulse straight to the samples it reaches. The time of a p.e. is rounded to 0.1 ns (the step of the pulse
file); its amplitude and the electronic noise are read from tables of 65 536 equally probable values (the noise then stops at +-4.2 sigma = +-5 ADC),
with a fast random generator (splitmix64). About 2 ms per event per core.

Validation (2026-12-03, against the simulated trigger-less NSB of ``dataset_hdf5_v1``, 20 000 events each, this algorithm / simulation): signed
patch sums sd 14.310 / 14.317, mean 1.491 / 1.509, skewness 0.488 and kurtosis 3.331 in both, autocorrelation 0.879 / 0.638 / 0.367 against
0.879 / 0.637 / 0.366 at lags 1-3; thresholds at 50 kHz patch7 222 / 221, TDSCAN register 1028 / 1032. The hex CNN of the full camera trained on
synthetic gammas on synthetic NSB (with the NSB as the noise class) reaches, on the SIMULATED test set, 1.094 +- 0.002 % at 50 kHz against
1.099 +- 0.002 % trained on the simulation (4 seeds each, the numpy version of the same recipe), and 1.102 % with this algorithm in an infinite
training stream (one seed).

Not modelled: nothing else is in the configuration (NSB_GAIN_DROP_SCALE 0: no voltage drop; no afterpulse table beyond the single-p.e. table).

OTHER NSB LEVELS (``NsbGenerator(rate=...)``). By default the generator is the sim_telarray configuration above: 0.120 p.e./ns at the nominal
amplitude 6.57 ADC. ``rate`` sets another level, in p.e./ns per pixel in the sim_telarray convention, and the amplitude then follows the gain of
the REAL camera at that rate (the voltage drop): ``FADC_AMPLITUDE x gain_at_rate(rate)``, with ``gain_at_rate(r) = GAIN_LAW_G0 / (1 + GAIN_LAW_K x
r)``, G0 = 1.026, K = 0.384 ns. The law was fitted (2026-12-10) on 16 windows of real SST1M2 (tel 22) pedestal events, Sep-Nov 2026, from 0.062 to
2.2 p.e./ns: in each window the rate and the gain were fitted on the per-pixel variance and skewness of the real signal. sst1mpipe's
``gain_drop_th`` (85 fF x 2.4 kOhm) has K = 0.204 ns: the measured gain falls about twice as fast.
Validation (same 16 windows, leave-one-out: each window against the law fitted on the 15 others, one rate for all pixels, the pixel draws of the
recipe): thresholds at 50 kHz within +-3 % of the real ones from 0.22 to 1.4 p.e./ns, except one window at 1.17 p.e./ns (patch7 +7.6 %, TDSCAN +3.4 %;
the law is 5 % above the gain of that window); at 2.2 p.e./ns patch7 -2.0 %, TDSCAN -3.7 %. Known gap: BELOW ~0.2 p.e./ns the TDSCAN threshold is 4-6
% LOWER than the real one (patch7 within 3 %); part of it is the non-uniformity of the real camera (stars, pixel differences: with the measured
per-pixel rates the gap is 2-4 %). Outside 0.06-2.2 p.e./ns the law is extrapolated. For the NSB of the real camera prefer
:class:`triggerkit.synthetic.nsb_real.RealNsbGenerator` (2026-12-14): it has the pixel patterns, the pulse tail and the baseline subtraction of the
real camera, and closes most of this gap. The rate convention: the p.e. rate of sim_telarray, below the NSB that sst1mpipe gives for the same real
data (not understood yet): about 2.7 times in the 16 windows of this law; in the table of ``RealNsbGenerator``, another fit, 2.3 to 2.5 times up to
1000 MHz and 1.8 at 1958 MHz. Quote which one you use.
"""
import os

import numpy as np
from numba import njit
from scipy.stats import norm

from triggerkit.camera import sst1m, true_signal

RATE = 0.120                 # p.e. per ns and per pixel
FADC_AMPLITUDE = 6.57        # ADC at the pulse peak for an amplitude of 1
FADC_NOISE = 1.2             # ADC, per sample
QE_VARIATION, GAIN_VARIATION = 0.03, 0.016
OFFSET_EXTRA = 0.25          # ADC, Gaussian spread of the per-pixel constant on top of the uniform [0, 1)
N_SAMPLES, SAMPLE_NS = 82, 4.0
PATTERN_EVENTS = 2000
GAIN_LAW_G0, GAIN_LAW_K = 1.026, 0.384     # gain of the real camera against the NSB rate (p.e./ns): G0 / (1 + K x rate), K in ns (2026-12-10)
SPE_FILE = os.path.join(true_signal.DATA, "SST-1M_Borel_SPE_TEL2_NSB300.0.dat")
PULSE_FILE = os.path.join(true_signal.DATA, "pulse_out_tel2.txt")
PULSE_CUT = 1e-4            # the pulse is kept on the samples where it exceeds this fraction of its peak
TABLE = 65536               # the single-p.e. amplitude and the electronic noise are tabulated at this many equally probable values (16 random bits each)


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)


@njit(inline="always")
def _draw(state):
    """The next 64 random bits (splitmix64); ``state`` is a uint64 array of one element."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def gain_at_rate(rate):
    """Gain of the real SST1M2 camera at an NSB of ``rate`` p.e./ns per pixel (sim_telarray convention), relative to FADC_AMPLITUDE: the voltage
    drop law measured on real pedestal events (module docstring, OTHER NSB LEVELS)."""
    return GAIN_LAW_G0 / (1.0 + GAIN_LAW_K * rate)


@njit(cache=True)
def _event(state, rate, fadc_amplitude, qe, gain, offset, mean_signal, phases, first_lag, pulse_dt, pulse_full, spe_table, noise_table, patch_of_pixel, out):
    """One noise event into ``out`` (432, 82) int16: the signed patch sums.

    ``phases[ph, j]``: the pulse at ``ph x pulse_dt + (first_lag + j) x 4 ns`` after the time of the p.e. (one row per 0.1 ns, the step of the pulse
    file). ``spe_table`` / ``noise_table``: 65 536 equally probable values of the single-p.e. amplitude / of the electronic noise: one random 16-bit
    index draws one value. ``pulse_full`` ns: the length of the whole pulse file (p.e. are drawn from that long before the window)."""
    n_pixels, n_samples = len(qe), out.shape[1]
    n_phases, n_lags = phases.shape[0], phases.shape[1]
    duration = pulse_full + n_samples * SAMPLE_NS
    to_unit = 1.0 / 281474976710656.0                                       # 2^-48
    mask = np.uint64(0xFFFF)
    out[:, :] = 0
    trace = np.zeros(n_samples)
    for pixel in range(n_pixels):
        trace[:] = 0.0
        n = np.random.poisson(rate * qe[pixel] * duration)
        scale = fadc_amplitude * gain[pixel]
        for _ in range(n):
            z = _draw(state)                                                # 48 bits for the time, 16 for the amplitude
            t = np.float64(z >> np.uint64(16)) * to_unit * duration - pulse_full       # ns, 0 = the first sample of the window
            k0 = int(np.ceil(t / SAMPLE_NS))                                # the first sample at or after the p.e.
            ph = int((k0 * SAMPLE_NS - t) / pulse_dt + 0.5)
            if ph >= n_phases:
                ph = n_phases - 1
            first = k0 + first_lag
            lo, hi = max(first, 0), min(first + n_lags, n_samples)
            if hi <= lo:
                continue
            amplitude = spe_table[np.int64(z & mask)] * scale
            row = phases[ph]
            for k in range(lo, hi):
                trace[k] += amplitude * row[k - first]
        patch = patch_of_pixel[pixel]
        shift = offset[pixel] - mean_signal[pixel]
        z = np.uint64(0)
        for k in range(n_samples):
            if k % 4 == 0:
                z = _draw(state)                                            # 4 noise values per draw
            noise = noise_table[np.int64((z >> np.uint64(16 * (k % 4))) & mask)]
            out[patch, k] += int(np.floor(trace[k] + noise + shift))


class NsbGenerator:
    """Synthetic NSB events (see the module docstring). ``seed``: anything ``numpy.random.default_rng`` takes; it seeds the pixel patterns and,
    through them, numba's generator (Poisson counts) and the splitmix64 state (times, amplitudes, noise). numba's generator is global to the
    process: two generators in one process share it, so give each worker process its own generator.

    ``rate``: None (default) for the sim_telarray configuration (RATE = 0.120 p.e./ns, amplitude FADC_AMPLITUDE, no voltage drop); otherwise the NSB
    in p.e./ns per pixel (sim_telarray convention), with the amplitude FADC_AMPLITUDE x :func:`gain_at_rate` of the real camera (module docstring,
    OTHER NSB LEVELS: validated range and known gap below ~0.2 p.e./ns). ``self.rate`` and ``self.fadc_amplitude`` hold what is used."""

    def __init__(self, seed=None, rate=None):
        if rate is not None and not rate > 0:
            raise ValueError(f"rate must be > 0 p.e./ns, got {rate!r}")
        self.rate = RATE if rate is None else float(rate)
        self.fadc_amplitude = FADC_AMPLITUDE if rate is None else FADC_AMPLITUDE * gain_at_rate(self.rate)
        self.rng = np.random.default_rng(seed)                               # the per-pixel constants
        _seed_numba(int(self.rng.integers(2 ** 31)))                         # numba's generator: the Poisson number of p.e. of each pixel
        self.state = np.array([self.rng.integers(1, 2 ** 63)], dtype=np.uint64)          # splitmix64: the times, amplitudes and electronic noise
        t, a = np.loadtxt(PULSE_FILE, comments="#")[:, :2].T
        self.pulse_dt, self.pulse_full = float(t[1] - t[0]), float(t[-1])
        self.pulse_area_ns = float(np.trapezoid(a, t))
        per_sample = int(round(SAMPLE_NS / self.pulse_dt))                   # 40 points of the pulse file per sample
        lags = np.arange(int(np.ceil(len(a) / per_sample)) + 1)
        index = np.arange(per_sample + 1)[:, None] + lags[None, :] * per_sample          # the pulse at ph x dt + lag x 4 ns
        full = np.where(index < len(a), a[np.minimum(index, len(a) - 1)], 0.0)
        used = np.flatnonzero(np.abs(full).max(axis=0) > PULSE_CUT * a.max())            # the lags where the pulse is not negligible
        self.first_lag = int(used[0])
        self.phases = np.ascontiguousarray(full[:, used[0]:used[-1] + 1])
        x, c = true_signal.load_spe(SPE_FILE)
        quantiles = (np.arange(TABLE) + 0.5) / TABLE
        self.spe_table = np.ascontiguousarray(np.interp(quantiles, c, x))
        self.noise_table = np.ascontiguousarray(FADC_NOISE * norm.ppf(quantiles))        # reaches +-4.2 sigma
        self.patch_of_pixel = np.ascontiguousarray(sst1m.patch_of_pixel(), dtype=np.int64)
        self.out = np.zeros((sst1m.N_PATCHES, N_SAMPLES), np.int16)
        self.new_pattern()

    def new_pattern(self):
        """Draw a new efficiency, gain and pedestal constant for every pixel (a new sim_telarray run).

        sim_telarray draws these three numbers once per run, so every event of one run shares them: they set, among others, the mean of each patch
        (spread 0.67 ADC between patches). :meth:`event` never changes them; call this every ``PATTERN_EVENTS`` events to mix runs in a stream as a
        production does. It does not restart the random stream."""
        rng = self.rng
        self.qe = np.clip(rng.normal(1.0, QE_VARIATION, sst1m.N_PIXELS), 0.5, None)
        self.gain = rng.normal(1.0, GAIN_VARIATION, sst1m.N_PIXELS)
        self.offset = rng.uniform(0.0, 1.0, sst1m.N_PIXELS) + rng.normal(0.0, OFFSET_EXTRA, sst1m.N_PIXELS) + 0.5   # + 0.5: the truncation removes 0.5 on average
        self.mean_signal = self.rate * self.qe * self.gain * self.fadc_amplitude * self.pulse_area_ns

    def event(self):
        """Signed patch sums ``(432, 82)`` int16 of one noise event (a new array)."""
        _event(self.state, self.rate, self.fadc_amplitude, self.qe, self.gain, self.offset, self.mean_signal, self.phases, self.first_lag,
               self.pulse_dt, self.pulse_full, self.spe_table, self.noise_table, self.patch_of_pixel, self.out)
        return self.out.copy()
