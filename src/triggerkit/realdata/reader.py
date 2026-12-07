"""Reading of the files of an acquisition: one pass over each ``SST1M<n>_<date>_<run>.fits.fz`` -> a small ``.npz`` (the cache), the slow control, the camera log and the NSB.

The events are read through :mod:`.source` (sst1mpipe). The scores are sst1mpipe's patch7 and TDSCAN (:func:`triggerkit.tools.stages_table.beta` and ``gamma``) on the traces
recorded by the FPGA, which give the same decisions as the FPGA (checked on the October 2026 acquisitions). The NSB is sst1mpipe's model (:func:`nsb_from_variance`).
"""
import glob
import os
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from triggerkit.FileIO import layout
from triggerkit.realdata import source
from triggerkit.tools.stages_table import beta, gamma

CACHE_VERSION = 6           # 6: read through sst1mpipe (swapped modules moved back)
LAG = 2                      # the TDSCAN output of the FPGA at sample t is our score at t - 2
FIRST, LAST = 4, 46          # the output samples that count for a pedestal window (42 samples = 168 ns)
NSB_CHUNK = 100              # pedestal events averaged for one NSB point
PROFILE_SAMPLES = 50         # samples of the recorded trigger window
PROFILES = ("p7_prof", "td_prof", "p7_pidx", "td_pidx")   # per event, the largest score over the patches at each sample (patch7 sums, TDSCAN register units, not trimmed by LAG) and the patch that holds it: what the flag check and the trigger profile need
COLUMNS = ("event_type", "clock_s", "p7_fpga", "td_fpga", "p7_max", "p7_patch", "p7_sample", "td_max", "td_patch", "td_sample", "p7_win", "td_win", "trace_sum", "p7_maxB", "td_maxB")


def list_files(inputs):
    """Sorted ``.fits.fz`` paths from files and/or folders."""
    paths = []
    for item in ([inputs] if isinstance(inputs, str) else inputs):
        if not os.path.exists(item):
            raise FileNotFoundError(f"{item} does not exist")
        paths += sorted(glob.glob(os.path.join(item, "*.fits.fz"))) if os.path.isdir(item) else [item]
    paths = sorted(set(paths), key=lambda p: os.path.basename(p))
    if not paths:
        raise FileNotFoundError(f"no .fits.fz file in {inputs}")
    for p in paths:
        if not p.endswith(".fits.fz") or source.file_name_info(p) is None:
            raise ValueError(f"{p}: not a SST1M<n>_<date>_<run>.fits.fz file name")
    return paths


def file_info(path):
    """``(camera number, date YYYYMMDD, run)`` of a file name (:func:`.source.file_name_info`): SST1M2 is telescope 22, its logs are DigicamSlowControl2 and DIGICAM2."""
    tel_id, date, run = source.file_name_info(path)
    return tel_id - 20, date, run


def cache_path(path, cache_dir):
    return os.path.join(cache_dir, os.path.basename(path).replace(".fits.fz", ".npz"))


def process_file(args):
    """One pass over a file. Writes ``<cache_dir>/<file>.npz`` unless it exists (same CACHE_VERSION). Returns ``(path, number of events or 'cached')``.

    Per event: type, camera clock, the two FPGA decisions, the largest patch7 sum and TDSCAN score (register units, TDSCAN trimmed by LAG at the end) with their patch and sample, the largest
    score over the pedestal-window samples (``*_win``), the sum of the traces. ``*_maxB``: the same largest scores from chain B (the raw pixels -> our FADC -> the trigger), to compare with the recorded traces (chain A); ``offset_sum`` / ``offset_n``: per patch, the sum and the number of samples of (recorded - our FADC) where both are strictly between 0 and 255. Per ``NSB_CHUNK`` pedestal events: the mean pixel variance (the NSB is estimated from it, see ``nsb_from_variance``).
    """
    path, cache_dir = args
    out = cache_path(path, cache_dir)
    if os.path.exists(out):
        with np.load(out) as z:
            if "version" in z.files and int(z["version"]) == CACHE_VERSION:
                return path, "cached"
    import warnings

    from astropy.io import fits
    warnings.filterwarnings("ignore")
    cols = {k: [] for k in COLUMNS + PROFILES}
    variance, v_clock, chunk_var, chunk_clock = [], [], [], []
    tel_id = None
    offset_sum, offset_n = np.zeros(432), np.zeros(432)
    for ev, r0 in source.events(path):
        if tel_id is None:
            tel_id = int(ev.telescopeID)
        alpha = source.recorded_traces(r0)
        clock = ev.local_time_sec + ev.local_time_nanosec * 1e-9
        etype = source.event_type(ev)
        cols["event_type"].append(etype); cols["clock_s"].append(clock)
        cols["p7_fpga"].append(source.fired(r0.trigger_output_patch7)); cols["td_fpga"].append(source.fired(r0.trigger_output_muon))
        mine = source.emulated_traces(r0).astype(np.int64)
        both = (alpha > 0) & (alpha < 255) & (mine > 0) & (mine < 255)
        offset_sum += np.where(both, alpha.astype(np.int64) - mine, 0).sum(axis=1); offset_n += both.sum(axis=1)
        p7 = beta(alpha)
        td = gamma(alpha).astype(np.int32)
        for tag, full, lag in (("p7", p7, 0), ("td", td, LAG)):
            score = full[:, :full.shape[1] - lag]
            k = int(np.argmax(score))
            cols[tag + "_max"].append(int(score.flat[k])); cols[tag + "_patch"].append(k // score.shape[1]); cols[tag + "_sample"].append(k % score.shape[1])
            cols[tag + "_win"].append(int(full[:, FIRST - lag:LAST - lag].max()))
        cols["p7_maxB"].append(int(beta(mine).max()))
        cols["td_maxB"].append(int(gamma(mine).astype(np.int32)[:, :mine.shape[1] - LAG].max()))
        for tag, full in (("p7", p7), ("td", td)):
            prof = np.full(PROFILE_SAMPLES, np.iinfo(np.int16).min, np.int16)
            n_s = min(full.shape[1], PROFILE_SAMPLES)
            prof[:n_s] = full.max(axis=0)[:n_s]
            cols[tag + "_prof"].append(prof)
            pidx = np.zeros(PROFILE_SAMPLES, np.int16)
            pidx[:n_s] = full.argmax(axis=0)[:n_s]
            cols[tag + "_pidx"].append(pidx)
        cols["trace_sum"].append(int(np.asarray(alpha, dtype=np.int64).sum()))
        if layout.is_pedestal(etype):
            s = r0.waveform[0].astype(float)
            variance.append(s.var(axis=1).astype(np.float32)); v_clock.append(clock)
            if len(variance) == NSB_CHUNK:
                chunk_var.append(np.mean(variance, axis=0)); chunk_clock.append(np.median(v_clock)); variance, v_clock = [], []
    if len(variance) >= NSB_CHUNK // 2:
        chunk_var.append(np.mean(variance, axis=0)); chunk_clock.append(np.median(v_clock))
    date = str(fits.getheader(path, "Events")["DATE"])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", version=CACHE_VERSION, tel_id=tel_id, date=date, nsb_var=np.array(chunk_var, dtype=np.float32).reshape(-1, 1296),
                        nsb_clock=np.array(chunk_clock), offset_sum=offset_sum, offset_n=offset_n, **{k: np.array(v) for k, v in cols.items()})
    os.replace(out + ".tmp.npz", out)
    return path, len(cols["event_type"])


def process_all(paths, cache_dir, jobs=6, progress=print):
    """The cache of every file (parallel over files). Returns the cache paths in the order of ``paths``."""
    jobs = max(1, min(jobs, len(paths)))
    with Pool(jobs) as pool:
        for path, n in pool.imap_unordered(process_file, [(p, cache_dir) for p in paths]):
            progress(f"{os.path.basename(path)}: {n}")
    return [cache_path(p, cache_dir) for p in paths]


# ---------------------------------------------------------------- slow control and camera log
def find_aux(folder, camera, date):
    """``(slow control file, camera log file)`` of the camera and day in ``folder`` (None for a missing one)."""
    found = []
    for pattern in (f"DigicamSlowControl{camera}_{date}_*.fits", f"DIGICAM{camera}_{date}_*.fits"):
        hits = sorted(glob.glob(os.path.join(folder, pattern)))
        found.append(hits[0] if hits else None)
    return tuple(found)


def read_slow_control(path):
    """``(t, thr7, thr_td)``: time (s since 2000-01-01 UTC) of each slow-control row and the two thresholds set on the camera (triggerParameters 5 and 7, register units)."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        data = h[1].data
        t = np.asarray(data["TIME"], float) * 86400.0
        parameters = np.asarray(data["triggerParameters"])
    return t, parameters[:, 5].astype(int), parameters[:, 7].astype(int)


def read_camera_log(path):
    """``(t, queue, sent)``: time (s since 2000-01-01 UTC) and the camera counters ``rate_trgq_nputs`` (triggers put in the queue) and ``rate_daq_nsendobjs`` (events sent by the DAQ), in Hz."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        data = h[1].data
        return np.asarray(data["TIME"], float) * 86400.0, np.asarray(data["rate_trgq_nputs"], float), np.asarray(data["rate_daq_nsendobjs"], float)


def file_start(date_string):
    """Seconds since 2000-01-01 UTC of a file header ``DATE``."""
    from astropy.time import Time
    return float((Time(date_string, scale="utc") - Time("2000-01-01T00:00:00", scale="utc")).to("s").value)


def nsb_from_variance(variance, tel_id):
    """NSB in MHz, camera mean, from the mean pixel variance (1296,) of pedestal events (ADC²): sst1mpipe's ``SiPMVoltageDropModel.nsb_rate`` (``nsb_tools.default_model()``:
    baseline-shift spline of the telescope, gain drop, pulse integral; extrapolated outside the variance range of its spline)."""
    return float(np.mean(_nsb_model().nsb_rate(tel_id, np.asarray(variance, dtype=float)).to_value("MHz")))


@lru_cache(maxsize=None)
def _nsb_model():
    """sst1mpipe's NSB model (built once per process: it reads the subarray file)."""
    from sst1mpipe.utils.nsb_tools import default_model
    return default_model()


# ---------------------------------------------------------------- the traces around the first crossing of chosen events
WINDOW = (-10, 15)           # samples around the first crossing kept for the traces (FPGA time = input time: the TDSCAN output is causal)


def extract_file(args):
    """``(path, picks)``: ``picks`` = ``{event index: (algorithm 'p7' or 'td', threshold, emulated sample of the first crossing)}``. Reads the file once and, for each picked event, takes the triggering patch
    (the one with the largest score at that sample), its traces over :data:`WINDOW` samples around the first crossing (FPGA time: the TDSCAN output at t is the score of the emulated sample t - LAG),
    those of its brightest neighbour (largest sum over the window), the mean of its neighbours and of all the patches, the share of the centre patch in the score, and the number of patches above the
    threshold at that sample. Returns ``{index: dict}``."""
    path, picks = args
    from sst1mpipe.trigger.emulator import score_quantizer
    from triggerkit.camera import sst1m
    clusters = sst1m.patch7_clusters()
    tdscan = sst1m.tdscan_emulator()
    out = {}
    n_win = WINDOW[1] - WINDOW[0]
    with source.open_file(path) as f:
        for i, ev in enumerate(f.Events):
            if i not in picks:
                continue
            algo, thr, m = picks[i]
            alpha = source.recorded_traces(source.to_r0(ev)).astype(float)
            if algo == "p7":
                score = beta(alpha).astype(float)
                s0 = m
                patch = int(np.argmax(score[:, m]))
                centre = alpha[patch, m] / score[patch, m] if score[patch, m] else np.nan
            else:
                code, soft = score_quantizer(alpha, tdscan.edges), tdscan.scores(alpha)
                score = soft * sst1m.SCORE_UNIT
                s0 = m + LAG
                patch = int(np.argmax(score[:, m]))
                eps_t = tdscan.eps_t
                part = sum(tdscan.weights[tap, 0] * code[patch, m + tap - eps_t] for tap in range(len(tdscan.weights)) if 0 <= m + tap - eps_t < code.shape[1])
                centre = part / soft[patch, m] if soft[patch, m] else np.nan
            idx = np.arange(s0 + WINDOW[0], s0 + WINDOW[1])
            valid = (idx >= 0) & (idx < alpha.shape[1])
            window = lambda trace: np.where(valid, trace[np.clip(idx, 0, alpha.shape[1] - 1)], np.nan)
            nbs = clusters[patch][1:]
            traces = np.array([window(alpha[nb]) for nb in nbs]) if nbs else np.full((1, n_win), np.nan)
            best = int(np.nanargmax(np.nansum(traces, axis=1))) if np.isfinite(traces).any() else 0
            out[i] = dict(trig=window(alpha[patch]).astype(np.float32), nb_best=traces[best].astype(np.float32), nb_mean=np.nanmean(traces, axis=0).astype(np.float32),
                          all_mean=window(alpha.mean(axis=0)).astype(np.float32), centre=float(centre), n_above=int((score[:, m] > thr).sum()), patch=patch)
    return path, out


def extract_all(paths, picks_by_file, jobs=6, progress=print):
    """:func:`extract_file` over the files that have picks (parallel). ``picks_by_file`` = ``{file index: picks}``. Returns ``{file index: {event index: dict}}``."""
    order = sorted(picks_by_file)
    jobs = max(1, min(jobs, len(order)))
    result = {}
    with Pool(jobs) as pool:
        for k, (path, out) in zip(order, pool.imap(extract_file, [(paths[k], picks_by_file[k]) for k in order])):
            result[k] = out
            progress(f"{os.path.basename(path)}: {len(out)} events")
    return result


def example_event(path, skip=3):
    """``(recorded, mine)``, both (432, T): the traces the FPGA recorded and our FADC of the raw pixels, for the first non-pedestal event after the first ``skip``."""
    with source.open_file(path) as f:
        for k, ev in enumerate(f.Events):
            if k < skip or layout.is_pedestal(source.event_type(ev)):
                continue
            r0 = source.to_r0(ev)
            return source.recorded_traces(r0).astype(int), source.emulated_traces(r0).astype(int)
    raise RuntimeError(f"{path}: no non-pedestal event")
