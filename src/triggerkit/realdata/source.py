"""The reading of the real SST-1M files (``SST1M<n>_<date>_<run>.fits.fz``), the one place of triggerkit that opens them, through sst1mpipe.

A file is opened with ``protozfits.File`` (the reader of sst1mpipe itself, and the only one that reads an event by its position, which the random draw of
``triggerkit-merge`` needs: ``SST1MEventSource`` only iterates) and each camera event is decoded by sst1mpipe's ``fill_r0_event``
(``sst1mpipe.io.sst1m_event_source``), the same function as ``SST1MEventSource``. :func:`to_r0` gives its R0 container:

* ``waveform`` (1, 1296, T) the raw pixels in pixel id order, ``pedestal`` (1296,) the DigiCam baseline / 16 (negatives raised to 0, not floored),
  ``pixel_flags`` (1296,) bool (False: no data);
* ``trigger_input_traces`` (432, T) uint8, the FADC output recorded by the FPGA, in patch_sw_id order (the sector order of each telescope:
  ``sst1mpipe.constants.TRIGGER_SECTOR_ORDER``), None if the camera did not send them;
* ``trigger_output_patch7``, ``trigger_output_muon`` (the TDSCAN, in the muon slot) (432, T) bool, None if not sent;
* ``event_type`` (``CameraEventType``, ``UNKNOWN`` for an empty or unknown value: use :func:`event_type`), ``camera_event_number``.

The modules wired to each other's place in some periods are moved back, for the pixels and the trigger traces: the list is sst1mpipe's
(``SST1MEventSource.swapped_modules`` of ``sst1mpipe/resources/config/sst1mpipe_data_config.json``, :func:`swapped_modules`). ``SST1MEventSource`` alone does NOT
apply it (its default is an empty list).

The numbers that are not physics are read from the camera event itself (:func:`event_type`, ``eventNumber``, ``arrayEvtNum``, ``local_time_sec`` /
``local_time_nanosec``, ``run_id``, ``telescopeID``): sst1mpipe turns the time into an astropy ``Time`` and the run into date + run of the file name.
"""
import json
from functools import lru_cache
from importlib.resources import files

import numpy as np

DATA_CONFIG = "config/sst1mpipe_data_config.json"


@lru_cache(maxsize=None)
def swapped_modules():
    """The wrongly connected modules of sst1mpipe's data configuration: ``[{"tel_id", "start", "stop" (UTC), "modules": [m1, m2]}, ...]``."""
    with files("sst1mpipe.resources").joinpath(DATA_CONFIG).open() as f:
        return tuple(json.load(f)["SST1MEventSource"]["swapped_modules"])


@lru_cache(maxsize=None)
def _pixel_swaps():
    from sst1mpipe.io.sst1m_event_source import parse_swapped_modules
    return parse_swapped_modules(list(swapped_modules()))


def _pixel_order(tel_id, pixel_ids, time):
    from sst1mpipe.io.sst1m_event_source import pixel_order
    return pixel_order(_pixel_swaps(), tel_id, pixel_ids, time)


def open_file(path):
    """The ``protozfits.File`` of a real file (a context manager; ``.Events`` iterates over the camera events and ``.Events[i]`` reads the event at position i)."""
    from protozfits import File
    return File(str(path))


#: values per sample of the trigger fields of a camera event: 3 sectors x 192 channels (inputs), 3 sectors x 18 bytes of packed bits (outputs)
TRIGGER_FIELD_SIZES = {"trigger_input_traces": 3 * 192, "trigger_output_patch7": 3 * 18, "trigger_output_patch19": 3 * 18, "trigger_output_muon": 3 * 18}


def _decodable(camera_event):
    """The camera event with the fields ``fill_r0_event`` would refuse replaced, so that one odd event does not stop a whole file:

    * an empty ``event_type`` (None) or one with a bit that is not a ``CameraEventType`` member: 0 (``r0.event_type`` is then ``UNKNOWN``; the true value
      stays in the camera event, read it with :func:`event_type`);
    * a trigger field whose size is not a multiple of :data:`TRIGGER_FIELD_SIZES`: None (``r0`` then has None, as for a field the camera did not send:
      :func:`fired` is False, :func:`recorded_traces` raises).

    The same event (not a copy) when nothing needs to change."""
    from sst1mpipe.io.containers import CameraEventType
    changes = {}
    try:
        CameraEventType(camera_event.event_type)
    except (TypeError, ValueError):
        changes["event_type"] = 0
    for name, size in TRIGGER_FIELD_SIZES.items():
        value = getattr(camera_event, name)
        if value is not None and np.size(value) % size:
            changes[name] = None
    return camera_event._replace(**changes) if changes else camera_event


def to_r0(camera_event):
    """The R0 container (``SST1MR0CameraContainer``) of one camera event, filled by sst1mpipe's ``fill_r0_event`` with the swapped modules of :func:`swapped_modules`.
    An empty or unknown ``event_type`` and malformed trigger fields are not decoded (see :func:`_decodable`), ``fill_r0_event`` would raise on them. Before
    sst1mpipe, triggerkit kept the event type as an int (-1 for empty) and the night report counted a malformed output as not fired; the converter wrote
    "fired" for any non-zero byte of it."""
    from sst1mpipe.io.containers import SST1MArrayEventContainer
    from sst1mpipe.io.sst1m_event_source import fill_r0_event
    event = SST1MArrayEventContainer()
    tel_id = fill_r0_event(event, _decodable(camera_event), _pixel_order)
    return event.r0.tel[tel_id]


def events(path):
    """``(camera_event, r0)`` for every event of a real file, in file order."""
    with open_file(path) as f:
        for camera_event in f.Events:
            yield camera_event, to_r0(camera_event)


def event_type(camera_event):
    """The camera trigger bit mask of an event as an int, -1 for an empty field (not a pedestal event, see :func:`triggerkit.FileIO.layout.is_pedestal`)."""
    return -1 if camera_event.event_type is None else int(camera_event.event_type)


def fired(trigger_output):
    """True if an FPGA trigger output of an event (``r0.trigger_output_*``, (432, T) bool or None) has at least one 1."""
    return trigger_output is not None and bool(np.any(trigger_output))


def recorded_traces(r0):
    """(432, T) uint8, the FADC output recorded by the FPGA, patch_sw_id order. ``ValueError`` for an event without them (a file from before the FPGA recorded them)."""
    traces = r0.trigger_input_traces
    if traces is None:
        raise ValueError("this event has no trigger_input_traces (no recorded FPGA traces, or not a multiple of 3 x 192 values: a file from before the FPGA "
                         "recorded them?), nothing to convert")
    return np.asarray(traces, dtype=np.uint8)


def emulated_traces(r0):
    """(432, T) uint8, the FADC computed from the raw pixels and the recorded baseline: sst1mpipe's ``TriggerEmulator._compute_trigger_traces`` (pixel minus the floor of
    its baseline, upper clip 4095, triplet sum clipped to 0..255; the pixels without data contribute 0). Identical to the recorded traces at sample
    ``sst1mpipe.trigger.emulator.BASELINE_SAMPLE`` (6) for almost every patch, within a few ADC elsewhere (the FPGA updates its baseline all the time)."""
    from sst1mpipe.trigger import TriggerEmulator
    return TriggerEmulator._compute_trigger_traces(r0.waveform[0], r0.pedestal, r0.pixel_flags)


def file_name_info(path):
    """``(tel_id, date 'YYYYMMDD', run)`` from a ``SST1M<n>_<date>_<run>.fits.fz`` name (sst1mpipe's ``tel_id_from_file_name`` and ``parse_file_name``); None if the name
    does not match."""
    from sst1mpipe.io.sst1m_event_source import parse_file_name, tel_id_from_file_name
    date_run, tel_id = parse_file_name(path), tel_id_from_file_name(path)
    if date_run is None or tel_id is None:
        return None
    return tel_id, date_run[0], int(date_run[1])

