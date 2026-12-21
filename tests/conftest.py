import os

# keep TensorFlow quiet and CPU-only so the suite runs anywhere
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MPLBACKEND", "Agg")
import sys
sys.path.insert(0, os.path.dirname(__file__))   # tests/synthetic.py

# TRIGGERKIT_NO_TENSORFLOW=1: run the suite as where TensorFlow is not installed ("import tensorflow" fails), under the backend KERAS_BACKEND names.
if os.environ.get("TRIGGERKIT_NO_TENSORFLOW") == "1":
    sys.modules["tensorflow"] = None
# JAX computes in 32 bits unless told otherwise, and the fixed-point arithmetic of triggerkit needs 64-bit registers (it refuses to run without them).
if os.environ.get("KERAS_BACKEND") == "jax":
    import jax

    jax.config.update("jax_enable_x64", True)


import numpy as np
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "real_voltage_drop: the test runs with sst1mpipe's voltage drop model (the others run with a charge drop of 1 in every pixel)")


@pytest.fixture(autouse=True)
def unit_charge_drop(request, monkeypatch):
    """A charge drop of 1 in every pixel (no voltage drop, no chunk refused), so that the tests written for the merge alone compare whole ADC: with ``simulated_charge_drop=1.0`` the signal is then
    added as it is. The tests of the voltage drop itself (``test_voltage_drop.py``, or the marker ``real_voltage_drop``) keep sst1mpipe's model. A FITS merge then reads in this process (``READ_WORKERS`` 1): the patch does not reach reader processes."""
    if request.module.__name__ == "test_voltage_drop" or request.node.get_closest_marker("real_voltage_drop"):
        return
    from triggerkit.camera import voltage_drop
    monkeypatch.setattr(voltage_drop, "charge_drop", lambda tel_id, variance: np.where(np.isnan(variance), np.nan, 1.0))
    from triggerkit.tools import merge
    monkeypatch.setattr(merge, "READ_WORKERS", 1)                 # the chunks of a FITS file are computed in this process, where the charge drop is patched
