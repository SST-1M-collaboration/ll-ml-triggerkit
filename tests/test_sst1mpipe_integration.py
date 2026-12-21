"""sst1mpipe as a dependency: the constants triggerkit mirrors, the NSB model, and the TensorFlow + protozfits segfault (see ``triggerkit._load_protozfits``)."""
import subprocess
import sys

import numpy as np
import pytest
import keras


def test_the_pedestal_bit_is_sst1mpipe_s_internal_trigger():
    from sst1mpipe.io.containers import CameraEventType
    from triggerkit.FileIO import layout
    assert layout.PEDESTAL_BIT == CameraEventType.INTERNAL.value


def test_the_nsb_comes_from_sst1mpipe_s_model():
    from sst1mpipe.utils.nsb_tools import default_model
    from triggerkit.realdata.reader import nsb_from_variance
    variance = np.full(1296, 150.0)
    expected = float(default_model().nsb_rate(22, 150.0).to_value("MHz"))
    assert nsb_from_variance(variance, 22) == pytest.approx(expected) and expected > 0


def test_protozfits_is_loaded_by_triggerkit_with_its_own_symbols():
    import triggerkit
    assert "protozfits" in sys.modules
    triggerkit._load_protozfits()                                    # a second call changes nothing


CRASH = """
import tensorflow as tf
import triggerkit
from sst1mpipe.io.sst1m_event_source import SST1MEventSource   # imports protozfits, after TensorFlow
import numpy as np
model = tf.keras.Sequential([tf.keras.Input((8,)), tf.keras.layers.Dense(4, activation="relu"), tf.keras.layers.Dense(1)])
model.compile(optimizer="adam", loss="mse")
model.fit(np.zeros((32, 8), np.float32), np.zeros((32, 1), np.float32), epochs=1, verbose=0)
print("fit ok")
"""


def test_tensorflow_then_sst1mpipe_does_not_segfault():
    """TensorFlow imported first, then sst1mpipe (protozfits) through triggerkit, then a training step: without ``RTLD_DEEPBIND`` this segfaulted (exit -11)."""
    pytest.importorskip("tensorflow")
    run = subprocess.run([sys.executable, "-c", CRASH], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and "fit ok" in run.stdout, (run.returncode, run.stderr[-2000:])
