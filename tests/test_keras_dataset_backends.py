"""The batches of ``triggerkit.data.keras_dataset`` feed ``model.fit`` under every Keras backend installed (TensorFlow, PyTorch, JAX): one training of a small
keras.ops model per backend, each in its own process (a backend is chosen when Keras is imported). A backend that is not installed is skipped."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import json, sys
import numpy as np
import keras
from keras import ops
from triggerkit.data.keras_dataset import NumpyBatches, nsb_roll, particle_codes

rng = np.random.default_rng(0)
n, p, s = 512, 24, 8
labels = (np.arange(n) % 2).astype(np.int32)
waveform = rng.integers(90, 110, (n, 1, p, s)).astype(np.uint16)
waveform[labels == 1, 0, :6, 2:5] += 60                                    # a gamma: a bright pulse on a few pixels
features = {"waveform": waveform, "pedestal": np.full((n, p), 100, np.int32), "true_image": rng.random((n, p)).astype(np.float32)}


def pack(f, l, rng):
    return f["waveform"].reshape(len(l), p, s).astype(np.float32), np.asarray(l, np.float32).reshape(-1, 1)


train = NumpyBatches({k: v[:384] for k, v in features.items()}, labels[:384], 32, shuffle=True, seed=1, transforms=[nsb_roll, particle_codes, pack])
val = NumpyBatches({k: v[384:] for k, v in features.items()}, labels[384:], 32, seed=2, transforms=[nsb_roll, particle_codes, pack])
keras.utils.set_random_seed(0)
x = keras.Input((p, s))
y = keras.layers.Lambda(lambda v: ops.max(v - 100.0, axis=(1, 2))[:, None] / 60.0, output_shape=(1,))(x)
model = keras.Model(x, keras.layers.Dense(1)(y))
model.compile(optimizer=keras.optimizers.Adam(0.1), loss=keras.losses.BinaryCrossentropy(from_logits=True), metrics=[keras.metrics.BinaryAccuracy(threshold=0.0)])
history = model.fit(train, validation_data=val, epochs=6, verbose=0).history
first = val[0]
print("RESULT " + json.dumps({"backend": keras.backend.backend(), "epochs": train.epoch, "val_accuracy": float(history["val_binary_accuracy"][-1]),
                              "loss": [float(v) for v in history["loss"]], "checksum": float(first[0].sum()), "tensorflow": "tensorflow" in sys.modules}))
'''


def _run(backend):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[7:])


@pytest.mark.parametrize("backend, module", [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")])
def test_a_model_trains_on_the_batches_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    out = _run(backend)
    assert out["backend"] == backend and out["epochs"] >= 6
    assert out["loss"][-1] < out["loss"][0] and out["val_accuracy"] > 0.95, out


def test_the_batches_are_the_same_numbers_under_every_backend():
    """The loader is numpy: the validation batch does not depend on the backend that reads it."""
    backends = [b for b, m in (("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")) if importlib.util.find_spec(m) is not None]
    if len(backends) < 2:
        pytest.skip("one backend installed: nothing to compare")
    sums = {backend: _run(backend)["checksum"] for backend in backends}
    assert len(set(sums.values())) == 1, sums


@pytest.mark.xfail(strict=True, reason="keras_dataset.py needs numpy and Keras only, but importing it runs triggerkit/data/__init__.py, which imports TriggerDataset "
                                      "and with it TensorFlow: the next step of the keras-pure work")
@pytest.mark.parametrize("backend, module", [("torch", "torch"), ("jax", "jax")])
def test_the_loader_does_not_import_tensorflow(backend, module):
    """Not true yet (see the xfail): TensorFlow must still be installed, whatever the backend."""
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    assert _run(backend)["tensorflow"] is False
