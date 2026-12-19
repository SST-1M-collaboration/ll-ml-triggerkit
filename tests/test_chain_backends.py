"""A whole trigger chain under every Keras backend installed: built, trained by ``train_chain`` (the tf.data pipeline under TensorFlow, the numpy loader under
PyTorch and JAX), its threshold calibrated on NSB, and its statistics computed. The statistics file of the SAME weights holds the same scores under every
backend (to float rounding). Each backend in its own process; a backend that is not installed is skipped."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import glob, json, os, sys, tempfile
import numpy as np
from keras import ops
import triggerkit.camera.sst1m          # before TensorFlow (sst1mpipe)
import keras                            # the backend before TensorFlow
if keras.backend.backend() == "jax":
    import jax
    jax.config.update("jax_enable_x64", True)
from synthetic import write_ctapipe_h5
from triggerkit.data import TriggerDataset
from triggerkit.models import TDSCANBody
from triggerkit.Stages.TDSCAN import TDSCAN
from triggerkit.Statistics.stats_file import StatsFile
from triggerkit.TriggerChain import TriggerChain

folder = sys.argv[1]
gamma = [write_ctapipe_h5(os.path.join(folder, f"g{i}.h5"), n_events=30, tels=(1,), seed=i) for i in range(3)]
nsb = [write_ctapipe_h5(os.path.join(folder, f"n{i}.h5"), n_events=50, tels=(1,), kind="nsb", seed=10 + i) for i in range(2)]

# a TDSCAN chain, trained for an epoch
keras.utils.set_random_seed(0)
chain = TriggerChain(gamma, simtel_nsb_path=nsb)
TDSCANBody(filters=1, eps_xy=1, eps_t=1).build(chain)
chain.compile_chain()
layer = next(l for l in chain.model.layers if isinstance(l, TDSCAN))
before = ops.convert_to_numpy(layer.kernel_rings).copy()
dataset = TriggerDataset(gamma, nsb, batch_size=16, tel_id_only=1, percent_validation=0.34, max_gamma_samples_train=32, max_nsb_samples_train=32,
                         max_gamma_samples_val=16, max_nsb_samples_val=16, load_ram=True)
history = chain.train_chain(epochs=2, dataset=dataset, verbose=0, output_folder=os.path.join(folder, "trained"))
# the two epochs ran, on the training and on the validation batches (on this small sample the weights of the chain do not move, with tf.data either)
trained = len(history.history["loss"]) == 2 and bool(np.isfinite(history.history["loss"]).all()) and bool(np.isfinite(history.history["val_loss"]).all())

# the same weights under every backend, then the statistics: the scores must not depend on the backend
layer.kernel_rings.assign(np.linspace(-1.0, 1.0, before.size, dtype=np.float32).reshape(before.shape))
out = os.path.join(folder, "stats")
result = chain.compute_statistics(base_name="s", folder=out, batch_size=16, tel_id_only=1, ignore_errors=False, overwrite=True)
stats = StatsFile(glob.glob(os.path.join(out, "*.h5"))[0])
fold = stats.fold_names[0]
import h5py
with h5py.File(stats.path, "r") as f:
    scores = np.concatenate([np.asarray(f[name][()], np.float64).reshape(-1) for name in sorted(n for n in _walk(f) if n.endswith("score"))]) if (_walk := lambda g: [k for k in _names(g)]) else None
print("RESULT " + json.dumps({"backend": keras.backend.backend(), "trained": bool(trained), "gamma_total": int(result["gamma_total"]), "nsb_total": int(result["nsb_total"]),
                              "scores": [float(v) for v in scores]}))
'''

# the scores of a statistics file, whatever its internal layout: every dataset whose name ends with "score"
SCRIPT = SCRIPT.replace('''import h5py
with h5py.File(stats.path, "r") as f:
    scores = np.concatenate([np.asarray(f[name][()], np.float64).reshape(-1) for name in sorted(n for n in _walk(f) if n.endswith("score"))]) if (_walk := lambda g: [k for k in _names(g)]) else None
''', '''import h5py
names = []
with h5py.File(stats.path, "r") as f:
    f.visititems(lambda name, obj: names.append(name) if isinstance(obj, h5py.Dataset) and name.split("/")[-1] == "score" else None)
    scores = np.concatenate([np.asarray(f[name][()], np.float64).reshape(-1) for name in sorted(names)])
assert scores.size > 0, "no score dataset in the statistics file"
''')


def _run(backend, tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([os.path.join(root, "src"), os.path.join(root, "tests"), os.environ.get("PYTHONPATH", "")])}
    folder = tmp_path / backend
    folder.mkdir()
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(folder)], env=env, capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0, done.stderr[-6000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[7:])


BACKENDS = [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")]


@pytest.mark.parametrize("backend, module", BACKENDS)
def test_a_chain_is_trained_and_its_statistics_computed_under_the_backend(backend, module, tmp_path):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    out = _run(backend, tmp_path)
    assert out["backend"] == backend and out["trained"]
    assert out["gamma_total"] == 90 and out["nsb_total"] == 100 and len(out["scores"]) >= 190


def test_the_scores_of_the_same_weights_do_not_depend_on_the_backend(tmp_path):
    import numpy as np

    installed = [backend for backend, module in BACKENDS if importlib.util.find_spec(module) is not None]
    if len(installed) < 2:
        pytest.skip("one backend installed: nothing to compare")
    scores = {backend: np.array(_run(backend, tmp_path)["scores"]) for backend in installed}
    reference = scores[installed[0]]
    for backend in installed[1:]:
        np.testing.assert_allclose(scores[backend], reference, rtol=1e-5, atol=1e-4, err_msg=f"{backend} against {installed[0]}")
