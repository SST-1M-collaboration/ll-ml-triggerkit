"""The grid layers of ``triggerkit.models.layers`` and the ``ScoreQuantizer`` are written with ``keras.ops``: the same numbers under every Keras backend installed
(TensorFlow, PyTorch, JAX), checked against numpy, each backend in its own process. A backend that is not installed is skipped."""
import importlib.util
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import os, sys, tempfile
import numpy as np
import triggerkit.camera.sst1m          # before TensorFlow (sst1mpipe)
import keras                            # the backend before TensorFlow (PyTorch imported after it aborts)
from keras import ops
from triggerkit.models import BoardGridToPatches, GridToPatches, ScatterToBoards, ScatterToGrid, SubtractPedestal, UnfoldBoards
from triggerkit.models.boards import CameraBoardSplitter, patch_geometry
from triggerkit.Stages.ScoreQuantizer import ScoreQuantizer

geometry = patch_geometry()
rng = np.random.default_rng(0)
B, P, S = 3, 432, 12
x = rng.integers(0, 200, (B, P, S)).astype(np.float32)
numpy = lambda t: np.asarray(ops.convert_to_numpy(t))

# the camera grid: every patch at its cell, the other cells empty, and back
scatter = ScatterToGrid.from_geometry(geometry, time_skip=2, time_window=5)
back = GridToPatches.from_geometry(geometry)
grid = numpy(scatter(x))
cells = scatter.scatter_matrix.argmax(axis=1)
assert grid.shape == (B, 5, scatter.H, scatter.W, 1) and grid.dtype == np.float32
flat = grid.reshape(B, 5, -1)
np.testing.assert_array_equal(flat[:, :, cells], x[:, :, 2:7].transpose(0, 2, 1))
assert np.count_nonzero(np.delete(flat, cells, axis=2)) == 0
np.testing.assert_array_equal(numpy(back(grid[:, 3])), x[:, :, 5])
np.testing.assert_array_equal(numpy(ScatterToGrid.from_geometry(geometry)(x)).reshape(B, S, -1)[:, :, cells], x.transpose(0, 2, 1))     # no window: every sample

# the three boards: a patch is on the grid of every board that receives it, and is read back from the board that owns it
boards = ScatterToBoards.from_geometry(geometry, time_window=4)
own = BoardGridToPatches.from_geometry(geometry)
folded = numpy(boards(x))
splitter = CameraBoardSplitter(geometry)
assert folded.shape == (B * 3, 4, splitter.H, splitter.W, 1)
index = splitter.cell_index()                                                    # (K, P), -1: not on the board
for k in range(3):
    on = np.flatnonzero(index[k] >= 0)
    np.testing.assert_array_equal(folded[k::3].reshape(B, 4, -1)[:, :, index[k, on]], x[:, on, :4].transpose(0, 2, 1))
np.testing.assert_array_equal(numpy(own(folded[:, 1])), x[:, :, 1])
assert numpy(UnfoldBoards()(folded)).shape == (B, 3, 4, splitter.H, splitter.W, 1)
np.testing.assert_array_equal(numpy(UnfoldBoards()(folded))[:, 2], folded[2::3])

# the score quantizer: the number of edges at or under the value
edges = [16, 24, 32, 40.5]
values = np.array([[0, 15.9, 16, 16.1, 24, 40.4, 40.5, 1000, -3]], np.float32)
codes = numpy(ScoreQuantizer(edges)(values))
np.testing.assert_array_equal(codes, np.searchsorted(edges, values, side="right").astype(np.float32))
assert codes.dtype == np.float32

pedestal = rng.integers(90, 110, (B, P)).astype(np.int32)
np.testing.assert_allclose(numpy(SubtractPedestal(0.5)([x.astype(np.uint16), pedestal])), (x - pedestal[:, :, None]) * 0.5)

# in a model: symbolic shapes, a gradient through the scatter, and the saved model gives the same output
inputs = keras.Input((P, S))
g = ScatterToGrid.from_geometry(geometry, time_window=4)(ScoreQuantizer(edges)(inputs))            # (B, 4, H, W, 1)
h = keras.layers.Conv3D(2, (1, 1, 1))(g)
out = GridToPatches.from_geometry(geometry)(ops.mean(h, axis=1)[..., :1])
model = keras.Model(inputs, out)
assert tuple(model.output_shape) == (None, P)
before = numpy(model(x))
model.compile(optimizer="sgd", loss="mse")
model.fit(x, np.ones((B, P), np.float32), epochs=1, verbose=0)
after = numpy(model(x))
assert not np.allclose(before, after)                                            # the weights behind the grid moved
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "m.keras")
    model.save(path)
    np.testing.assert_allclose(numpy(keras.saving.load_model(path)(x)), after, rtol=1e-6, atol=1e-6)
print("OK", keras.backend.backend(), float(grid.sum()), float(folded.sum()), float(codes.sum()))
'''


def _run(backend):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = {**os.environ, "KERAS_BACKEND": backend, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    return next(line for line in done.stdout.splitlines() if line.startswith("OK ")).split()


@pytest.mark.parametrize("backend, module", [("tensorflow", "tensorflow"), ("torch", "torch"), ("jax", "jax")])
def test_the_grid_layers_and_the_score_quantizer_under_the_backend(backend, module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    assert _run(backend)[1] == backend
