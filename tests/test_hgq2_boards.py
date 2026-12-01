"""The fully quantized (HGQ2) per-board model of ``examples/train_hexcnn_boards_npe.py``: it builds, and a saved copy loads again in a NEW process.

The second test is the one that matters: a saved model names its layers by class, and Keras finds a class only once the module that registers it is imported.
``triggerkit.models.load_model`` imports them all; a plain ``keras.models.load_model`` in a fresh process does not know ``FoldCells`` and fails.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("hgq", reason="needs the qat extra (hgq2)")
pytest.importorskip("keras_hexagdly", reason="needs the hexcnn / qat extra")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "train_hexcnn_boards_npe.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("train_hexcnn_boards_npe", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["make_model", "make_hgq2_model"])
def test_both_models_have_the_same_inputs_and_outputs(example, name):
    model = getattr(example, name)()
    assert model.input_shape == (None, example.N_PATCHES, example.T)
    assert {key: tuple(out.shape) for key, out in model.output.items()} == {"board_logits": (None, 3), "trigger": (None, 1)}


def test_the_hgq2_model_has_the_layers_the_export_looks_for(example):
    model = example.make_hgq2_model()
    for name in ("temporal_0", "temporal_1", "time_mean", "spatial_shared", "spatial_trigger", "global_mean", "dense_out", "board_logits"):
        model.get_layer(name)


def test_the_trigger_is_the_best_board(example):
    model = example.make_hgq2_model()
    out = model.predict(np.random.default_rng(0).integers(0, 60, (4, example.N_PATCHES, example.T)).astype("float32"), verbose=0)
    assert np.allclose(out["trigger"][:, 0], out["board_logits"].max(axis=1))


def test_a_saved_hgq2_model_loads_in_a_new_process(example, tmp_path):
    model = example.make_hgq2_model()
    waveforms = np.random.default_rng(1).integers(0, 60, (6, example.N_PATCHES, example.T)).astype("float32")
    expected = model.predict(waveforms, verbose=0)["board_logits"]
    model_path, input_path, output_path = tmp_path / "m.keras", tmp_path / "wf.npy", tmp_path / "out.npy"
    model.save(model_path)
    np.save(input_path, waveforms)
    code = ("import numpy as np\n"
            "from triggerkit.models import load_model\n"
            f"model = load_model({str(model_path)!r}, compile=False)\n"
            f"np.save({str(output_path)!r}, model.predict(np.load({str(input_path)!r}), verbose=0)['board_logits'])\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "KERAS_BACKEND": "tensorflow", "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert np.array_equal(np.load(output_path), expected)
