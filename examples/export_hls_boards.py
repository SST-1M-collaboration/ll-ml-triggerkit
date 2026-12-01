"""From a trained HGQ2 board model to hls4ml / Vitis HLS: extract what goes on one FPGA board, check it bit for bit, estimate its resources.

    python examples/export_hls_boards.py out_hgq2/best.keras SAMPLE.npz --output build_board [--synth]

``SAMPLE.npz`` holds ``wf``, the waveforms ``(N, 432, 16)`` the model takes (8-bit FADC counts). The easiest source is the dataset of ``train_hexcnn_boards_npe.py``: take a few batches of the
validation dataset (``raw_val`` of its ``main``) and keep ``features["waveform"]`` reshaped to ``(-1, 432, 16)``, which is what its ``waveform`` function returns, then
``numpy.savez("SAMPLE.npz", wf=waveforms)``. The check wants realistic values (a pedestal and showers), not a particular class of event: with values that never come near the range of a
quantizer, a type that is too narrow would not show. Needs the ``qat`` extra (``hgq2``, ``keras-hexagdly``,
``hls4ml``) and, for ``--synth``, Vitis HLS (2024.2 was used) on the PATH.

This file is a recipe. Each step says what it does AND why, so that you can redo it for another model.

1. Take out what the FPGA computes
----------------------------------
The trained model has more than the board core. ``ScatterToBoards`` (putting the patches of the camera on the three grids) is the wiring of the inputs, not a computation, the three boards then run THE SAME core (same weights),
and the decision "any board fires" is made by another card. So what is exported is the model of ONE board: its grid ``(19, 14, 16)`` (16 samples per cell) in, one logit out. In the
trained model that is everything from ``temporal_0`` to ``dense_out``; ``board_model`` rebuilds it on a ``keras.Input((19, 14, T))`` by calling the SAME layer objects of the trained model
(``trained.get_layer(name)``), so the weights and the quantizers are the trained ones, not copies.

2. Rewrite what hls4ml cannot do, and nothing else
--------------------------------------------------
hls4ml has no convolution along the time of every cell (one series per cell, ``QConv1D``). But each of its three layers is LINEAR in its input once its quantizer is set aside: the first convolution
(16 samples -> 8 steps x 8 filters), the second one, the mean over the steps (the ReLU between the two convolutions is not, and stays a layer). A linear layer is a matrix and a bias:
``linear_map`` finds them by feeding it the unit vectors, and each becomes a 1x1 convolution over a grid whose channels are the time samples (a matrix, mostly zeros, applied to every cell). The point that makes the result
exact: each quantizer of the trained model (the input, the one before the second convolution, the one before the mean) is kept at the same place, as a layer. Folding the whole
block into one matrix would be smaller and would remove the quantizers in between, so it would no longer be the model that was trained. Rule: change the form of a layer, never the numbers.

3. Check before you go on, at every step
----------------------------------------
Each stage prints the largest difference of the logit with the trained model, over ``--events`` events: [1] the 1x1 form, [2] after ``keras_hexagdly.freeze`` (the weights are
replaced by their quantized values; the activation quantizers stay as layers, hls4ml reads every type from them), [3] after ``patch_model_for_hls`` (the hexagonal layers are replaced by
gathers and plain convolutions that hls4ml knows), [4] the C simulation of the HLS code (``hls_model.compile`` then ``predict``). All four must be 0: the network is quantized
so that the firmware and the Python model are the same function. A difference at [1] is the rewrite, at [2] the freeze, at [3] the patch, at [4] a type chosen by hls4ml too narrow
(an accumulator that wraps). Then you know where to look.

4. The configuration that decides the size
------------------------------------------
``config_from_keras_model(granularity="name")`` gives one entry per layer. What moves the resources:

* ``Strategy``: ``Resource`` shares multipliers between outputs (smaller, slower), ``Latency`` unrolls (larger, faster).
* ``ReuseFactor`` (``--reuse temporal_1=2,...``): how many times a multiplier is reused for one layer; the hexagonal layers get theirs from ``hex_reuse_config``. A larger factor
  means fewer multipliers and more cycles.
* ``--clock-ns``: the target clock period (4 ns is 250 MHz).
* The types: hls4ml derives them from the quantizers of the model (inputs, weights, accumulators, outputs); that is why the quantizers are kept, and why [4] can be exactly 0.
* The widths: they were LEARNED in the training (the EBOPs target of ``train_hexcnn_boards_npe.py``), they are the strongest lever, and they are not changed here.

5. Estimating the resources: what the number is
-----------------------------------------------
``--synth`` runs the C synthesis of Vitis HLS (minutes to hours, one at a time) and prints the report: latency in cycles, and LUT, FF, DSP, BRAM_18K. It is an ESTIMATE of the
HLS tool, made before placement: on the quantized model studied for the boards it came out about 3 times above what Vivado found after routing (about 104 k LUT estimated against
about 34 k after routing). Use it to compare variants with each other; for a figure to put in front of a budget, export the core (``hls_model.build(export=True)``), implement it in Vivado
out of context and read the utilisation report there, which needs a Vivado licence. The latency in cycles comes from the HLS schedule: it is not changed by the placement, the clock
that is reached is (read the timing of the implementation).

What this script does not cover
-------------------------------
* The numbers of the architecture are those of ``make_hgq2_model`` (8 filters, kernels 5 and 3, 16 and 32 channels, 16 samples): ``board_model`` reads them as constants, so another
  architecture needs both edited.
* The reference of the check is the logit of ``dense_out``: the last quantizer of the model (``board_logits``) and the maximum over the boards are not in the core, they are the decision card.
* The check is on the C simulation of the generated code. The co-simulation (``cosim``) of the RTL is not run; it is the step after, when the choice of the design is made.
"""
import argparse
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import keras_hexagdly as hgly
import numpy as np
from keras_hexagdly.hls4ml_ext import check_hls_config, hex_reuse_config, patch_model_for_hls
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers

from triggerkit.models import ScatterToBoards, load_model
from triggerkit.models.boards import patch_geometry

PART = "xc7vx485tffg1927-2"      # the VC707 board
T = 16                           # time samples the network reads
H, W = 19, 14                    # one board on the shared grid
FILTERS = 8                      # filters of the two temporal convolutions


def board_grids(waveforms):
    """``(3N, 19, 14, T)``: the grids of the three boards of every event, boards folded into the batch axis, raw 8-bit values."""
    grids = ScatterToBoards.from_geometry(patch_geometry(), time_window=T)(waveforms.astype("float32")).numpy()    # (3N, T, H, W, 1)
    return np.transpose(grids[..., 0], (0, 2, 3, 1))


def linear_map(function, n_in, in_shape):
    """``(matrix (n_in, n_out), bias (n_out,))`` of a layer that is linear in its input: the bias is the answer to zero, the matrix the answers to the unit vectors."""
    bias = np.asarray(function(np.zeros((1, *in_shape), "float32"))).reshape(-1)
    basis = np.eye(n_in, dtype="float32").reshape(n_in, *in_shape)
    return np.asarray(function(basis)).reshape(n_in, -1) - bias, bias


def board_model(trained):
    """One board's core as a model of 1x1 convolutions, the hexagonal layers and the quantizers of ``trained`` (step 1 and 2)."""
    temporal_0, temporal_1, time_mean = (trained.get_layer(name) for name in ("temporal_0", "temporal_1", "time_mean"))
    # the quantized kernels (qkernel, qbias) put in plain Keras layers, to read their matrices
    plain_0 = keras.layers.Conv1D(FILTERS, 5, strides=2, padding="same")
    plain_0.build((None, T, 1))
    plain_0.set_weights([np.asarray(temporal_0.qkernel), np.asarray(temporal_0.qbias)])
    first, first_bias = linear_map(plain_0, T, (T, 1))                                    # (T, steps x filters)
    steps = first.shape[1] // FILTERS
    plain_1 = keras.layers.Conv1D(FILTERS, 3, padding="same")
    plain_1.build((None, steps, FILTERS))
    plain_1.set_weights([np.asarray(temporal_1.qkernel), np.asarray(temporal_1.qbias)])
    second, second_bias = linear_map(plain_1, first.shape[1], (steps, FILTERS))
    mean = np.zeros((first.shape[1], FILTERS), "float32")                                 # mean over the steps, per filter
    for step in range(steps):
        mean[step * FILTERS + np.arange(FILTERS), np.arange(FILTERS)] = 1.0 / steps

    grid = keras.Input((H, W, T), name="board_grid")
    x = temporal_0.iq(grid)                                                               # the input quantizer: unsigned 8 bit
    x = keras.layers.Conv2D(first.shape[1], 1, name="temporal_0")(x)
    x = keras.layers.Activation("relu", name="temporal_0_relu")(x)
    x = temporal_1.iq(x)
    x = keras.layers.Conv2D(second.shape[1], 1, name="temporal_1")(x)
    x = time_mean.iq(x)
    x = keras.layers.Conv2D(FILTERS, 1, use_bias=False, name="time_mean")(x)
    x = trained.get_layer("spatial_shared")(x)                                            # the trained layers themselves
    x = trained.get_layer("spatial_trigger")(x)
    x = trained.get_layer("global_mean")(x)
    x = keras.layers.Reshape((1, 32), name="board_row")(x)                                # dense_out was built on (boards, 32)
    x = trained.get_layer("dense_out")(x)
    model = keras.Model(grid, keras.layers.Reshape((1,), name="logit")(x), name="hexcnn_hgq2_board")
    model.get_layer("temporal_0").set_weights([first.reshape(1, 1, T, -1), first_bias])
    model.get_layer("temporal_1").set_weights([second.reshape(1, 1, *second.shape), second_bias])
    model.get_layer("time_mean").set_weights([mean.reshape(1, 1, *mean.shape)])
    return model


def trained_board_logits(trained, waveforms):
    """The reference: the logits of the trained model, one per board (the output of ``dense_out``, before the output quantizer), ``(3N,)``."""
    probe = keras.Model(trained.input, trained.get_layer("dense_out").output)
    return np.concatenate([np.asarray(probe(waveforms[i:i + 200].astype("float32"), training=False)).reshape(-1) for i in range(0, len(waveforms), 200)])


def difference(name, values, reference):
    print(f"{name}: max |logit difference| with the trained model = {np.abs(values - reference).max():.3e}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_path", help="a model saved by train_hexcnn_boards_npe.py --model hgq2")
    parser.add_argument("sample_path", help=".npz with wf, (N, 432, 16): the waveforms to check the numerics on")
    parser.add_argument("--output", default="build_board", help="the hls4ml project (default: build_board)")
    parser.add_argument("--events", type=int, default=300, help="events used to check the numerics (default: 300)")
    parser.add_argument("--synth", action="store_true", help="run the Vitis HLS C synthesis (long; one job at a time)")
    parser.add_argument("--strategy", default="Resource", choices=["Resource", "Latency"], help="default: Resource")
    parser.add_argument("--reuse", default="", help="ReuseFactor per layer, e.g. temporal_1=2,temporal_0=2")
    parser.add_argument("--clock-ns", type=float, default=4.0, help="target clock period (default: 4 ns = 250 MHz)")
    return parser.parse_args()


def main():
    args = parse_args()
    trained = load_model(args.model_path, compile=False)
    waveforms = np.load(args.sample_path)["wf"]
    pick = np.sort(np.random.default_rng(1337).choice(len(waveforms), min(args.events, len(waveforms)), replace=False))
    waveforms = waveforms[pick]
    grids = board_grids(waveforms)
    reference = trained_board_logits(trained, waveforms)
    print(f"trained model: {len(reference)} board logits, {reference.min():.2f} to {reference.max():.2f}, {len(np.unique(reference))} distinct values")

    model = board_model(trained)
    difference("[1] 1x1-convolution form", np.asarray(model.predict(grids, verbose=0)).reshape(-1), reference)

    import hls4ml
    frozen, _ = hgly.freeze(model)                                                        # the weights become their quantized values
    difference("[2] frozen", np.asarray(frozen.predict(grids, verbose=0)).reshape(-1), reference)
    register_hex_gather_layers("Vitis")
    patched = patch_model_for_hls(frozen)                                                 # the hexagonal layers become gathers + convolutions
    difference("[3] patched for hls4ml", np.asarray(patched.predict(grids, verbose=0)).reshape(-1), reference)

    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    hex_reuse_config(config, patched, verbose=False)
    config["Model"]["Strategy"] = args.strategy
    for name, entry in config["LayerName"].items():
        if name.endswith("_linebuffer"):
            entry["Strategy"] = args.strategy
    for item in filter(None, args.reuse.split(",")):
        name, factor = item.split("=")
        config["LayerName"][name] = {**config["LayerName"].get(name, {}), "ReuseFactor": int(factor)}
    check_hls_config(config, patched, io_type="io_stream")
    hls_model = hls4ml.converters.convert_from_keras_model(patched, hls_config=config, io_type="io_stream", backend="Vitis", output_dir=args.output,
                                                           part=PART, clock_period=args.clock_ns, project_name="hexcnn_hgq2_board")
    hls_model.compile()
    difference("[4] C simulation of the HLS code", np.asarray(hls_model.predict(np.ascontiguousarray(grids))).reshape(-1), reference)

    if args.synth:
        hls_model.build(csim=False, synth=True, cosim=False, validation=False, export=False)
        hls4ml.report.read_vivado_report(args.output)                                     # latency, LUT, FF, DSP, BRAM_18K of the estimate


if __name__ == "__main__":
    main()
