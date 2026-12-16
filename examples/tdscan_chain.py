"""Define the deployed TDSCAN trigger chain ONCE, here -- everything else imports it.

One ``build_chain(...)`` that every other script (show / train / stats) calls, so the
architecture and its pinned weights live in exactly one place instead of being copy-pasted
(and silently drifting) across ``show_tdscan_chain.py``, ``train_tdscan.py`` and
``stats_tdscan.py``. It is ``TDSCANBody(...).build(chain)`` with the deployed settings.

The defaults below are the deployed chain (the TDSCAN of the FPGA, of sst1mpipe's ``TriggerTDSCANEmulator`` defaults and of
the statistics files): eps_xy=1, eps_t=2, a 4-bit input (``score_quantizer``, 15 edges from 16 to 128), float
TDSCAN math (no inner quantize_step: the scores are multiples of 1/128, as the registers), the power-of-2 ring
weights below, and the threshold of register 1037 (50 kHz on the simulated medium NSB). Override any keyword for
a one-off experiment without touching this file (``edges_func=None`` removes the input quantizer).

Run this file directly to just build the chain and print it:

    python examples/tdscan_chain.py GAMMA_GLOB [NSB_GLOB]
"""

import glob
import sys

import numpy as np

from triggerkit.TriggerChain import TriggerChain
from triggerkit.models import TDSCANBody, generate_lin_space_edges  # noqa: F401 (re-exported for callers)

# --- The deployed chain's knobs -----------------------------------------------
EPS_XY = 1
EPS_T = 2
FILTERS = 1
SHARE_NEIGHBORS = True

# Score-quantizer front-end: the 4-bit input of the deployed chain (a sample becomes the number of edges it reaches,
# 0..15). Pass edges_func=None to remove it for an experiment.
EDGES_RANGE = (16, 128)
EDGES_NUM_BIT = 4
EDGES_FUNC = generate_lin_space_edges   # 16, 24, ..., 128: the 4-bit input of the FPGA

# Inner TDSCAN accumulator quantization: off (float math; with the 4-bit input and the power-of-2 weights the scores are
# already exact multiples of 1/128, the hardware's SQ11.7 output).
QUANTIZE_STEP = None
FAKE_QUANT_ACCUMULATORS = False
OVERFLOW_MODE = "AP_SAT"
QUANTIZATION_MODE = "AP_TRN"
RESCALE_SHIFT = 0

# Optional front-/back-end stages, all off by default.
SUBTRACT_VALUE = None
SUBTRACT_QUANTIZE_STEP = None
SUBTRACT_OVERFLOW_MODE = "AP_WRAP"
SUBTRACT_QUANTIZATION_MODE = "AP_TRN"
DIGITAL_SUM_MODE = None
FADC = False

# Pinned deployed weights: (centre, neighbours) for the taps t-2 ... t+2, powers of 2 + the threshold of a register.
RING_WEIGHTS = np.array([
    2 ** -1, -2 ** -7,     # t-2
    -2 ** -1, -2 ** -5,    # t-1
    -2 ** -1, -2 ** -3,    # t
    2 ** -1, 2 ** -4,      # t+1
    2 ** -1, 2 ** -2])     # t+2
TAU = 1037 / 128   # register 1037: fires on a score >= 8.109375 (the statistics threshold 8.109374), 50 kHz on the simulated medium NSB; 1155 / 128 for 7 kHz


def build_chain(
    gamma_files, nsb_files=None, *, num_samples=None, datacube_samples=None,
    eps_xy=EPS_XY, eps_t=EPS_T, filters=FILTERS, share_neighbors=SHARE_NEIGHBORS, neighbor_reduce="sum",
    edges_range=EDGES_RANGE, edges_num_bit=EDGES_NUM_BIT, edges_func=EDGES_FUNC,
    quantize_step=QUANTIZE_STEP, fake_quant_accumulators=FAKE_QUANT_ACCUMULATORS,
    overflow_mode=OVERFLOW_MODE, quantization_mode=QUANTIZATION_MODE,
    rescale_shift=RESCALE_SHIFT,
    subtract_value=SUBTRACT_VALUE, subtract_quantize_step=SUBTRACT_QUANTIZE_STEP,
    subtract_overflow_mode=SUBTRACT_OVERFLOW_MODE,
    subtract_quantization_mode=SUBTRACT_QUANTIZATION_MODE,
    digital_sum_mode=DIGITAL_SUM_MODE, fadc=FADC,
    ring_weights=RING_WEIGHTS, tau=TAU,
):
    """Build the TDSCAN chain. Returns ``(chain, tdscan_layer, threshold_layer)``.

    Every keyword defaults to the deployed chain's value (the module constants
    above); pass any of them to change ONE knob for an experiment without
    touching this file. ``num_samples`` / ``datacube_samples`` go to ``TriggerChain`` (the samples the chain
    looks at and the samples of the data, e.g. ``num_samples=34, datacube_samples=50`` for a cascade on real data). ``ring_weights=None`` keeps the build-time init instead
    of pinning; ``tau=None`` keeps the initial tau (e.g. before re-tuning it). ``neighbor_reduce="max"`` builds the TDSCAN-max (the max of each ring instead of its
    sum): the deployed weights and tau were trained for the sum, so pass ``ring_weights=None, tau=None`` and train it.
    """
    sizes = {k: v for k, v in (("num_samples", num_samples), ("datacube_samples", datacube_samples)) if v is not None}    # e.g. 34 of the 50 samples of real data
    chain = TriggerChain(gamma_files, simtel_nsb_path=nsb_files, **sizes)
    handles = TDSCANBody(
        filters=filters, eps_xy=eps_xy, eps_t=eps_t, share_neighbors=share_neighbors, neighbor_reduce=neighbor_reduce,
        edges_range=edges_range, edges_num_bit=edges_num_bit, edges_func=edges_func,
        quantize_step=quantize_step, fake_quant_accumulators=fake_quant_accumulators,
        overflow_mode=overflow_mode, quantization_mode=quantization_mode,
        rescale_shift=rescale_shift,
        subtract_value=subtract_value, subtract_quantize_step=subtract_quantize_step,
        subtract_overflow_mode=subtract_overflow_mode,
        subtract_quantization_mode=subtract_quantization_mode,
        digital_sum_mode=digital_sum_mode, fadc=fadc,
    ).build(chain)
    tdscan_layer, threshold_layer = handles["tdscan"], handles["threshold"]

    if ring_weights is not None:
        if tdscan_layer.share_neighbors:
            tdscan_layer.set_weights_from_params(share_weights=True, ring_weights=ring_weights)
        else:
            tdscan_layer.set_weights_from_params(share_weights=False, kernel_weights=ring_weights)
    # Compiled in every case: find_threshold_for_target_rate (used when tau is
    # re-tuned, tau=None) needs chain.model to locate the threshold layer.
    chain.compile_chain()
    if tau is not None:
        threshold_layer.tau.assign(tau)

    return chain, tdscan_layer, threshold_layer


if __name__ == "__main__":
    # Just build the chain and print it, to check it's what we expect.
    if len(sys.argv) < 2:
        sys.exit(f"usage: {sys.argv[0]} GAMMA_GLOB [NSB_GLOB]")
    gamma_files = sorted(glob.glob(sys.argv[1]))
    nsb_files = sorted(glob.glob(sys.argv[2])) if len(sys.argv) > 2 else None
    chain, tdscan_layer, threshold_layer = build_chain(gamma_files, nsb_files)
    chain.model.summary()
    print(f"ring weights: {tdscan_layer.get_flat_weights()}")
    print(f"tau: {threshold_layer.tau.numpy()}")
