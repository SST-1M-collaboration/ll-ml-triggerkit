"""Threshold (tau/temp) calibration from a real forward pass.

Runs the chain up to its pre-threshold score on a small gamma+NSB sample and
picks ``tau`` (and optionally ``temp``) from the resulting score split. 
"""

import keras
import numpy as np
from keras import ops

from triggerkit.FileIO.paths import normalize_files
from triggerkit.FileIO.FileOpenerCTAO import (
    AsyncFileOpenerProcess,
    SimTelTFDataset,
    SimTelTFDatasetConfig,
)


def _default_calib_config():
    """Calibration sample: telescope 1 (the one telescope of the converted files), not the ``tel_id_only`` of the training."""
    return SimTelTFDatasetConfig(
        batch_size=256,
        shuffle_samples=True,
        sample_shuffle_buffer=2000,
        seed=1337,
        load_ram=True,
        interleave_files=True,
        waveform_level="r0",
        gamma_tel_id_only=1,
        gamma_n_pe_max=None,
        gamma_n_pe_min=50,
        gamma_skip_if_missing_n_pe=True,
        include_event_features=True,
        event_feature_keys=("n_pe", "energy"),
        nsb_skip_original_events=False,
        nsb_roll_copies=0,
        nsb_roll_axis=1,
        # Own seed, distinct from train_chain's cfg_train/cfg_val, so the
        # calibration pass's NSB pixel rotations aren't correlated with training.
        nsb_roll_augment=True,
        nsb_roll_seed=2024,
        max_gamma_samples_total=400,
        max_nsb_samples_total=400,
        repeat=False,
        ignore_errors=True,
    )


def _score_distributions(chain, score_tensor, gamma_files, config):
    """Run a forward pass and split pre-threshold scores into gamma / NSB."""
    chain._require_full_datacube()                      # before any file is opened
    gamma_files = normalize_files(gamma_files, name="gamma_files", require_nonempty=True)
    pre_threshold_model = keras.Model(inputs=chain.model_inputs(), outputs=score_tensor)
    pack_inputs = chain.pack_model_inputs

    batches = SimTelTFDataset(
        gamma_files=gamma_files[: max(2, min(4, len(gamma_files)))],
        nsb_files=chain.simtel_nsb_path,
        opener_cls=AsyncFileOpenerProcess,
        config=config,
    ).numpy_batches()                                   # numpy batches, no tf.data (the shuffle and the NSB rolls are numpy's draws)

    scores_g, scores_n = [], []
    for feat, lbl in batches:
        wf = chain._reshape_waveform(np.asarray(feat["waveform"], dtype=np.uint16))          # refuses a chain shorter than the files (a bare reshape mixed the samples silently)
        ped = np.asarray(feat["pedestal"], dtype=np.int32).reshape(-1, chain.num_pixels)
        scores = np.asarray(ops.convert_to_numpy(pre_threshold_model(pack_inputs(wf, ped), training=False)))
        # (B,) or (B, F) multi-filter scores -> one value per event (best filter)
        scores = scores.reshape(scores.shape[0], -1).max(axis=1)
        l = np.asarray(lbl).reshape(-1)
        scores_g.extend(scores[l == 1].tolist())
        scores_n.extend(scores[l == 0].tolist())

    return np.asarray(scores_g, dtype=np.float32), np.asarray(scores_n, dtype=np.float32)


def calibrate_tau(chain, score_tensor, gamma_files, config=None, compute_temp=True):
    """Pick ``tau`` (and optionally ``temp``) from the pre-threshold score split.

    ``tau`` is the midpoint between the NSB 95th percentile (rare-fire) and the
    gamma median (typical-fire), placing the sigmoid's most-sensitive region in
    the discriminative band. ``temp`` makes the sigmoid transition over that band
    (~3/temp wide), not over a single ADC count.

    Returns ``(init_tau, temp_or_None, scores_g, scores_n)``.
    """
    config = config or _default_calib_config()
    scores_g, scores_n = _score_distributions(chain, score_tensor, gamma_files, config)
    if scores_g.size == 0 or scores_n.size == 0:
        raise RuntimeError(
            f"Tau calibration got too few samples (gamma={scores_g.size}, nsb={scores_n.size})."
        )

    nsb_hi = float(np.percentile(scores_n, 95))
    gam_md = float(np.median(scores_g))
    init_tau = 0.5 * (nsb_hi + gam_md)

    temp = None
    if compute_temp:
        band = max(abs(gam_md - nsb_hi), 1.0)
        temp = 3.0 / band

    return init_tau, temp, scores_g, scores_n
