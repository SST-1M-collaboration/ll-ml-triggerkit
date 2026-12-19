import os
import sys
import warnings
import signal
import multiprocessing as mp
import numpy as np
import builtins


# for graphical representation of the camera
from ctapipe.visualization import CameraDisplay
from ctapipe.instrument import CameraGeometry

import tensorflow as tf
import keras
from keras import ops as keras_ops

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# import the different trigger stages
from triggerkit.Stages.DigitalSum import DigitalSum, DigitalSumChannelList
from triggerkit.Stages.TDSCAN import TDSCAN, getTDSCANNeighbors
from triggerkit.Stages.TrainSoftMaxPool2D import TrainSoftMaxPool2D
from triggerkit.Stages.MovingAverage import TemporalMovingAverage
from triggerkit.Stages.Shift import Shift
from triggerkit.Stages.ScoreQuantizer import ScoreQuantizer

from triggerkit.Stages.TrainableThreshold import CHAIN_LOCK, TrainableThreshold, chain_fired
from triggerkit.Stages.OrMerge import OrMerge
from triggerkit.Stages.FADC import FADC, FADCList
from triggerkit.FileIO.paths import normalize_files
from triggerkit.Helper.history import load_history, load_legacy_npy_history, save_history
from triggerkit.FileIO.FileOpenerCTAO import FileOpenerCTAO, AsyncFileOpenerProcess, SimTelTFDataset, SimTelTFDatasetConfig, iterate_batches, prefetch_batches

from triggerkit.Loss.RateConstrainedBCE import RateConstrainedBCE

from triggerkit.Metric.NSBRateHz import NSBRateHz
from triggerkit.Metric.TauMetric import TauMetric
from triggerkit.Metric.TDSCANMetric import TDSCANMetric

from triggerkit.Callback import TDSCANController
from triggerkit.Callback.GradNormLogger import GradNormLogger


from triggerkit.Statistics.H5StatsWriter import (
    H5StatsWriter,
    NO_CONDITION,
)
from triggerkit.Statistics.metrics import roc_auc_mann_whitney, pick_threshold_from_scores

from triggerkit.Helper.Quantize import FixedPointConstraint


class _PlainFold:
    """The single fold of a ``compute_statistics`` run without folds: no transform, one name, the chain's own files."""
    name = "all"
    config = {}
    condition = None
    shower_time_shift = 0
    nsb_time_shift = 0

    def __init__(self, sources, events, identity):
        self.sources, self.events = sources, events
        self.shower_index = self.nsb_index = identity


STATS_EVENT_FLOAT_KEYS = (
    "energy",
    "ev_time",
    "azimuth",
    "altitude",
    "h_first_int",
    "xmax",
    "xcore",
    "ycore",
    "tel_pos_x",
    "tel_pos_y",
    "tel_pos_z",
)


def _verify_model_reloads(model_path, ckpt_path=None):
    """Check that a just-saved model can actually be read back.

    A model containing a broken custom layer saves without complaint and only
    fails months later, at load time, when the training run is long gone. The
    usual causes are a ``Lambda`` wrapping a Python lambda, a layer whose
    ``build()`` creates a child layer without building it, and a custom class
    that was never imported (registration happens on import). Reloading here
    turns all of them into an immediate, actionable warning.

    Importing ``triggerkit.models`` mirrors what a caller must do, and keeps the
    registration side effect out of the deliberately light package __init__.
    """
    # Reload in a CLEAN subprocess. Doing it in-process would prove nothing about
    # registration: the training run has already imported every module it uses, so
    # a class that a user's fresh session cannot resolve still loads fine here.
    # The subprocess reproduces what the next session actually does.
    import subprocess, sys as _sys
    code = ("import triggerkit.models as M;"
            "M.load_model(%r)" % (str(model_path),))
    try:
        r = subprocess.run([_sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            tail = (r.stderr or "").strip().splitlines()
            raise RuntimeError(tail[-1] if tail else "unknown error")
    except BaseException as e:
        print("=" * 70)
        print(f"WARNING: the model was saved to {model_path} but CANNOT be reloaded.")
        print(f"         reason: {e}")
        if ckpt_path is not None:
            print(f"         the weights-only checkpoint at {ckpt_path} is still usable.")
        print("         The weights are fine; it is the architecture that will not")
        print("         deserialize. Fix the custom layer before relying on this file.")
        print("=" * 70)
        return False
    return True


class TriggerChain:
  """A trigger chain: stages added one after the other on the waveform of the camera, compiled into one Keras model, then trained, calibrated and measured.

  A chain is built in this order::

      chain = TriggerChain(gamma_files, nsb_files)
      chain.add_stage("fadc")                                  # raw pixels -> the 432 patches, 8 bit
      chain.add_stage("tdscan", eps_xy=1, eps_t=2)
      chain.add_stage("global_max_pooling_2d")                 # the largest score of the camera
      threshold = chain.add_stage("threshold", init_tau=8.1)
      chain.compile_chain()                                    # or compile_chain(model_path=...) to reload a saved model

  and used with :meth:`train_chain`, :meth:`find_threshold_for_target_rate`, :meth:`compute_statistics` and :meth:`show_trigger_chain`.
  :func:`triggerkit.models.base.build_chain` builds such a chain from a model body (the TDSCAN, a CNN) in one call.

  Attributes worth knowing: ``model`` (the Keras model, after :meth:`compile_chain`), ``geom`` (the camera geometry of the files), ``num_pixels``, ``num_samples``
  (what the model takes), ``file_num_samples`` (what the files hold), ``sampling_rate_hz`` (250 MHz) and ``window_size`` (the duration of ``num_samples``, in seconds).
  Only the SST-1M camera (DigiCam) is supported.
  """

  def __init__(self, simtel_path, simtel_nsb_path=None, num_samples=None, datacube_samples=None):
    """``simtel_path`` / ``simtel_nsb_path``: a path or a list/tuple of paths (``str`` or
    ``pathlib.Path``). Both are stored as lists of ``str``; the NSB list may be empty.

    ``num_samples``: number of time samples the model takes as input. ``None`` (default)
    uses the datacube length of the files. A smaller value builds a chain that sees only
    a window of the datacube; the window is cut by :class:`triggerkit.cascade.TriggerCascade`
    (``windows=``). Such a chain cannot read the files itself (training, statistics,
    threshold search raise), since it would not know which samples to take.

    ``datacube_samples``: the samples per event the data pipeline DELIVERS, when that is not the length stored in the first file. Only for simulated gammas merged on real
    noise (:class:`triggerkit.data.RealNoise`): the files hold 82 samples, the merged events have the 50 of the real data (``real_noise.n_samples``)."""
    self.simtel_path = normalize_files(simtel_path, name="simtel_path")
    self.simtel_nsb_path = normalize_files(simtel_nsb_path, name="simtel_nsb_path")
    # the geometry is read from the first gamma file (else the first NSB file)
    probe_files = self.simtel_path or self.simtel_nsb_path
    if not probe_files:
        raise ValueError("TriggerChain needs at least one gamma (simtel_path) or NSB (simtel_nsb_path) file.")
    first_path = probe_files[0]

    # Use as a context manager so the geometry-probe file (and its underlying
    # ctapipe/h5py handle) is always released, even though we only read the
    # first event and `break` out early -- previously this leaked one open
    # file handle per TriggerChain construction (see FileOpenerCTAO's
    # __enter__/__exit__; there is no public close(), only _close()).
    with FileOpenerCTAO(first_path) as src:
        self.camera_name = src.camera_name
        self.geom = src.geom
        self.last_geom = self.geom
        self.tel_ids = src.tel_ids
        self.stages = []
        self.event_stats = []
        self.event_stats_nsb = []
        # from the geometry get the number of pixels
        self.num_pixels = self.geom.n_pixels
        # from a datacube get the number of samples
        for tel_ids_list, wf_list, wf1_list, dl0_list, dl1_list, true_image_list, _peak_time_list, pedestal_per_sample_list, event_stat_list, _ in src:
            if len(wf_list) > 0:
                # print(wf_list[0].shape)
                self.num_samples = wf_list[0].shape[1]
                break
    if not hasattr(self, 'num_samples'):
        raise ValueError("Could not determine number of samples from the simtel file.")
    # datacube length in the files; num_samples is what the model takes as input
    if datacube_samples is not None:
        self.num_samples = int(datacube_samples)
    self.file_num_samples = int(self.num_samples)
    if num_samples is not None:
        num_samples = int(num_samples)
        if not 1 <= num_samples <= self.file_num_samples:
            raise ValueError(
                f"num_samples={num_samples} must be between 1 and the datacube length of "
                f"the files ({self.file_num_samples}).")
        self.num_samples = num_samples
    # open the necessary file depending on the camera type to get the sampling rate
    if self.camera_name == "DigiCam" or self.camera_name == "DigiCam_R0Alpha":
        self.sampling_rate_hz = 250e6  # 250 MHz for sst1m
    else:
        raise ValueError(f"Unsupported camera {self.camera_name}: only SST-1M (DigiCam) is supported")
    self.window_size = (1.0 / self.sampling_rate_hz) * self.num_samples  # in seconds
    self.input_layer = keras.Input(shape=(self.num_pixels, self.num_samples), dtype="uint16", name="waveform")
    self.input_baseline = keras.Input(shape=(self.num_pixels,), dtype="int32", name="pedestal")
    self.last_layer = self.input_layer
    # input_baseline is only wired into the graph by the "fadc" stage; track
    # that explicitly instead of inferring it from camera_name (see
    # compile_chain / compile_chain_autoencoder), so any camera/chain that
    # skips fadc gets a single-input model instead of a Keras "inputs not
    # connected to outputs" error.
    self._baseline_connected = False

  def _require_full_datacube(self):
    """Raise if the chain takes fewer samples than the files hold (``num_samples=``).

    Every method that reads the files itself needs the whole datacube: with a shorter
    input it would not know which samples to keep, and a reshape would succeed silently
    while mixing samples of different pixels.
    """
    if self.num_samples != self.file_num_samples:
        raise ValueError(
            f"this chain takes {self.num_samples} samples but the files hold "
            f"{self.file_num_samples}; it cannot read the files itself. Feed it through "
            "triggerkit.cascade.TriggerCascade with a window of that length.")

  def _reshape_waveform(self, wf):
    """(-1, num_pixels, num_samples) view of a raw waveform batch read from the files."""
    self._require_full_datacube()
    if isinstance(wf, np.ndarray):
        return wf.reshape(-1, self.num_pixels, self.num_samples)
    return keras_ops.reshape(wf, (-1, self.num_pixels, self.num_samples))

  def model_inputs(self):
    """Keras inputs of a model built on this chain, as ``Model(inputs=...)`` wants them.

    One input (the waveform) unless a ``fadc`` stage actually wired the baseline
    in -- exactly what ``compile_chain`` does. Anything that builds an auxiliary
    model (calibration, filter selection, training score models) must use this
    rather than guess from the camera name: Keras rejects an input that is not
    connected to the outputs.
    """
    if self._baseline_connected:
        return [self.input_layer, self.input_baseline]
    return self.input_layer

  def pack_model_inputs(self, wf, ped):
    """Arrange a (waveform, pedestal) batch like :meth:`model_inputs` expects."""
    return (wf, ped) if self._baseline_connected else wf

  def add_stage(self, stage_name, **kwargs):
    """Add one stage after the last one and return its layer (for the three plain Keras stages, the output tensor).

    ``stage_name`` and the keywords it reads (any other keyword is ignored):

    ``"fadc"``
        pedestal subtraction, sum of the 3 pixels of each patch, clip to 0-255. It makes the pedestal a second input of the model.
    ``"digital_sum"``
        the sums over the neighbours of each patch; ``mode`` (default ``"patch7"``), ``threshold_flower``.
    ``"tdscan"``
        the TDSCAN; ``eps_xy`` (rings of neighbours, default 1), ``eps_t`` (samples on each side, default 1), ``filters``, ``share_neighbors``, ``initializer``,
        ``quantize_step``, ``overflow_mode``, ``quantization_mode``, ``rescale_shift``, ``pad_value``, ``fake_quant_accumulators``, ``neighbor_reduce`` (``"sum"``, the default, ``"max"``: the max of each ring instead of its sum, TDSCAN-max, ``"or"``: the bitwise OR of the codes of each ring, TDSCAN-or, or ``"msb_or"``: the MSB-select OR, an approximation of the max) and the penalties
        ``mean_penalty_lambda`` / ``mean_penalty_target`` / ``std_penalty_lambda`` / ``std_penalty_target``. ``quantize``, ``word_bits`` and ``frac_bits`` are refused.
    ``"score_quantizer"``
        ``edges``: the bin edges of the quantizer.
    ``"shift"``
        ``value`` (or ``shift``), ``quantize_step``, ``overflow_mode``, ``quantization_mode``.
    ``"moving_average"``
        ``window_size`` (default 3 samples).
    ``"threshold"``
        the trainable threshold; ``init_tau`` (default 10), ``temp``, ``binary_output`` (also ``binary`` or ``hard``), ``comparison`` (default ``"gt"``), ``inclusive``.
    ``"global_max_pooling_2d"``, ``"rescaling"`` (``scale``, default 1/255), ``"train_softmax_pooling_2d"`` (``beta``, ``reduce_channels``)
        the Keras layers of those names.
    ``"or_merge"``
        ``branches``: at least two branch outputs, merged by a logical OR (see :meth:`branch_point`).

    ``"dbscan"`` raises ``NotImplementedError``; an unknown name raises ``ValueError``.
    """
    if stage_name == "digital_sum":
        mode = kwargs.get('mode', 'patch7')
        threshold_flower = kwargs.get('threshold_flower', None)
        neighbors = DigitalSumChannelList(self.camera_name)
        digital_sum_layer = DigitalSum(input_geometry=self.last_geom, neighbors=neighbors, mode=mode, threshold_flower=threshold_flower)
        self.last_layer = digital_sum_layer(self.last_layer)
        self.last_geom = digital_sum_layer.output_geometry
        return digital_sum_layer
    elif stage_name == "tdscan":
        eps_xy = kwargs.get('eps_xy', 1)
        eps_t = kwargs.get('eps_t', 1)
        filters = kwargs.get('filters', 1)
        share_neighbors = kwargs.get('share_neighbors', True)
        quantize_step = kwargs.get('quantize_step', None)
        overflow_mode = kwargs.get('overflow_mode', 'AP_SAT')
        quantization_mode = kwargs.get('quantization_mode', 'AP_TRN')
        rescale_shift = kwargs.get('rescale_shift', 0)
        pad_value = kwargs.get('pad_value', 0.0)
        fake_quant_accumulators = kwargs.get('fake_quant_accumulators', False)
        mean_penalty_lambda = kwargs.get('mean_penalty_lambda', 0.0)
        mean_penalty_target = kwargs.get('mean_penalty_target', 0.0)
        std_penalty_lambda = kwargs.get('std_penalty_lambda', 0.0)
        std_penalty_target = kwargs.get('std_penalty_target', 0.0)
        neighbor_reduce = kwargs.get('neighbor_reduce', 'sum')
        if kwargs.get('quantize', None) is not None:
            raise ValueError("TDSCAN no longer accepts 'quantize'. Use quantize_step with an explicit 'input' qspec.")
        if kwargs.get('frac_bits', None) is not None or kwargs.get('word_bits', None) is not None:
            raise ValueError("TDSCAN no longer accepts 'word_bits'/'frac_bits'. Use quantize_step with explicit qspecs.")
        initializer = kwargs.get('initializer', keras.initializers.RandomNormal(mean=1.0, stddev=0.5))
        neighbors = getTDSCANNeighbors(eps_xy=eps_xy, camera_name=self.camera_name, n_pixels=self.num_pixels)
        tdscan_layer = TDSCAN(neighbors, eps_t=eps_t, eps_xy=eps_xy, filters=filters, share_neighbors=share_neighbors, input_geometry=self.last_geom, quantize_step=quantize_step, overflow_mode=overflow_mode, quantization_mode=quantization_mode, rescale_shift=rescale_shift, pad_value=pad_value, fake_quant_accumulators=fake_quant_accumulators, mean_penalty_lambda=mean_penalty_lambda, mean_penalty_target=mean_penalty_target, std_penalty_lambda=std_penalty_lambda, std_penalty_target=std_penalty_target, initializer=initializer, neighbor_reduce=neighbor_reduce)
        self.last_layer = tdscan_layer(self.last_layer)
        self.last_geom = tdscan_layer.output_geometry
        return tdscan_layer
    elif stage_name == "dbscan":
        raise NotImplementedError("DBSCAN stage is not implemented yet in TriggerChain.")
    elif stage_name == "fadc":
        neighbors = FADCList()
        baseline_layer = FADC(input_geometry=self.last_geom,digi_sum_channel_list=neighbors)
        self.last_geom = baseline_layer.output_geometry
        self.last_layer = baseline_layer([self.last_layer, self.input_baseline])
        self._baseline_connected = True
        return baseline_layer
    elif stage_name == "moving_average":
        window_size = kwargs.get('window_size', 3)
        moving_avg_layer = TemporalMovingAverage(input_geometry=self.last_geom, window_size=window_size)
        self.last_layer = moving_avg_layer(self.last_layer)
        self.last_geom = moving_avg_layer.output_geometry
        return moving_avg_layer
    elif stage_name == "shift":
        value = kwargs.get('value', kwargs.get('shift', 0.0))
        quantize_step = kwargs.get('quantize_step', None)
        overflow_mode = kwargs.get('overflow_mode', 'AP_WRAP')
        quantization_mode = kwargs.get('quantization_mode', 'AP_TRN')
        shift_layer = Shift(
            input_geometry=self.last_geom,
            value=value,
            quantize_step=quantize_step,
            overflow_mode=overflow_mode,
            quantization_mode=quantization_mode,
        )
        self.last_layer = shift_layer(self.last_layer)
        self.last_geom = shift_layer.output_geometry
        return shift_layer
    elif stage_name == "score_quantizer":
        edges = kwargs.get('edges', None)
        score_quantizer_layer = ScoreQuantizer(
            input_geometry=self.last_geom,
            edges=edges,
        )
        self.last_layer = score_quantizer_layer(self.last_layer)
        self.last_geom = score_quantizer_layer.output_geometry
        return score_quantizer_layer
    elif stage_name == "threshold":
        init_tau = kwargs.get('init_tau', 10)
        temp = kwargs.get('temp', 1.0)
        binary_output = kwargs.get('binary_output', kwargs.get('binary', kwargs.get('hard', False)))
        comparison = kwargs.get('comparison', 'gt')
        inclusive = kwargs.get('inclusive', None)
        trainable_threshold_layer = TrainableThreshold(
            input_geometry=self.last_geom,
            init_tau=init_tau,
            temp=temp,
            binary_output=binary_output,
            comparison=comparison,
            inclusive=inclusive,
        )
        self.last_layer = trainable_threshold_layer(self.last_layer)
        self.last_geom = trainable_threshold_layer.output_geometry
        return trainable_threshold_layer
    elif stage_name == "global_max_pooling_2d":
        self.last_layer = keras.layers.GlobalMaxPooling2D()(self.last_layer)
        return self.last_layer
    elif stage_name == "rescaling":
        scale = kwargs.get('scale', 1./255)
        self.last_layer = keras.layers.Rescaling(scale)(self.last_layer)
        return self.last_layer
    elif stage_name == "train_softmax_pooling_2d":
        beta = kwargs.get('beta', 5.0)
        reduce_channels = kwargs.get('reduce_channels', False)
        train_softmax_pooling_layer = TrainSoftMaxPool2D(beta=beta, reduce_channels=reduce_channels)
        self.last_layer = train_softmax_pooling_layer(self.last_layer)
        return train_softmax_pooling_layer
    elif stage_name == "or_merge":
        # Combine several parallel branches with a (soft) logical OR. Unlike the
        # other stages this one does not extend the single ``last_layer`` cursor;
        # it consumes a list of branch outputs (the per-branch threshold layers'
        # outputs) and replaces ``last_layer`` with the merged fire signal.
        branches = kwargs.get('branches', None)
        if not branches or len(branches) < 2:
            raise ValueError("or_merge requires 'branches' with at least two branch outputs.")
        or_merge_layer = OrMerge(input_geometry=self.last_geom)
        self.last_layer = or_merge_layer(list(branches))
        # Geometry is event-level past the pooling/threshold; keep whatever the
        # branches carried (they share it) so downstream code has a value.
        self.last_geom = or_merge_layer.output_geometry
        return or_merge_layer
    else:
        raise ValueError(f"Unknown stage name: {stage_name}")

  def branch_point(self):
    """Snapshot the current build cursor so a new branch can start from here.

    Returns an opaque token capturing ``(last_layer, last_geom)``. Build one
    branch with the usual ``add_stage`` calls, then ``restore_branch_point(tok)``
    to rewind the cursor and build the next branch from the same tensor. This is
    the only supported way to build the parallel branches an ``or_merge`` later
    combines; nothing else in the chain branches.
    """
    return (self.last_layer, self.last_geom)

  def restore_branch_point(self, token):
    """Rewind the build cursor to a snapshot from ``branch_point``."""
    self.last_layer, self.last_geom = token
    return self.last_layer

    
  def compile_chain(self,
                    loss=None,
                    optimizer=None,
                    model_path:str=None,
                    trust_legacy_history:bool=False
                    ):
    """Make ``self.model`` from the stages added so far and compile it, or reload a saved model.

    ``model_path``: when the file exists, the model is LOADED from it (the stages added before are not used) together with its training history
    (``<name>_history.json`` next to it), and nothing else is done; when it does not exist, the model is built from the stages.
    ``trust_legacy_history``: also read an old ``_history.npy`` (a pickle: loading it can run code, so it is ignored by default).

    ``loss``: default a binary cross-entropy, on a probability when the chain ends with a threshold or an OR, on a logit otherwise.
    ``optimizer``: default Adam with a learning rate of 1e-3. The metrics are the gamma recall and the accuracy.
    """
    self.model_path = model_path
    if self.model_path is not None and os.path.exists(self.model_path):
        print(f"Loading model from {self.model_path}...")
        # Register every triggerkit custom class first (CNN bodies, losses,
        # metrics...): the dict below only covers the original trigger stages.
        from triggerkit.models import register_custom_objects
        register_custom_objects()
        self.model = keras.models.load_model(self.model_path, custom_objects={
            'TDSCAN': TDSCAN,
            'TrainableThreshold': TrainableThreshold,
            'FADC': FADC,
            'DigitalSum': DigitalSum,
            'TemporalMovingAverage': TemporalMovingAverage,
            'TrainSoftMaxPool2D': TrainSoftMaxPool2D,
            'Shift': Shift,
            'ScoreQuantizer': ScoreQuantizer,
            'OrMerge': OrMerge,
            'RateConstrainedBCE': RateConstrainedBCE,
            'NSBRateHz': NSBRateHz,
            'TauMetric': TauMetric,
            'TDSCANMetric': TDSCANMetric,
            'FixedPointConstraint': FixedPointConstraint,
        })
        # Saving trained model to trained_models/trigger_chain_stats_baselinesubstractor_tdscan11_threshold0_model.keras...
        # Saving training history to trained_models/trigger_chain_stats_baselinesubstractor_tdscan11_threshold0_history.json...
        # load the training-history sidecar if it exists (JSON; never unpickled by default)
        stem = self.model_path.replace("_model.keras", "")
        history = None
        if os.path.exists(stem + "_history.json"):
            history = load_history(stem + "_history.json")
        elif os.path.exists(stem + "_history.npy"):
            if trust_legacy_history:
                history = load_legacy_npy_history(stem + "_history.npy")
            else:
                print(f"Ignoring legacy history {stem}_history.npy: it is a pickle, and loading it "
                      "can execute code. Pass trust_legacy_history=True if you made this file.")
        if history is not None:
            self.model.history = keras.callbacks.History()
            self.model.history.history = history
        # a reloaded model decides whether the pedestal is an input, not the stages added before
        self._baseline_connected = len(self.model.inputs) == 2
        self.model.summary()
        return
    # input_baseline is a real Keras input only when the "fadc" stage wired it
    # in; otherwise Keras rejects it as disconnected ("inputs not connected
    # to outputs").
    if not self._baseline_connected:
        self.model = keras.Model(
            inputs=self.input_layer,
            outputs=self.last_layer
        )
    else:
        self.model = keras.Model(
            inputs=[self.input_layer, self.input_baseline],
            outputs=self.last_layer
        )

    if loss is None:
        # Plain Binary Cross Entropy; trigger-rate tuning is handled later from
        # the saved pre-threshold score distribution.
        # A chain ending in a TrainableThreshold / OrMerge already outputs a
        # probability (sigmoid or 0/1 bit): applying from_logits=True would take
        # a second sigmoid and distort the loss.
        outputs_probability = isinstance(self.model.layers[-1], (TrainableThreshold, OrMerge))
        loss = keras.losses.BinaryCrossentropy(
            from_logits=not outputs_probability, label_smoothing=0.0)
    
    # pass over each layer and show the weight of tdscan and trainable threhsold taking into account the quantization if enabled
    for layer in self.model.layers:
        if isinstance(layer, TDSCAN):
            print(f"Layer {layer.name} is a TDSCAN layer with quantization {layer.quantize_step}.")
            # get the weights and quantize them if quantization is enabled
            weights = layer.get_flat_weights()
            print(f"Original weights: {weights}")
        elif isinstance(layer, TrainableThreshold):
            print(f"Layer {layer.name} is a TrainableThreshold layer.")
            weights = np.array(layer.get_weights()).flatten()
            print(f"Original tau weight: {weights}")
    
    if optimizer is None:
        optimizer = keras.optimizers.Adam(
            learning_rate=1e-3
        )
    
    self.model.summary()
    print("Compiling model...")
    self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=[keras.metrics.Recall(name="gamma_recall"),
                    keras.metrics.BinaryAccuracy(name="accuracy"),
            # NSBRateHz(window_size_sec=self.window_size, name="nsb_hz", hard=True),
            # TauMetric(self.model.get_layer("trainable_threshold"), name="tau"),
            ])

  def _get_last_trainable_threshold_layer(self):
    if not hasattr(self, "model") or self.model is None:
        return None
    threshold_layers = [
        layer for layer in self.model.layers
        if isinstance(layer, TrainableThreshold)
    ]
    if not threshold_layers:
        return None
    return threshold_layers[-1]

  def compile_chain_autoencoder(self, optimizer=None, loss=None, metrics=None):
    # ensure model exists
    """Compile the chain for a reconstruction instead of a trigger decision: the model is built from the stages if it does not exist yet, the loss defaults to
    :class:`~triggerkit.training.losses.ReconstructionMSE` and the metric to :class:`~triggerkit.training.losses.ReconstructionMSEMetric`. See :meth:`train_chain_autoencoder`.
    """
    if not hasattr(self, "model") or self.model is None:
        if not self._baseline_connected:
            self.model = keras.Model(
                inputs=self.input_layer,
                outputs=self.last_layer
            )
        else:
            self.model = keras.Model(
                inputs=[self.input_layer, self.input_baseline],
                outputs=self.last_layer
            )

    # Registered (serializable) classes: nested functions here made every saved
    # autoencoder model impossible to reload.
    from triggerkit.training.losses import ReconstructionMSE, ReconstructionMSEMetric
    if loss is None:
        loss = ReconstructionMSE()
    if metrics is None:
        metrics = [ReconstructionMSEMetric()]

    if optimizer is None:
        optimizer = (
            self.model.optimizer
            if hasattr(self.model, "optimizer") and self.model.optimizer is not None
            else keras.optimizers.Adam(learning_rate=1e-3)
        )

    print("Compiling autoencoder model...")
    self.model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )

  def plot_train_history(self):
    """Show the curves of the training history of ``self.model`` (the loss and the other logged values, with their validation curve when there is one), in a window."""
    if self.model is None:
        print("Model is not trained yet.")
        return
    # check if history exist
    if not hasattr(self.model, 'history'):
        print("No training history found.")
        return
    
    history = self.model.history
    hist = history.history
    # Plot only what the compiled model actually logged (nsb_hz is optional).
    panels = [
        ("gamma_recall", "Model Gamma Recall", "Gamma Recall"),
        ("nsb_hz", "Model NSB Rate Hz (hard)", "NSB Rate Hz"),
    ]
    panels = [p for p in panels if p[0] in hist]
    if panels:
        plt.figure(figsize=(12, 4 * len(panels)))
        for i, (key, title, ylabel) in enumerate(panels, start=1):
            plt.subplot(len(panels), 1, i)
            plt.plot(hist[key])
            legend = ['Train']
            if f"val_{key}" in hist:
                plt.plot(hist[f"val_{key}"])
                legend.append('Validation')
            plt.title(title)
            plt.ylabel(ylabel)
            plt.xlabel('Epoch')
            plt.legend(legend, loc='upper left')
        plt.tight_layout()
        plt.show()
        plt.close()
    # print the loss values
    plt.figure(figsize=(12, 4))
    plt.plot(hist['loss'])
    legend = ['Train']
    if 'val_loss' in hist:
        plt.plot(hist['val_loss'])
        legend.append('Validation')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(legend, loc='upper left')
    plt.tight_layout()
    plt.show()
    plt.close()

  def train_chain(
        self,
        epochs=100,
        batch_size=4096,
        percent_validation=0.2,
        n_pe_max_train = None,
        n_pe_max_val = None,
        n_pe_min_train = None,
        n_pe_min_val = None,
        tel_id_only = 1,
        max_gamma_samples_train=None,
        max_gamma_samples_val=None,
        max_nsb_samples_train=None,
        max_nsb_samples_val=None,
        load_ram=True,
        output_folder="trained_models",
        base_name="trigger_chain",
        callbacks=None,
        verbose=1,
        dataset=None,
        count_samples=False,
    ):

    # check the folder exist
    """Train ``self.model`` (after :meth:`compile_chain`) and save it. Returns the Keras ``History`` (``None`` if the training was interrupted before the end of ``fit``).

    ``dataset``: a :class:`~triggerkit.data.dataset.TriggerDataset`. It decides everything about the data (files, split, caps, n_pe cuts, weighting, rotations), and the
    arguments ``batch_size`` to ``load_ram`` below are then NOT used. Without it, a default dataset is made from the files of the chain with those arguments
    (seed 1337): ``batch_size``, ``percent_validation``, ``n_pe_min_train`` / ``n_pe_max_train`` / ``n_pe_min_val`` / ``n_pe_max_val`` (the gammas kept),
    ``tel_id_only``, ``max_gamma_samples_*`` / ``max_nsb_samples_*`` (caps per split) and ``load_ram``. No n_pe cut by default, as ``TriggerDataset``
    (before 0.3.0 the default was ``n_pe_max_train = n_pe_max_val = 350``: pass them to train as before).

    With ``TriggerDataset(npe_weighting=...)`` the label given to the loss is ``features["npe_channels"]``, ``(B, 4)``: use a weighted loss.

    ``epochs``, ``callbacks`` (yours; the chain adds its own: a weights checkpoint per epoch, the TDSCAN controller, a gradient logger), ``verbose``.
    ``count_samples``: print the number of gammas and NSB of each split before training; it reads the whole dataset once more.

    Written in ``output_folder``, under names made of ``base_name`` and the stages of the chain: ``..._weights_only.weights.h5`` after every epoch,
    ``..._model.keras`` at the end (checked to load again) and ``..._history.json``. Ctrl+C stops after the current epoch; the full model is then NOT saved,
    the weights of the last epoch are.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Dataset source of truth. When no TriggerDataset is passed, build the
    # default one from this chain's files + the legacy per-split kwargs, so
    # existing callers keep working unchanged. A caller wanting cross-validation
    # folds, augmentation, or auxiliary targets builds a TriggerDataset itself
    # and passes it in.
    if dataset is None:
        from triggerkit.data.dataset import TriggerDataset
        dataset = TriggerDataset(
            self.simtel_path, self.simtel_nsb_path,
            batch_size=batch_size,
            tel_id_only=tel_id_only,
            n_pe_min_train=n_pe_min_train,
            n_pe_max_train=n_pe_max_train,
            n_pe_min_val=n_pe_min_val,
            n_pe_max_val=n_pe_max_val,
            max_gamma_samples_train=max_gamma_samples_train,
            max_gamma_samples_val=max_gamma_samples_val,
            max_nsb_samples_train=max_nsb_samples_train,
            max_nsb_samples_val=max_nsb_samples_val,
            load_ram=load_ram,
            percent_validation=percent_validation,
            seed=1337,
        )

    # copy: never append our internal callbacks to the caller's own list
    callbacks = [] if callbacks is None else list(callbacks)

    # Graceful Ctrl+C: finish current epoch then stop (skip full-model save to avoid crashes).
    stop_flags = {"requested": False}
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _request_stop(signum, frame):
        if not stop_flags["requested"]:
            print("\nCtrl+C detected: will stop after current epoch and save the model...")
        stop_flags["requested"] = True

    class _GracefulStopCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if stop_flags["requested"]:
                print("Stopping requested by user; ending training after this epoch.")
                self.model.stop_training = True
    # by type, not by the literal name "tdscan": a second chain built in the same
    # process names its layer "tdscan_1", "tdscan_2", ...
    for tdscan_layer in (l for l in self.model.layers if isinstance(l, TDSCAN)):
        callbacks.append(TDSCANController.TDSCANController(
            tdscan_layer=tdscan_layer,
            model=self.model
        ))

    # Always keep a safe checkpoint at the end of each epoch (weights only to reduce size/fragility).
    ckpt_path = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="weights_only.weights.h5")
    ckpt_cb = keras.callbacks.ModelCheckpoint(
        filepath=ckpt_path,
        save_weights_only=True,
        save_freq="epoch"
    )
    callbacks.append(ckpt_cb)

    callbacks.append(_GracefulStopCallback())

    # train_ds / val_ds already come from the TriggerDataset above (val_ds may be None).
    # Match dataset inputs to model signature (waveform only vs waveform+pedestal)
    expects_baseline = True
    try:
        expects_baseline = len(self.model.inputs) == 2
    except Exception:
        pass
    if not expects_baseline:
        print("Model expects 1 input; using waveform only (ignoring pedestal).")


    def pack(features, label):
        wf  = features["waveform"]
        ped = features["pedestal"]

        # Match model dtypes (optional but recommended)
        wf  = tf.cast(wf, tf.uint16)
        ped = tf.cast(ped, tf.int32)

        # Force exactly the ranks/shapes the model expects
        wf  = self._reshape_waveform(wf)  # -> (B,1296,50)
        ped = tf.reshape(ped, (-1, self.num_pixels))                   # -> (B,1296)

        # with TriggerDataset(npe_weighting=...) the label is the (B, 4) npe_channels (label, weights, zone flag), read by a weighted loss/metric
        if "npe_channels" in features:
            label = features["npe_channels"]
        if expects_baseline:
            return (wf, ped), label
        return wf, label

    def pack_numpy(features, label, rng):
        """``pack`` on a numpy batch (the loader of the other backends)."""
        wf = self._reshape_waveform(np.asarray(features["waveform"], dtype=np.uint16))
        ped = np.asarray(features["pedestal"], dtype=np.int32).reshape(-1, self.num_pixels)
        if "npe_channels" in features:
            label = features["npe_channels"]
        return ((wf, ped) if expects_baseline else wf), label

    print("Loading training and validation datasets into memory...")
    # The numpy loader (a keras.utils.PyDataset), under every backend: nothing here needs TensorFlow. It reads the split into RAM; the cases it does not cover yet
    # (a streamed split, a gate, a window aligned on a trigger) still go through the tf.data pipeline below, which needs the TensorFlow backend.
    from triggerkit.data.keras_dataset import train_val_batches

    try:
        train_ds_waveform, val_ds_waveform = train_val_batches(dataset, pack=pack_numpy)
    except NotImplementedError as not_covered:
        if keras.backend.backend() != "tensorflow":
            raise
        print(f"{not_covered}: the tf.data pipeline is used (TensorFlow only).")
        train_ds, val_ds = dataset.train_val_datasets()
        train_ds_waveform = train_ds.map(pack, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds_waveform = (
            val_ds.map(pack, num_parallel_calls=tf.data.AUTOTUNE) if val_ds is not None else None
        )
    print("Datasets loaded.")
    # print the size of each dataset and distribution of labels
    def print_dataset_info(ds, name):
        total = 0
        gamma_count = 0
        nsb_count = 0
        for _, label in ds:
            # labels come batched; flatten to handle vector shapes safely
            lbl = np.asarray(keras_ops.convert_to_numpy(label))
            if getattr(dataset, "npe_weighting", None) is not None:
                lbl = lbl[..., 0]                      # npe_channels: the label is channel 0
            lbl = lbl.ravel()
            total += lbl.size
            gamma_count += np.count_nonzero(lbl == 1)
            nsb_count += np.count_nonzero(lbl == 0)
        print(f"{name} dataset: {total} samples, {gamma_count} gamma, {nsb_count} nsb")
    # Counting streams the whole dataset once more before training starts (a
    # full extra read pass when load_ram=False), so it is opt-in.
    if count_samples:
        print_dataset_info(train_ds_waveform, "Training")
        if val_ds_waveform is not None:
            print_dataset_info(val_ds_waveform, "Validation")
    if val_ds_waveform is None:
        print("No validation split (percent_validation=0 or empty fold).")

    print("Starting training...")
    history = None
    # Register signal handler for graceful stop.
    signal.signal(signal.SIGINT, _request_stop)
    try:
        # with tf.device(f"/GPU:{use_gpu}" if use_gpu is not None else "/CPU:0"):
        history = self.model.fit(
            train_ds_waveform,
            validation_data=val_ds_waveform,
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose
        )
    except KeyboardInterrupt:
        print("Training interrupted immediately by user; proceeding to save current model state...")
        # if the model contains a tdscan layer, print the weights of the tdscan layer
        for layer in self.model.layers:
            if isinstance(layer, TDSCAN):
                layer.print_hexagonal_kernel()
                print(layer.get_flat_weights())
            if isinstance(layer, TrainableThreshold):
                tau = layer.tau.numpy()
                print(f"TrainableThreshold layer tau: {tau}")
            sys.stdout.flush()
    finally:
        # Temporarily ignore further Ctrl+C during save to prevent corruption.
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        # Save full model only if no Ctrl+C was requested; otherwise rely on checkpoint to avoid possible crashes.
        if not stop_flags["requested"]:
            save_path_model = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="model.keras")
            print(f"Saving trained model to {save_path_model}...")
            try:
                self.model.save(save_path_model)
                _verify_model_reloads(save_path_model, ckpt_path)
            except Exception as e:                    # a save that fails must not hide the error of the training this `finally` belongs to, but it must be seen
                print(f"Full model save failed with error '{e}'. A weights-only checkpoint is available at {ckpt_path}")
                warnings.warn(f"the trained model was NOT saved to {save_path_model} ({type(e).__name__}: {e}); the weights-only checkpoint is {ckpt_path}", RuntimeWarning, stacklevel=2)
        else:
            print(f"Skip full-model save because Ctrl+C was requested. Latest weights are in {ckpt_path}")

        history_dict = None
        if history is not None:
            history_dict = history.history
        elif hasattr(self.model, "history") and hasattr(self.model.history, "history"):
            history_dict = self.model.history.history

        if history_dict is not None:
            save_path_history = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="history.json")
            print(f"Saving training history to {save_path_history}...")
            save_history(save_path_history, history_dict)
        else:
            print("No training history available to save.")

        # Restore original handler after saving.
        signal.signal(signal.SIGINT, previous_sigint)
    
    # pass over each layer and if it is TDSCAN print the weights, or TrainableThreshold print tau
    for layer in self.model.layers:
        if isinstance(layer, TDSCAN):
            # Quantized-to-grid weights: the effective values used by the
            # deployed integer inference path (matches the ring_weights qspec).
            print("Quantized (grid) weights:")
            layer.print_hexagonal_kernel(quantized=True)
            print(layer.get_flat_quantized_weights())
        if isinstance(layer, TrainableThreshold):
            tau = layer.tau.numpy()
            print(f"TrainableThreshold layer tau: {tau}")
    return history
  

  ## second version to train the chain using a AutoEncoder like approach
  # in this cases, there is no threshold, we give a datacube to the model and we try to make the output the closer possible to the true_image of the event.
  # be carefull, the model return a datacube (50, 1296) but the true_image is (1296,) so we need to summ the datacube over the time axis to have the same shape as the true_image, and then we can compute the loss between the output and the true_image.
  def train_chain_autoencoder(
        self,
        epochs=100,
        batch_size=32,
        percent_validation=0.2,
        n_pe_max_train = None,
        n_pe_max_val = None,
        n_pe_min_train = None,
        n_pe_min_val = None,
        tel_id_only = 1,
        max_gamma_samples_train=None,
        max_gamma_samples_val=None,
        max_nsb_samples_train=None,
        max_nsb_samples_val=None,
        load_ram=True,
        output_folder="trained_models",
        base_name="trigger_chain",
        callbacks=None
    ):
    # check the folder exist
    """Train the chain to reproduce the true image of each event (photoelectrons per pixel of the input; zeros for the NSB) instead of a label, after
    :meth:`compile_chain_autoencoder`. The arguments are those of :meth:`train_chain`, without ``dataset``, ``verbose`` and ``count_samples``: the files of the chain are read directly
    (no n_pe cut by default; 350 before 0.3.0).
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # compile (if not already)
    self.compile_chain_autoencoder()

    # normalize file lists
    gamma_files = (
        [self.simtel_path]
        if isinstance(self.simtel_path, str)
        else list(self.simtel_path)
    )
    # Autoencoder training uses ONLY gamma files; NSB is intentionally ignored.
    nsb_files = []

    percent_validation = max(0.0, min(1.0, percent_validation))
    num_files = len(gamma_files)
    num_val_files = int(num_files * percent_validation)

    # num_val_files == 0 must not slice with [:-0] (that is EMPTY, not "all").
    gamma_files_train = gamma_files[:-num_val_files] if num_val_files > 0 else gamma_files
    gamma_files_val = gamma_files[-num_val_files:] if num_val_files > 0 else []

    # --------------------------------------------------------------
    # Dataset builder for autoencoder
    # --------------------------------------------------------------
    self._require_full_datacube()

    def _normalize_waveform(arr):
        wf = np.asarray(arr)
        if wf.ndim == 3:
            wf = wf[0]
        if wf.ndim != 2:
            return None
        # handle transposed waveforms
        if wf.shape == (self.num_samples, self.num_pixels):
            wf = wf.T
        if wf.shape != (self.num_pixels, self.num_samples):
            return None
        return wf

    def _normalize_pedestal(ped):
        if ped is None:
            return np.zeros(self.num_pixels, dtype=np.int32)
        ped_arr = np.asarray(ped, dtype=np.int32)
        if ped_arr.shape != (self.num_pixels,):
            return np.zeros(self.num_pixels, dtype=np.int32)
        return ped_arr

    def _normalize_true_image(img, is_nsb=False):
        if img is None:
            if is_nsb:
                return np.zeros(self.num_pixels, dtype=np.float32)
            return None
        img_arr = np.asarray(img, dtype=np.float32).reshape(-1)
        if img_arr.shape[0] != self.num_pixels:
            if is_nsb:
                return np.zeros(self.num_pixels, dtype=np.float32)
            return None
        return img_arr

    def _passes_n_pe_filter(stats, n_pe_min, n_pe_max):
        if n_pe_min is None and n_pe_max is None:
            return True
        if stats is None:
            return False
        n_pe = stats.get("n_pe", None)
        if n_pe is None:
            return False
        if n_pe_max is not None and not (n_pe < n_pe_max):
            return False
        if n_pe_min is not None and not (n_pe > n_pe_min):
            return False
        return True

    def _iter_samples(files, label, max_samples, n_pe_min=None, n_pe_max=None):
        count = 0
        for simtel_file in files:
            with AsyncFileOpenerProcess(simtel_file) as fo:
                for (
                    tel_ids_list, wf_r0_list, wf_r1_list, _, _, true_image_list,
                    _peak_time_list, pedestal_per_sample_list, event_stat_list, _
                ) in fo:
                    if not event_stat_list:
                        continue

                    # prefer r0 if available, else r1
                    wf_list = wf_r0_list if wf_r0_list is not None and len(wf_r0_list) > 0 else wf_r1_list
                    if wf_list is None or len(wf_list) == 0:
                        continue

                    # guard against length mismatches
                    n = min(
                        len(tel_ids_list),
                        len(wf_list),
                        len(pedestal_per_sample_list),
                        len(event_stat_list),
                        len(true_image_list)
                    )
                    if n <= 0:
                        continue

                    for i in range(n):
                        tel_id = int(tel_ids_list[i])
                        if tel_id_only is not None and tel_id != int(tel_id_only):
                            continue

                        stats = event_stat_list[i] if i < len(event_stat_list) else None
                        if label == 1 and not _passes_n_pe_filter(stats, n_pe_min, n_pe_max):
                            continue

                        wf = _normalize_waveform(wf_list[i])
                        if wf is None:
                            continue

                        ped = _normalize_pedestal(pedestal_per_sample_list[i] if i < len(pedestal_per_sample_list) else None)
                        true_img = _normalize_true_image(true_image_list[i] if i < len(true_image_list) else None, is_nsb=(label == 0))
                        if true_img is None:
                            continue

                        features = {
                            "waveform": wf.astype(np.uint16),
                            "pedestal": ped.astype(np.int32),
                        }
                        yield features, true_img.astype(np.float32)

                        count += 1
                        if max_samples is not None and count >= int(max_samples):
                            return

    def _load_samples(files, label, max_samples, n_pe_min=None, n_pe_max=None):
        wf_list = []
        ped_list = []
        y_list = []
        for feats, y in _iter_samples(files, label, max_samples, n_pe_min, n_pe_max):
            wf_list.append(feats["waveform"])
            ped_list.append(feats["pedestal"])
            y_list.append(y)
        if not wf_list:
            return None
        wf_arr = np.stack(wf_list, axis=0)
        ped_arr = np.stack(ped_list, axis=0)
        y_arr = np.stack(y_list, axis=0)
        return wf_arr, ped_arr, y_arr

    def _build_dataset(gamma_files, nsb_files, max_gamma_samples, max_nsb_samples, n_pe_min, n_pe_max, shuffle, allow_empty=False):
        feat_spec = {
            "waveform": tf.TensorSpec(shape=(self.num_pixels, self.num_samples), dtype=tf.uint16),
            "pedestal": tf.TensorSpec(shape=(self.num_pixels,), dtype=tf.int32),
        }
        label_spec = tf.TensorSpec(shape=(self.num_pixels,), dtype=tf.float32)

        if load_ram:
            parts = []
            if gamma_files:
                gamma_data = _load_samples(gamma_files, 1, max_gamma_samples, n_pe_min, n_pe_max)
                if gamma_data is not None:
                    parts.append(gamma_data)
            if nsb_files:
                nsb_data = _load_samples(nsb_files, 0, max_nsb_samples, None, None)
                if nsb_data is not None:
                    parts.append(nsb_data)

            if not parts:
                if allow_empty:
                    return None
                raise ValueError("No samples loaded for autoencoder training. Check input files or filters.")

            wf_all = np.concatenate([p[0] for p in parts], axis=0)
            ped_all = np.concatenate([p[1] for p in parts], axis=0)
            y_all = np.concatenate([p[2] for p in parts], axis=0)

            ds = tf.data.Dataset.from_tensor_slices(({"waveform": wf_all, "pedestal": ped_all}, y_all))
        else:
            if not gamma_files and not nsb_files:
                if allow_empty:
                    return None
                raise ValueError("No input files provided for autoencoder training.")
            def gen():
                for item in _iter_samples(gamma_files, 1, max_gamma_samples, n_pe_min, n_pe_max):
                    yield item
                for item in _iter_samples(nsb_files, 0, max_nsb_samples, None, None):
                    yield item
            ds = tf.data.Dataset.from_generator(gen, output_signature=(feat_spec, label_spec))

        if shuffle:
            ds = ds.shuffle(10_000, reshuffle_each_iteration=True)

        ds = ds.batch(batch_size, drop_remainder=False)
        return ds.prefetch(tf.data.AUTOTUNE)

    # Match dataset inputs to model signature (waveform only vs waveform+pedestal)
    expects_baseline = True
    try:
        expects_baseline = len(self.model.inputs) == 2
    except Exception:
        pass
    if not expects_baseline:
        print("Model expects 1 input; using waveform only (ignoring pedestal).")

    def pack(features, y_true):
        wf  = tf.cast(features["waveform"], tf.uint16)
        ped = tf.cast(features["pedestal"], tf.int32)

        wf  = self._reshape_waveform(wf)
        ped = tf.reshape(ped, (-1, self.num_pixels))
        y   = tf.reshape(tf.cast(y_true, tf.float32), (-1, self.num_pixels))

        if expects_baseline:
            return (wf, ped), y
        return wf, y

    print("Preparing training and validation datasets...")
    train_ds = _build_dataset(
        gamma_files_train,
        nsb_files,
        max_gamma_samples_train,
        None,
        n_pe_min_train,
        n_pe_max_train,
        shuffle=True,
        allow_empty=False
    ).map(pack, num_parallel_calls=tf.data.AUTOTUNE)

    val_ds = _build_dataset(
        gamma_files_val,
        nsb_files,
        max_gamma_samples_val,
        None,
        n_pe_min_val,
        n_pe_max_val,
        shuffle=False,
        allow_empty=True
    )
    if val_ds is not None:
        val_ds = val_ds.map(pack, num_parallel_calls=tf.data.AUTOTUNE)

    callbacks = [] if callbacks is None else list(callbacks)

    # Graceful Ctrl+C: finish current epoch then stop (skip full-model save to avoid crashes).
    stop_flags = {"requested": False}
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _request_stop(signum, frame):
        if not stop_flags["requested"]:
            print("\nCtrl+C detected: will stop after current epoch and save the model...")
        stop_flags["requested"] = True

    class _GracefulStopCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if stop_flags["requested"]:
                print("Stopping requested by user; ending training after this epoch.")
                self.model.stop_training = True

    # by type, not by the literal name "tdscan": a second chain built in the same
    # process names its layer "tdscan_1", "tdscan_2", ...
    for tdscan_layer in (l for l in self.model.layers if isinstance(l, TDSCAN)):
        callbacks.append(TDSCANController.TDSCANController(
            tdscan_layer=tdscan_layer,
            model=self.model
        ))

    # Always keep a safe checkpoint at the end of each epoch (weights only to reduce size/fragility).
    ckpt_path = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="weights_only.weights.h5")
    ckpt_cb = keras.callbacks.ModelCheckpoint(
        filepath=ckpt_path,
        save_weights_only=True,
        save_freq="epoch"
    )
    callbacks.append(ckpt_cb)
    callbacks.append(_GracefulStopCallback())

    print("Starting autoencoder training...")
    history = None
    signal.signal(signal.SIGINT, _request_stop)
    try:
        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
    except KeyboardInterrupt:
        print("Training interrupted immediately by user; proceeding to save current model state...")
        for layer in self.model.layers:
            if isinstance(layer, TDSCAN):
                layer.print_hexagonal_kernel()
                print(layer.get_flat_weights())
            if isinstance(layer, TrainableThreshold):
                tau = layer.tau.numpy()
                print(f"TrainableThreshold layer tau: {tau}")
            sys.stdout.flush()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        if not stop_flags["requested"]:
            save_path_model = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="model.keras")
            print(f"Saving trained model to {save_path_model}...")
            try:
                self.model.save(save_path_model)
                _verify_model_reloads(save_path_model, ckpt_path)
            except Exception as e:                    # a save that fails must not hide the error of the training this `finally` belongs to, but it must be seen
                print(f"Full model save failed with error '{e}'. A weights-only checkpoint is available at {ckpt_path}")
                warnings.warn(f"the trained model was NOT saved to {save_path_model} ({type(e).__name__}: {e}); the weights-only checkpoint is {ckpt_path}", RuntimeWarning, stacklevel=2)
        else:
            print(f"Skip full-model save because Ctrl+C was requested. Latest weights are in {ckpt_path}")

        history_dict = None
        if history is not None:
            history_dict = history.history
        elif hasattr(self.model, "history") and hasattr(self.model.history, "history"):
            history_dict = self.model.history.history

        if history_dict is not None:
            save_path_history = self.generate_output_filename(folder=output_folder, base_name=base_name, suffix="history.json")
            print(f"Saving training history to {save_path_history}...")
            save_history(save_path_history, history_dict)
        else:
            print("No training history available to save.")

        signal.signal(signal.SIGINT, previous_sigint)

    # Print key layer params after training
    for layer in self.model.layers:
        if isinstance(layer, TDSCAN):
            layer.print_hexagonal_kernel()
            print(layer.get_flat_weights())
        if isinstance(layer, TrainableThreshold):
            tau = layer.tau.numpy()
            print(f"TrainableThreshold layer tau: {tau}")
    return history

  # apply inferene of the model on the given simtel files
  # give the overall efficiency and nsb rate
  def compute_statistics(self, base_name="gamma", folder="",
                         batch_size=4096,
                         tel_id_only=1,
                         nsb_roll_copies=0,
                         nsb_skip_original_events=False,
                         ignore_errors=True,
                         folds=None,
                         sim=None,
                         events=None,
                         overwrite=None,
                         window=None,
                         align_with=None,
                         observe=None,
                         trig_time="rising",
                         description="",
                         ):
    """Run the chain on the events of one or several folds and write one statistics file (format ``stats_v2``).

    Every event is read once and written once (``/events``); each fold then scores it (``/scores``): see
    :mod:`triggerkit.Statistics.H5StatsWriter` for the layout and :class:`triggerkit.Statistics.stats_file.StatsFile` to read it.

    ``ignore_errors`` (default True): a file that cannot be opened is left out of the read and of the denominators; a file the reader fails on part way counts only what was read
    (``/skipped_files``, ``StatsFile.skipped_files()``, and a warning). With False the first unreadable file raises ``FileReadError`` before its group of folds is read.

    ``folds`` is a list of :class:`triggerkit.augment.Fold` (rotations, rolled NSB, other conditions: ``make_rotation_folds``,
    ``make_condition_folds``). Each one reads the :class:`~triggerkit.data.simulation.Simulation` it carries (default: ``sim``) and the
    event types of its ``events`` budget ``{type: events asked for}`` (``None`` = all); its shower transform turns gammas, protons and
    muons alike, its NSB transform only the NSB. Folds that read the same files are streamed once together.

    ``folds=None`` is the plain run: one fold named ``"all"`` over ``sim`` (default: this chain's own gamma and NSB files), reading
    ``events`` (default: every type of ``sim``, all its events).

    ``overwrite``: True replaces an existing statistics file, False aborts, None asks on the terminal (and raises ``FileExistsError``
    when there is none, e.g. a batch job).

    ``description``: free text saying what this run tests; it goes in the file next to the run's ``uuid`` and the date and time (always
    recorded), see ``StatsFile.description``. The identifier is also kept in ``self.last_stats_uuid``, the file in ``self.last_stats_path``.
    The file stores no threshold and no rate: the scores are saved before the threshold and it is chosen when the file is read.

    ``window`` (``Window(length, offset)``, ``Fixed`` or ``Full``; see :mod:`triggerkit.alignment`) is what this chain is given of
    every event: its ``num_samples`` must be the window's length. A chain that follows a trigger is given ``Window`` around the trigger time:
    the sources that are not aligned yet (``align_with`` an upstream chain built for the samples it ``observe`` s) are aligned on the fly, a
    NSB that is ``align="given"`` is cut around its trigger sample. The events the upstream chain does not fire on are read and counted
    but not run through the chain: they have the lowest score (``GATED_OUT_SCORE``) / decision 0, and ``passed_gate`` is 0. The time an event
    spans (``window_sec`` of the file) is the observed window of the upstream chain (``align_with.window_size``); a NSB made by a trigger
    (``made_by`` with ``rate_hz``) keeps that rate in ``/sources``, and the reader turns the fraction of its events that fire into a rate.
    """
    from triggerkit.alignment import window_length, plan_sources
    from triggerkit.data.real_noise import RealNoise
    from triggerkit.data.simulation import PARTICLES, Simulation, denominators_by_file, kept_denominators
    from triggerkit.Statistics.H5StatsWriter import GATED_OUT_SCORE, PARTICLE_CODES
    PARTICLE_NAMES = {code: name for name, code in PARTICLE_CODES.items()}
    if nsb_skip_original_events and int(nsb_roll_copies) <= 0:
        raise ValueError(
            "nsb_skip_original_events=True with nsb_roll_copies=0 yields NO NSB "
            "events (the originals are skipped and no rolled copies are made). "
            "Set nsb_skip_original_events=False, or nsb_roll_copies>=1.")

    own_sim = sim if sim is not None else Simulation.from_lists(self.simtel_path, self.simtel_nsb_path)
    if folds is None:
        plain_events = dict(events) if events is not None else {p: None for p in own_sim.sources}
        identity = np.arange(self.num_pixels)
        folds = [_PlainFold(own_sim, plain_events, identity)]
    else:
        folds = list(folds)
        if not folds:
            raise ValueError("folds is an empty list.")
        print(f"Cross-validation: {len(folds)} folds -> {[f.name for f in folds]}")

    # name -> (fold, simulation, events budget)
    fold_plan = []
    for f in folds:
        f_sim = f.sources if f.sources is not None else own_sim
        f_events = f.events if f.events is not None else (dict(events) if events is not None else {p: None for p in f_sim.sources})
        missing = [p for p in f_events if p not in f_sim]
        if missing:
            raise ValueError(f"fold {f.name!r} asks for {missing} but its Simulation has no such source.")
        fold_plan.append((f, f_sim, f_events))

    if window is not None:
        want = window_length(window, self.file_num_samples)
        if want != self.num_samples:
            raise ValueError(f"window gives {want} samples but this chain takes {self.num_samples}: build it with "
                             f"TriggerChain(..., num_samples={want}).")
    elif align_with is not None:
        raise ValueError("align_with needs a window: window=Window(length, offset)")
    if window is not None and hasattr(window, "start"):
        # the time shifts of the folds move the waveform of the WHOLE datacube, the window is cut afterwards: a shift only pulls samples the
        # files do not have (the repeated edge sample) into the window when it is larger than the margin the window leaves on that side
        left, right = window.start, self.file_num_samples - (window.start + window.length)
        for f in fold_plan:
            for what, shift in (("shower", f[0].shower_time_shift), ("nsb", f[0].nsb_time_shift)):
                if (shift > 0 and shift > left) or (shift < 0 and -shift > right):
                    raise ValueError(f"fold {f[0].name!r}: a {what} time shift of {shift} samples would put repeated edge samples in the window "
                                     f"{window} (it leaves {left} real samples before and {right} after it).")
    stats_window_sec = align_with.window_size if align_with is not None else self.window_size

    # Shared SimTelTFDatasetConfig kwargs -- everything EXCEPT the per-type event caps, filled in per group below.
    base_cfg_kwargs = dict(
        batch_size=batch_size,
        shuffle_samples=False,
        sample_shuffle_buffer=10000,
        seed=1337,
        load_ram=False, # too much data to load in ram
        # The files are read in the order given, type after type, with no shuffle and no round-robin: the events a type's budget keeps are then the
        # first ones of its own files, whatever the other types read beside it. With one shared shuffle and one random interleave over every
        # type's files, the 200 000 gammas of a run depended on the NSB files of that run and two chains with different NSB sets could not be
        # compared event by event. (Training keeps the shuffle: it wants mixed batches.)
        shuffle_files=False,
        interleave_files=False,
        waveform_level="r0",
        gamma_tel_id_only=tel_id_only,
        # Evaluate on everything
        gamma_n_pe_max=None,
        gamma_n_pe_min=None,
        gamma_skip_if_missing_n_pe=True,
        include_event_features=True,
        emit_file_index=True,
        event_feature_keys=STATS_EVENT_FLOAT_KEYS,
        nsb_skip_original_events=nsb_skip_original_events,
        nsb_roll_copies=nsb_roll_copies,
        nsb_roll_axis=1,

        repeat=False,

        ignore_errors=ignore_errors
    )

    # Match dataset inputs to model signature (waveform only vs waveform+pedestal)
    expects_baseline = True
    try:
        expects_baseline = len(self.model.inputs) == 2
    except Exception:
        pass
    if not expects_baseline:
        print("Model expects 1 input; using waveform only (ignoring pedestal).")

    def edge_hold_shift(wf, shift):
        """Shift ``wf`` (B,P,S) along the time axis by ``shift`` samples (static
        python int), filling the vacated region with a REPEAT of that trace's own
        boundary sample -- not a circular wrap, not a flat constant.

        A circular roll splices the (usually unrelated) tail onto the front; a
        flat/median fill glues in a value disconnected from the real edge sample.
        Both manufacture a fake edge sharp enough for TDSCAN's differencing
        kernel to fire on: measured on real NSB, roll/median-fill inflate the
        trigger rate ~20-25x at a frozen tau (46 kHz -> ~1-1.2 MHz for shift=5).
        Repeating the boundary sample instead has ZERO derivative where it's
        inserted, so the kernel sees nothing there; measured rate at shift=5 is
        45 kHz, indistinguishable from unshifted (46 kHz). See [[tdscan-edge-blindspot]].
        """
        if shift == 0:
            return wf
        # A shift >= the trace length would build a wider trace than the model
        # expects; shifting by the full length already repeats the edge sample.
        n_samples = wf.shape[-1]
        if n_samples is not None:
            shift = max(-n_samples, min(n_samples, shift))
        # numpy: the batch is a numpy array (the statistics read their batches without tf.data)
        if shift > 0:
            return np.concatenate([np.repeat(wf[:, :, 0:1], shift, axis=2), wf[:, :, :-shift]], axis=2)
        s = -shift
        return np.concatenate([wf[:, :, s:], np.repeat(wf[:, :, -1:], s, axis=2)], axis=2)

    def base_pack(features, label):
        """Decode ONE raw batch (dtype casts/reshapes, scalar extras) -- shared by every fold that reads the same source files.
        Fold-specific reindex/time-shift is applied afterwards, per fold, by apply_fold_transform, which lets several folds share
        a single read+decode pass over the same data."""
        wf  = np.asarray(features["waveform"], dtype=np.uint16)
        ped = np.asarray(features["pedestal"], dtype=np.int32)

        # with a window the chain takes fewer samples than the files hold: the whole datacube is read here, the window is cut later
        wf  = (wf.reshape(-1, self.num_pixels, self.file_num_samples) if window is not None else self._reshape_waveform(wf))
        ped = ped.reshape(-1, self.num_pixels)

        y   = np.asarray(label, dtype=np.int32).reshape(-1)

        extra = {
            "event_id":   np.asarray(features["event_id"], dtype=np.int64).reshape(-1),
            "tel_id":     np.asarray(features["tel_id"], dtype=np.int32).reshape(-1),
            "file_index": np.asarray(features["file_index"], dtype=np.int32).reshape(-1),
            "n_pe":       np.asarray(features["n_pe"], dtype=np.float32).reshape(-1),
        }
        for key in STATS_EVENT_FLOAT_KEYS:
            extra[key] = np.asarray(features[key], dtype=np.float32).reshape(-1)
        return wf, ped, y, extra

    def apply_fold_transform(wf, ped, y, reindex, si, ni, sts, nts):
        """One fold's own reindex + edge-hold time-shift, applied to a batch already decoded by base_pack (numpy arrays).

        The shower transform (``si``, ``sts``) is applied to every shower row (gamma, proton, muon: label != 0), the NSB one
        (``ni``, ``nts``) to the NSB rows. The pedestal is reindexed with the waveform (the baseline rotates with the camera).
        """
        is_shower = y != 0
        if reindex:
            sel = np.where(is_shower[:, None], si[None, :], ni[None, :])  # (B, P)
            rows = np.arange(len(y))[:, None]
            wf  = wf[rows, sel]                                          # (B, P, S): out[b, p] = in[b, sel[b, p]]
            ped = ped[rows, sel]

        # Per-class temporal shift (waveform only -- the pedestal has no time axis), see edge_hold_shift.
        if sts or nts:
            wf_s = edge_hold_shift(wf, sts)
            wf_n = edge_hold_shift(wf, nts)
            wf = np.where(is_shower[:, None, None], wf_s, wf_n)

        return wf, ped

    # --- One-time setup (shared by every fold) -------------------------------
    # Use the last TrainableThreshold layer when several thresholds exist -- but only when it is the chain's decision point. In an OR
    # chain several branches each end in a threshold and an OrMerge combines them, so no single threshold's score is the trigger; the
    # decision is then the OR of the branches' own threshold decisions (chain_fired in run_model).
    is_or_chain = isinstance(self.model.layers[-1], OrMerge)
    threshold_layer = None if is_or_chain else self._get_last_trainable_threshold_layer()
    if is_or_chain:
        print("OR chain detected: trigger = OR of the branches' threshold decisions; "
              "per-branch pre-threshold scores are not logged.")
    if threshold_layer is not None:
        try:
            tau = float(threshold_layer.tau.numpy())
            print(f"Using tau={tau:.6f} from layer '{threshold_layer.name}' (trigger = its comparison of the score with tau)")
        except Exception:
            tau = None
    else:
        tau = None
    # try to get the TDSCAN weights
    try:
        tdscan_layer = next(l for l in self.model.layers if isinstance(l, TDSCAN))
        if tdscan_layer.share_neighbors:
            kernel_rings = tdscan_layer.kernel_rings.numpy().flatten()
            print(f"TDSCAN weights (shared by ring):")
            print(f"Kernel rings: {kernel_rings}")
        else:
            kernel = tdscan_layer.kernel.numpy().flatten()
            print(f"TDSCAN weights (independent neighbors):")
            print(f"Kernel: {kernel}")
    except Exception:
        pass

    def _compiled_forward():
        """``(predict, thresholds)`` or ``None``: one COMPILED call of the chain per batch, ``predict(inputs)`` -> numpy ``[output, score in front of each threshold]``.

        The chain used to be called layer by layer for every batch and fold (an eager call, whose fixed cost per call was about 40 % of a statistics run), and the
        score was read back from an attribute the threshold layer wrote. Here the scores are outputs of a model whose predict function is compiled once. No XLA
        (``jit_compile=False``): the graph runs the kernels of the eager call, so the scores are the same numbers. ``None`` when the chain is not a Keras functional
        model whose thresholds can be read this way (a test double, a hand-made model): the eager call is used then.
        """
        if not isinstance(self.model, keras.Model):       # an object that wraps the model and wants to be CALLED (a recorder in a test): its own call is used
            return None
        try:
            last = self.model.layers[-1]
            if threshold_layer is not None:
                thresholds = [threshold_layer]
            elif isinstance(last, OrMerge):
                inputs = last.input if isinstance(last.input, (list, tuple)) else [last.input]
                by_output = {id(layer.output): layer for layer in self.model.layers if isinstance(layer, TrainableThreshold)}
                thresholds = [by_output.get(id(x)) for x in inputs]
                if any(t is None for t in thresholds):
                    thresholds = []                   # a branch that does not end with a threshold: decided on the output (as chain_fired)
            else:
                thresholds = []
            output = self.model.output
            if isinstance(output, dict):
                output = next(iter(output.values()))
            elif isinstance(output, (list, tuple)):
                output = output[0]
            forward = keras.Model(self.model.inputs, [output] + [t.input for t in thresholds])
            forward.compile(jit_compile=False)
            return forward.predict_on_batch, thresholds
        except Exception as exc:
            print(f"The chain is called eagerly (no compiled forward: {type(exc).__name__}: {exc})")
            return None

    compiled = _compiled_forward()

    def _decided(threshold, score):
        """The threshold's own comparison of ``score`` (numpy float32) with its tau: what ``TrainableThreshold.hard_decision`` computes."""
        tau32 = np.float32(threshold.tau.numpy())
        return score >= tau32 if threshold.comparison == "ge" else score > tau32

    def run_model(wf, ped):
        """The chain on a batch: ``(pre-threshold score or None, hard decision uint8)`` per event."""
        if compiled is not None:
            return _run_model_compiled(wf, ped)
        with CHAIN_LOCK:                                # the scores are attributes of the layers, written by this call
            return _run_model_locked(wf, ped)

    def _run_model_compiled(wf, ped):
        predict, thresholds = compiled
        outputs = predict([wf, ped] if expects_baseline else wf)
        outputs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
        n = len(wf)
        scores = [np.asarray(score, dtype=np.float32).reshape(n, -1) for score in outputs[1:]]
        if threshold_layer is not None:
            pre_threshold_score_np = scores[0].max(axis=1)                      # the event score: the max over patches, samples and filters
            if tau is not None:
                return pre_threshold_score_np, _decided(threshold_layer, pre_threshold_score_np).astype(np.uint8)
            return pre_threshold_score_np, _decided(threshold_layer, scores[0]).any(axis=1).astype(np.uint8)
        if thresholds:                                                          # an OR chain: one of its branches' thresholds passed
            fired = np.zeros(n, dtype=bool)
            for threshold, score in zip(thresholds, scores):
                fired |= _decided(threshold, score).any(axis=1)
            return None, fired.astype(np.uint8)
        return None, (np.asarray(outputs[0], dtype=np.float32).reshape(n, -1).max(axis=1) > 0.5).astype(np.uint8)      # no threshold: output > 0.5

    def _run_model_locked(wf, ped):
        inp = (wf, ped) if expects_baseline else wf
        out = self.model(inp, training=False)
        pre_threshold_score_np = None
        trigger_ref_np = None
        if threshold_layer is not None:
            score_tensor = getattr(threshold_layer, "last_score", None)
            if score_tensor is not None:
                score_tensor = self._collapse_scores_to_event_scores(score_tensor)
                pre_threshold_score_np = np.asarray(keras_ops.convert_to_numpy(score_tensor)).astype(np.float32)
                if tau is not None:
                    if hasattr(threshold_layer, "hard_decision"):
                        trigger_ref_np = np.asarray(keras_ops.convert_to_numpy(threshold_layer.hard_decision(pre_threshold_score_np))).astype(np.uint8)
                    else:
                        trigger_ref_np = (pre_threshold_score_np > float(tau)).astype(np.uint8)
        if trigger_ref_np is None:
            trigger_ref_np = chain_fired(self.model, out).astype(np.uint8)       # an OR chain: one of its branches' thresholds passed (no threshold: output > 0.5)
        return pre_threshold_score_np, trigger_ref_np

    trigger_chain_info = self.generate_chain_list()
    out_h5_path = self.generate_output_filename(folder, base_name=base_name)

    # Graceful Ctrl+C: finish current batch then discard partial stats.
    stop_flags = {"requested": False, "interrupted": False}
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _request_stop(signum, frame):
        if stop_flags["requested"]:
            print("\nSignal received again; exiting immediately.")
            raise KeyboardInterrupt
        label = "Ctrl+C" if signum == signal.SIGINT else "SIGTERM"
        print(f"\n{label} detected: will stop after current batch and delete partial statistics file...")
        stop_flags["requested"] = True

    # check if the file already exists
    if os.path.exists(out_h5_path):
        if overwrite is None:
            if not sys.stdin or not sys.stdin.isatty():
                raise FileExistsError(
                    f"{out_h5_path} already exists and there is no terminal to ask; "
                    "pass overwrite=True or overwrite=False.")
            overwrite = builtins.input(
                f"File {out_h5_path} already exists. Overwrite? (y/n): ").lower() == 'y'
        if not overwrite:
            print("Aborting statistics computation.")
            return

    print(f"Writing statistics to {out_h5_path}...")
    print(f"Trigger chain info: {self._format_chain_for_log(trigger_chain_info)}")
    writer = H5StatsWriter(
        out_h5_path,
        trigger_chain=trigger_chain_info,
        camera_name=getattr(self, "camera_name", "unknown"),
        compression="lzf",
        chunk_rows=200_000,
        description=description,
    )
    self.last_stats_path, self.last_stats_uuid = out_h5_path, writer.uuid
    print(f"Run {writer.uuid}")
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    trig_rate = None
    writer_closed = False   # still False at exit after an error -> partial file
    all_stats = {}          # per-fold stats dict, keyed by fold name
    total_events = 0
    all_files = []          # every source file of every group, /events/file indexes it

    try:
        # Group the folds that read the IDENTICAL files, e.g. all the rotation / time-shift folds of one condition, so that source is
        # streamed and decoded from disk ONCE per group, instead of once per fold. Model inference still runs once per fold per batch
        # (each fold's reindex/shift can change the score). A fold with its own Simulation (another condition) gets its own pass.
        groups = {}  # source key -> list of fold_plan entries
        group_order = []
        for entry in fold_plan:
            _, f_sim, _ = entry
            key = tuple((p, tuple(f_sim.files(p))) for p in PARTICLES if p in f_sim)
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(entry)
        # /sources holds ONE row of denominators per (condition, type): two groups of folds that read different files of a type under the same condition (or
        # both with none) would only fail when the second group writes its row, after every event was read. Refused now. (Two groups that read different
        # types, e.g. gamma + NSB and protons, both without a condition, write different rows: allowed.)
        seen_sources = {}
        for key in group_order:
            read = [p for p in PARTICLES if any(p in e for _, _, e in groups[key])]
            for condition in {f.condition for f, _, _ in groups[key]}:
                for p in read:
                    if (condition, p) in seen_sources and seen_sources[(condition, p)] != key:
                        # two groups that read the same files of a type read them TWICE (duplicated events), and /sources can describe the source only once
                        raise ValueError(f"two groups of folds read {p} under the same condition {condition!r} (the same files or different ones): give each set of files its own condition "
                                         "(Fold(..., condition=...)); the statistics file keeps one set of denominators per condition and type")
                    seen_sources[(condition, p)] = key

        def new_accum(budget):
            return {"read": {}, "trig": {}, "budget": dict(budget), "score_chunks": {0: [], 1: []}, "roc_auc": float("nan")}

        for group_key in group_order:
            entries = groups[group_key]
            group_sim = entries[0][1]
            nsb_made_by = (getattr(group_sim["nsb"], "made_by", None) or {}) if "nsb" in group_sim else {}
            # the time one NSB event stands for in the log: a NSB made by a trigger at rate_hz is one event per 1 / rate_hz, with or without a window
            # (the rule of StatsFile.nsb_window_sec, which reads the same rate_hz from /sources: the returned rate and the file's agree)
            group_nsb_window = 1.0 / nsb_made_by["rate_hz"] if nsb_made_by.get("rate_hz") else stats_window_sec
            names_in_group = [f.name for f, _, _ in entries]
            conditions = {f.condition for f, _, _ in entries}
            if len(conditions) > 1:
                raise ValueError(f"folds {names_in_group} read the same files but name different conditions {sorted(map(str, conditions))}.")
            condition = next(iter(conditions))

            # Types read by this group: the union of its folds'; the dataset-level cap of a type is the LARGEST budget among the folds
            # that read it (None, i.e. uncapped, wins): the shared read must run at least as long as the fold that needs the most.
            read_types = [p for p in PARTICLES if any(p in e for _, _, e in entries)]
            caps = {}
            for p in read_types:
                budgets = [e[p] for _, _, e in entries if p in e]
                caps[p] = None if any(b is None for b in budgets) else max(budgets)

            # The denominators are counted file by file BEFORE the read: a file that cannot be opened stops the run now (ignore_errors=False) or is
            # left out of the read and of the denominators (ignore_errors=True), instead of failing at the end, once every event was read
            by_file, read_files = {}, {}
            for p in read_types:
                source = group_sim[p]
                if isinstance(source, RealNoise):            # a pool of real events, counted as a whole (loaded here: a file that cannot be read fails now)
                    source.written()
                    by_file[p], read_files[p] = None, list(group_sim.files(p))
                    continue
                by_file[p] = denominators_by_file(source, tel_id_only if p != "nsb" else None, ignore_errors=ignore_errors)
                for path, reason in by_file[p]["failed"]:
                    warnings.warn(f"ignore_errors=True: {p} file {path!r} cannot be opened ({reason}): it is not read and not counted in the denominators",
                                  RuntimeWarning, stacklevel=2)
                    writer.add_skipped_file(condition, p, path, events_read=0, reason=reason)
                read_files[p] = [path for path, _, _ in by_file[p]["rows"]]
                if not read_files[p]:                          # nothing readable for a type that was asked for: zeros would read as measured efficiencies and rates
                    from triggerkit.FileIO.AsyncFileOpener import FileReadError
                    raise FileReadError(f"none of the {len(by_file[p]['failed'])} {p} file(s) can be opened ({by_file[p]['failed'][0][1] if by_file[p]['failed'] else 'no file'}): nothing to count for this type")

            cfg = SimTelTFDatasetConfig(
                max_gamma_samples_total=caps.get("gamma"),
                max_nsb_samples_total=caps.get("nsb"),
                max_samples_by_label={PARTICLES[p]: caps[p] for p in ("proton", "muon") if p in caps and caps[p] is not None},
                real_noise=group_sim["nsb"] if "nsb" in group_sim and isinstance(group_sim["nsb"], RealNoise) else None,
                **base_cfg_kwargs,
            )

            print(f"\n=== group [{', '.join(names_in_group)}] "
                  f"({len(entries)} fold(s) sharing one read pass; budget {caps}) ===")
            for p in read_types:
                files = read_files[p]
                print(f"    source: {p}={len(files)} file(s)" + (f" [{files[0]}, ...]" if files else ""))

            # Register every fold of the group up front and precompute its own reindex once
            fold_setup = []  # (fold, fold_idx, reindex, si, ni, sts, nts, events budget)
            accum = {}
            for f, _, f_events in entries:
                fold_idx = writer.begin_fold(f.name, f.config, condition=f.condition, budget=f_events)
                accum[f.name] = new_accum(f_events)
                reindex = bool((f.shower_index != np.arange(self.num_pixels)).any() or (f.nsb_index != np.arange(self.num_pixels)).any())
                si = np.asarray(f.shower_index, dtype=np.int64) if reindex else None
                ni = np.asarray(f.nsb_index, dtype=np.int64) if reindex else None
                fold_setup.append((f, fold_idx, reindex, si, ni, f.shower_time_shift, f.nsb_time_shift, f_events))

            stats_dataset = SimTelTFDataset(
                gamma_files=read_files.get("gamma", []),
                nsb_files=read_files.get("nsb", []),
                extra_files={PARTICLES[p]: read_files[p] for p in ("proton", "muon") if p in read_types},
                opener_cls=AsyncFileOpenerProcess,
                config=cfg
            )
            plans = (plan_sources(group_sim, read_types, window=window, align_with=align_with, observe=observe, trig_time=trig_time)
                     if window is not None else None)
            file_offset = len(all_files)
            all_files.extend(stats_dataset.file_list)
            condition_idx = writer.condition_index(condition) if condition is not None else NO_CONDITION
            # numpy batches read from a background thread (no tf.data): the files are read while the chain scores the previous batch
            group_events = 0
            for i_batch, (features, label) in enumerate(prefetch_batches(stats_dataset.numpy_batches())):
                wf0, ped0, y, extra_np = base_pack(features, label)
                y_np = y.astype(np.uint8)
                group_events += len(y_np)
                total_events += len(y_np)

                # 1. which events does each fold keep? Exact per-event truncation, not per-batch: a budget can be crossed mid-batch, so
                # keep only the events up to the position where the running total reaches it (otherwise a fold overshoots its budget
                # by up to one batch, and by an amount that depends on batch_size, which would make two chains run with different
                # batch sizes disagree on "the same" fold).
                keeps = []
                for f, fold_idx, reindex, si, ni, sts, nts, f_events in fold_setup:
                    st = accum[f.name]
                    keep = np.zeros(len(y_np), dtype=bool)
                    for p, cap in f_events.items():
                        code = PARTICLES[p]
                        m = y_np == code
                        if cap is None:
                            keep |= m
                        else:
                            remaining = max(cap - st["read"].get(code, 0), 0)
                            keep |= m & (np.cumsum(m) <= remaining)
                    for code in np.unique(y_np[keep]):
                        n_code = int((y_np[keep] == code).sum())
                        st["read"][int(code)] = st["read"].get(int(code), 0) + n_code
                    keeps.append(keep)
                union = np.logical_or.reduce(keeps) if keeps else np.zeros(len(y_np), dtype=bool)
                if not union.any():
                    if stop_flags["requested"]:
                        stop_flags["interrupted"] = True
                        print("Stopping after current batch as requested; partial stats will be discarded.")
                        break
                    continue

                # 2. the events kept by at least one fold are written ONCE
                cols = {"particle": y_np[union], "condition": np.full(int(union.sum()), condition_idx, dtype=np.uint8),
                        "file": np.where(extra_np["file_index"][union] >= 0, extra_np["file_index"][union] + file_offset, -1),
                        "event_id": extra_np["event_id"][union].astype(np.int64), "tel_id": extra_np["tel_id"][union].astype(np.int32),
                        "n_pe": extra_np["n_pe"][union].astype(np.float32)}
                cols.update({k: extra_np[k][union].astype(np.float32) for k in STATS_EVENT_FLOAT_KEYS})
                rows = writer.append_events(cols)
                row_of = np.full(len(y_np), -1, dtype=np.int64)
                row_of[union] = rows

                # 3. every fold scores its events
                for (f, fold_idx, reindex, si, ni, sts, nts, f_events), keep in zip(fold_setup, keeps):
                    if not keep.any():
                        continue
                    st = accum[f.name]
                    wf, ped = apply_fold_transform(wf0, ped0, y, reindex, si, ni, sts, nts)
                    extra_scores = {}
                    if plans is None:
                        pre_threshold_score_np, trigger_ref_np = run_model(wf, ped)
                        score_keep = None if pre_threshold_score_np is None else pre_threshold_score_np[keep]
                        trigger_keep = trigger_ref_np[keep]
                    else:
                        # the window is cut (or the events are aligned on the upstream trigger) AFTER the fold's own transform, like the
                        # camera would present them; what does not pass the upstream trigger is counted but never reaches the chain
                        rows = np.flatnonzero(keep)
                        wf_np, ped_np, y_rows = wf[rows], ped[rows], y_np[rows]
                        passed = np.zeros(len(rows), dtype=bool)
                        t_trig = np.full(len(rows), -1, dtype=np.int64)
                        start = np.full(len(rows), -1, dtype=np.int64)
                        aligned_wf, aligned_ped, order = [], [], []
                        for code in np.unique(y_rows):
                            idx = np.flatnonzero(y_rows == code)
                            res = plans[PARTICLE_NAMES[int(code)]].apply(wf_np[idx], ped_np[idx])
                            ok = res["passed"]
                            passed[idx[ok]], t_trig[idx[ok]], start[idx[ok]] = True, res["t_trig"][ok], res["start"][ok]
                            aligned_wf.append(res["wf"]); aligned_ped.append(res["ped"]); order.append(idx[ok])
                        score_keep = np.full(len(rows), GATED_OUT_SCORE, dtype=np.float32) if threshold_layer is not None else None
                        trigger_keep = np.zeros(len(rows), dtype=np.uint8)
                        if passed.any():
                            pos = np.concatenate(order)
                            sc, trg = run_model(np.concatenate(aligned_wf), np.concatenate(aligned_ped))
                            trigger_keep[pos] = trg
                            if sc is None:
                                score_keep = None
                            elif score_keep is not None:
                                score_keep[pos] = sc
                        extra_scores = {"passed_gate": passed.astype(np.uint8), "t_trig": t_trig, "window_start": start}

                    for code in np.unique(y_np[keep]):
                        m_keep = y_np[keep] == code
                        st["trig"][int(code)] = st["trig"].get(int(code), 0) + int(np.sum(trigger_keep[m_keep] > 0))
                        if score_keep is not None and int(code) in st["score_chunks"]:
                            st["score_chunks"][int(code)].append(score_keep[m_keep])

                    if score_keep is not None:
                        writer.append_scores(fold_idx, row_of[keep], score=score_keep, **extra_scores)
                    else:
                        writer.append_scores(fold_idx, row_of[keep], decision=trigger_keep, **extra_scores)

                # A plain, always-newline-terminated line -- NOT a \r-based "overwrite in place" trick: this line can be interleaved
                # with a worker subprocess's own stdout/stderr writes, and an unterminated line would let that text glue onto it.
                print(f"[group {i_batch + 1}] events so far: {total_events:,} "
                      f"(this group: {group_events:,})")
                # Full per-fold detail every 20 batches keeps the log readable when many folds share a group.
                if i_batch % 20 == 0:
                    for f, *_ in fold_setup:
                        st = accum[f.name]
                        n_g, n_n = st["read"].get(1, 0), st["read"].get(0, 0)
                        g_eff = st["trig"].get(1, 0) / n_g if n_g > 0 else 0.0
                        n_rate = (st["trig"].get(0, 0) / n_n / group_nsb_window) if n_n > 0 else 0.0
                        if st["score_chunks"][1] and st["score_chunks"][0]:
                            st["roc_auc"] = roc_auc_mann_whitney(
                                np.concatenate(st["score_chunks"][1]), np.concatenate(st["score_chunks"][0])
                            )
                        auc_txt = f"{st['roc_auc']*100:.2f}%" if np.isfinite(st["roc_auc"]) else "NA"
                        others = "".join(f"  {p} {st['trig'].get(PARTICLES[p], 0)}/{st['read'].get(PARTICLES[p], 0)}"
                                         for p in ("proton", "muon") if PARTICLES[p] in st["read"])
                        print(f"  [{f.name}] gamma {st['trig'].get(1, 0)}/{n_g} "
                              f"({g_eff*100:.2f}%)  nsb {st['trig'].get(0, 0)}/{n_n} "
                              f"({n_rate:.1f} Hz)  AUC={auc_txt}{others}")

                if stop_flags["requested"]:
                    stop_flags["interrupted"] = True
                    print("Stopping after current batch as requested; partial stats will be discarded.")
                    break

            if stop_flags["interrupted"]:
                break

            # Denominators of the types this group read: events recorded in the files, showers simulated for them, without what was not read of
            # the files the reader skipped (ignore_errors)
            for p in read_types:
                source = group_sim[p]
                given = source.n_simulated is not None
                made_by = getattr(source, "made_by", None) or {}
                if by_file[p] is None:
                    written, simulated = source.written(), source.simulated()
                else:
                    skipped = {}
                    for path in read_files[p]:
                        skip = stats_dataset.skipped_files.get(path)
                        if skip is not None:
                            skipped[path] = skip["events"]
                            writer.add_skipped_file(condition, p, path, events_read=skip["events"], reason=skip["reason"])
                    if skipped:
                        warnings.warn(f"{len(skipped)} {p} file(s) were not read to their end (ignore_errors=True): what was not read of them is taken "
                                      "out of the denominators (listed in the statistics file, StatsFile.skipped_files())", RuntimeWarning, stacklevel=2)
                    written, simulated = kept_denominators(source, by_file[p], skipped)
                    if simulated is None:
                        warnings.warn(f"no simulated total for {p!r} ({by_file[p]['simulated_error']}): its efficiency per simulated shower is not available.",
                                      RuntimeWarning, stacklevel=2)
                        if made_by.get("rate_hz"):             # a NSB a trigger fired on: its rate still needs its row (simulated 0 = unknown), or the file would say 1 / window_sec while the run used 1 / rate_hz
                            writer.add_source(condition, p, written=written, simulated=0, simulated_given=False, rate_hz=made_by["rate_hz"])
                        continue
                writer.add_source(condition, p, written=written, simulated=simulated, simulated_given=given, rate_hz=made_by.get("rate_hz"))

            for f, fold_idx, *_ in fold_setup:
                st = accum[f.name]
                n_g, n_n = st["read"].get(1, 0), st["read"].get(0, 0)
                gamma_eff = st["trig"].get(1, 0) / n_g if n_g > 0 else 0.0
                nsb_rate_hz = (st["trig"].get(0, 0) / n_n / group_nsb_window) if n_n > 0 else 0.0
                # Exact ROC AUC over the full fold (matches the stats report).
                if st["score_chunks"][1] and st["score_chunks"][0]:
                    st["roc_auc"] = roc_auc_mann_whitney(
                        np.concatenate(st["score_chunks"][1]), np.concatenate(st["score_chunks"][0])
                    )
                roc_auc = st["roc_auc"]
                all_stats[f.name] = {
                    "gamma_total": int(n_g),
                    "gamma_trig": int(st["trig"].get(1, 0)),
                    "gamma_efficiency": gamma_eff,
                    "roc_auc": roc_auc,
                    "nsb_total": int(n_n),
                    "nsb_trig": int(st["trig"].get(0, 0)),
                    "nsb_rate_hz": nsb_rate_hz,
                    "particles": {p: {"read": int(st["read"].get(PARTICLES[p], 0)), "triggered": int(st["trig"].get(PARTICLES[p], 0))}
                                  for p in PARTICLES if PARTICLES[p] in st["read"]},
                }
                print(f"--- fold '{f.name}': eff={gamma_eff*100:.2f}%  "
                      f"NSB rate={nsb_rate_hz:.1f} Hz  "
                      f"AUC={roc_auc*100:.2f}% ---" if np.isfinite(roc_auc)
                      else f"--- fold '{f.name}': eff={gamma_eff*100:.2f}%  NSB rate={nsb_rate_hz:.1f} Hz ---")

        if not stop_flags["interrupted"]:
            writer.set_files(all_files)
            writer.close(window_sec=stats_window_sec)
            writer_closed = True
            first = next(iter(all_stats.values()), {})
            trig_rate = first.get("nsb_rate_hz", 0.0)
            print(f"Wrote {out_h5_path}  ({len(fold_plan)} fold(s))")
            print(f"NSB trigger rate (first fold) = {trig_rate:.1f} Hz")
            print(f"Trigger chain info: {self._format_chain_for_log(trigger_chain_info)}")
    except KeyboardInterrupt:
        stop_flags["interrupted"] = True
        print("Interrupted immediately by user; partial stats will be discarded.")
    finally:
        # Ensure file handles are closed before cleanup.
        if (stop_flags["interrupted"] or not writer_closed):
            writer.abort()                            # closes the handle WITHOUT publishing: a half-written file must never replace the previous result
        # Restore original signal handlers
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)

        # Belt-and-suspenders: terminate any AsyncFileOpenerProcess workers still alive no matter how we got here (graceful stop,
        # exception, or normal completion). Each is a `multiprocessing.Process`; killing the main process does NOT cascade to these on
        # its own. terminate() alone leaves a zombie, join() after terminate() reaps it; escalate to kill() if SIGTERM doesn't land.
        for child in mp.active_children():
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=10)

        # Delete partial file if run was interrupted
        partial_path = writer.path                    # the writer works there and renames it at close(): a previous file of the same name is kept
        if (stop_flags["interrupted"] or not writer_closed) and os.path.exists(partial_path):
            try:
                os.remove(partial_path)
                print(f"Removed partial statistics file: {partial_path}")
            except Exception as e:
                print(f"Could not remove partial statistics file {partial_path}: {e}")

    if stop_flags["interrupted"]:
        print("Statistics computation aborted.")

    # Return per-fold stats. For a plain single-pass run (folds=None) return that one fold's dict directly.
    for st in all_stats.values():
        st["trigger_rate_hz"] = st["nsb_rate_hz"] if trig_rate is not None else None
        st["uuid"] = writer.uuid
    if len(folds) == 1 and isinstance(folds[0], _PlainFold):
        return all_stats.get("all", {})
    return all_stats

  @staticmethod
  def _format_chain_for_log(chain, weight_decimals=4, float_decimals=6):
    """Compact, readable rendering of a trigger-chain config for logging.

    The stored HDF5 keeps the full-precision weights; this only tidies the
    console output by squeezing the (L, R, 1, Cin, Cout) weight tensors down to
    their non-trivial axes and rounding floats.
    """
    def tidy(key, value):
        if key in ("ring_weights", "kernel_weights"):
            try:
                arr = np.round(np.squeeze(np.asarray(value, dtype=float)), weight_decimals)
                return arr.tolist()
            except (TypeError, ValueError):
                return value
        if isinstance(value, float):
            return round(value, float_decimals)
        return value

    pretty = []
    for stage, params in chain:
        try:
            params = {k: tidy(k, v) for k, v in dict(params).items()}
        except (TypeError, ValueError):
            pass
        pretty.append((stage, params))
    return pretty

  @staticmethod
  def _collapse_scores_to_event_scores(score):
    score = keras_ops.cast(score, "float32")
    rank = len(score.shape)

    if rank == 1:
        return keras_ops.reshape(score, (-1,))

    axes = tuple(range(1, rank))
    return keras_ops.reshape(keras_ops.max(score, axis=axes), (-1,))

  def _pick_tau_from_empirical_scores(self, scores, desired_fraction, comparison="gt"):
    # Shared with StatPlotter (single implementation): see
    # triggerkit.Statistics.metrics.pick_threshold_from_scores.
    return pick_threshold_from_scores(scores, desired_fraction, comparison)

  def find_threshold_for_target_rate(self, target_rate_hz, tolerance_hz=2, N_event_esimate_threshold=25_000, batch_size=4096, nsb_skip_original_events=True, nsb_roll_copies=1):
    """Estimate the tau giving ``target_rate_hz`` on NSB events (does NOT assign it).

    Reads telescope 1 (``gamma_tel_id_only=1``, the one telescope of the converted files), which is also the default ``tel_id_only`` of the training and the statistics: with another ``tel_id_only`` there, the tau found here is for another telescope than the one they read;
    pass files of telescope 1.

    Returns ``(tau, predicted_rate_hz)``. Despite its name, ``tolerance_hz`` is a
    PERCENTAGE of the target rate (2 -> +-2 %), kept for backward compatibility.

    Which NSB events, mind the defaults: ``nsb_skip_original_events=True, nsb_roll_copies=1`` tune tau on ONE COPY of each NSB event whose patch index is
    rolled by one (patch p gets the trace of patch p - 1), NOT on the events themselves. ``compute_statistics`` and ``TriggerCascade`` measure the rate on
    the original events, so the tau found with the defaults gives a rate close to, but not exactly, the target in their files. To tune on the very events
    the statistics read, pass ``nsb_skip_original_events=False, nsb_roll_copies=0`` (what ``examples/stats_patch7.py`` and ``stats_tdscan.py`` do).
    ``nsb_roll_copies=0`` with the default skip reads no event at all: a message is printed and ``(None, None)`` is returned.

    The rate is ``fraction of windows that fire / self.window_size`` (``num_samples x 4 ns``): right for a triggerless NSB. For a NSB made by a trigger
    (``NsbSet(align="given", made_by=dict(rate_hz=...))``) the statistics files use another time base (``StatsFile.nsb_window_sec``): set the threshold
    from the statistics file there (``StatsFile.threshold_for_nsb_rate``), not with this method.
    """
    cfg = SimTelTFDatasetConfig(
        batch_size=batch_size,
        shuffle_samples=False,
        sample_shuffle_buffer=10000,
        seed=1337,
        load_ram=False, # too much data to load in ram
        interleave_files=True,
        waveform_level="r0", 
        gamma_tel_id_only=1,
        # Evaluate on everything
        gamma_n_pe_max=None,
        gamma_n_pe_min=None,
        gamma_skip_if_missing_n_pe=True,
        include_event_features=True,
        event_feature_keys=STATS_EVENT_FLOAT_KEYS,
        nsb_skip_original_events=nsb_skip_original_events,
        nsb_roll_copies=nsb_roll_copies,
        nsb_roll_axis=1,

        repeat=False,

        ignore_errors=True
    )
    stats_dataset_nsb = SimTelTFDataset(
        gamma_files=[], # Only need NSB events to tune threshold
        nsb_files=self.simtel_nsb_path,
        opener_cls=AsyncFileOpenerProcess,
        config=cfg
    )
    expects_baseline = True
    try:
        expects_baseline = len(self.model.inputs) == 2
    except Exception:
        pass
    if not expects_baseline:
        print("Threshold tuning model expects 1 input; using waveform only (ignoring pedestal).")

    def pack(features, label):
        """One numpy batch of the reader as the model's inputs, the labels and the event features."""
        wf  = self._reshape_waveform(np.asarray(features["waveform"], dtype=np.uint16))
        ped = np.asarray(features["pedestal"], dtype=np.int32).reshape(-1, self.num_pixels)

        y   = np.asarray(label, dtype=np.int32).reshape(-1)

        extra = {
            "event_id": np.asarray(features["event_id"], dtype=np.int64).reshape(-1),
            "n_pe":     np.asarray(features["n_pe"], dtype=np.float32).reshape(-1),
            "energy":   np.asarray(features["energy"], dtype=np.float32).reshape(-1),
        }
        if expects_baseline:
            return (wf, ped), y, extra
        return wf, y, extra

    # numpy batches read from a background thread (no tf.data)
    dataset_nsb = (pack(features, label) for features, label in prefetch_batches(stats_dataset_nsb.numpy_batches()))
    # Estimate the pre-threshold score distribution on NSB events and
    # set tau so that P(score>tau) ~= target_rate_hz * window_size.
    print(f"Adjusting trainable threshold to achieve target NSB rate of {target_rate_hz} Hz (tolerance {tolerance_hz}%)...")

    # Use the last TrainableThreshold layer so tuning matches the final
    # decision point when several thresholds exist in the network.
    threshold_layer = self._get_last_trainable_threshold_layer()

    tau_new = None
    predicted_rate = None

    if threshold_layer is None:
        print("No TrainableThreshold layer found; cannot auto-adjust threshold.")
    else:
        # Model that outputs the score right before the threshold
        pre_threshold_model = keras.Model(
            inputs=self.model.inputs,
            outputs=threshold_layer.input
        )

        desired_rate = float(target_rate_hz)
        desired_fraction = float(np.clip(desired_rate * self.window_size, 0.0, 1.0))
        lower_rate = desired_rate * (1.0 - tolerance_hz / 100.0)
        upper_rate = desired_rate * (1.0 + tolerance_hz / 100.0)

        nsb_scores = []
        nsb_seen = 0

        for i_batch, (inp, y, extra) in enumerate(dataset_nsb):
            # Forward pass until just before the threshold layer
            x = pre_threshold_model(inp, training=False)
            x = self._collapse_scores_to_event_scores(x)

            # Keep only NSB events (label=0)
            nsb_mask = y.astype(np.uint8) == 0
            if np.sum(nsb_mask) == 0:
                continue

            x_nsb = np.asarray(keras_ops.convert_to_numpy(x))[nsb_mask]

            nsb_scores.append(x_nsb.astype(np.float32))
            nsb_seen += x_nsb.shape[0]

            if nsb_seen >= N_event_esimate_threshold:
                break
            print(f"Collected {nsb_seen} NSB samples for threshold tuning...", end="\r")

        if nsb_seen == 0:
            print("No NSB samples found to tune threshold; keeping existing tau.")
        else:
            all_scores = np.concatenate(nsb_scores)
            score_min = float(np.min(all_scores))
            score_max = float(np.max(all_scores))
            q50, q90, q99 = np.quantile(all_scores, [0.5, 0.9, 0.99])
            unique_scores, counts = np.unique(all_scores.astype(np.float32), return_counts=True)
            top_bin_score = float(unique_scores[-1])
            top_bin_fraction = float(counts[-1] / all_scores.size)

            print(
                f"Pre-threshold NSB score summary: min={score_min:.6f}, median={q50:.6f}, "
                f"p90={q90:.6f}, p99={q99:.6f}, max={score_max:.6f}, "
                f"top-bin occupancy={top_bin_fraction * 100.0:.2f}% at score {top_bin_score:.6f}."
            )
            tau_new, predicted_fraction, selection_mode = self._pick_tau_from_empirical_scores(
                all_scores,
                desired_fraction=desired_fraction,
                comparison=getattr(threshold_layer, "comparison", "gt"),
            )
            predicted_rate = predicted_fraction / self.window_size if predicted_fraction is not None else None

            print(
                f"Estimated tau={tau_new:.6f} from {nsb_seen} NSB events; "
                f"predicted NSB rate {predicted_rate:.1f} Hz using {selection_mode} "
                f"(target {desired_rate} Hz, tolerance ±{tolerance_hz}%)."
            )

            if predicted_rate < lower_rate or predicted_rate > upper_rate:
                if predicted_rate == 0.0 and top_bin_fraction > desired_fraction:
                    min_nonzero_rate = top_bin_fraction / self.window_size
                    comparison_symbol = ">=" if getattr(threshold_layer, "comparison", "gt") == "ge" else ">"
                    print(
                        f"Warning: target {desired_rate:.1f} Hz requires only "
                        f"{desired_fraction * 100.0:.2f}% of NSB windows to trigger, "
                        f"but the highest score bin ({top_bin_score:.6f}) already contains "
                        f"{top_bin_fraction * 100.0:.2f}% of the sampled NSB events. "
                        f"With a hard trigger defined by score {comparison_symbol} tau, the closest achievable "
                        f"rates are therefore 0.0 Hz or {min_nonzero_rate:.1f} Hz. "
                        "This points to a saturated or too-coarsely quantized score "
                        "distribution; increasing N_event_esimate_threshold will not fix it."
                    )
                else:
                    print(
                        f"Warning: predicted rate {predicted_rate:.1f} Hz is outside "
                        f"[{lower_rate:.1f}, {upper_rate:.1f}] Hz; consider increasing "
                        "N_event_esimate_threshold or tolerance."
                    )
    # make sure to free memory dataset_nsb
    del dataset_nsb
    del stats_dataset_nsb
    return tau_new, predicted_rate


  def _collect_branch_event_scores(self, threshold_layers, gamma_files, max_events, batch_size):
    """Per-branch event-level pre-threshold scores on NSB and gamma events.

    Builds one model that outputs every branch's pooled pre-threshold score (the
    input to its TrainableThreshold), runs it over a mixed gamma+NSB dataset, and
    returns ``(nsb, gamma)`` where each is a ``(n_events, n_branches)`` float
    array. These are what the paired-threshold tuner thresholds and OR's together
    to land the combined rate on target. Gamma scores let the tuner break ties
    among equal-rate ``(tau_i)`` pairs by gamma efficiency.
    """
    cfg = SimTelTFDatasetConfig(
        batch_size=batch_size,
        shuffle_samples=False,
        sample_shuffle_buffer=10000,
        seed=1337,
        load_ram=False,
        interleave_files=True,
        waveform_level="r0",
        gamma_tel_id_only=1,
        gamma_n_pe_max=None,
        gamma_n_pe_min=None,
        gamma_skip_if_missing_n_pe=True,
        include_event_features=True,
        event_feature_keys=STATS_EVENT_FLOAT_KEYS,
        nsb_skip_original_events=True,
        nsb_roll_copies=1,
        nsb_roll_axis=1,
        repeat=False,
        ignore_errors=True,
    )
    ds_src = SimTelTFDataset(
        gamma_files=gamma_files,
        nsb_files=self.simtel_nsb_path,
        opener_cls=AsyncFileOpenerProcess,
        config=cfg,
    )

    expects_baseline = True
    try:
        expects_baseline = len(self.model.inputs) == 2
    except Exception:
        pass

    def pack(features, label):
        wf = self._reshape_waveform(np.asarray(features["waveform"], dtype=np.uint16))
        ped = np.asarray(features["pedestal"], dtype=np.int32).reshape(-1, self.num_pixels)
        y = np.asarray(label, dtype=np.int32).reshape(-1)
        if expects_baseline:
            return (wf, ped), y
        return wf, y

    # numpy batches read from a background thread (no tf.data)
    ds = (pack(features, label) for features, label in prefetch_batches(ds_src.numpy_batches()))

    # One model -> the list of per-branch pre-threshold scores.
    branch_score_model = keras.Model(
        inputs=self.model.inputs,
        outputs=[tl.input for tl in threshold_layers],
    )

    nsb_rows, gamma_rows = [], []
    nsb_seen = 0
    for inp, y in ds:
        outs = branch_score_model(inp, training=False)
        # Collapse each branch's output to one score per event, stack to (B, n_branches).
        cols = [np.asarray(keras_ops.convert_to_numpy(self._collapse_scores_to_event_scores(o))).astype(np.float32) for o in outs]
        scores = np.stack(cols, axis=1)
        y_np = y.astype(np.uint8).reshape(-1)
        nsb_rows.append(scores[y_np == 0])
        gamma_rows.append(scores[y_np == 1])
        nsb_seen += int(np.sum(y_np == 0))
        print(f"Collected {nsb_seen} NSB events for paired-threshold tuning...", end="\r")
        if max_events is not None and nsb_seen >= max_events:
            break

    nsb = np.concatenate(nsb_rows, axis=0) if nsb_rows else np.empty((0, len(threshold_layers)), np.float32)
    gamma = np.concatenate(gamma_rows, axis=0) if gamma_rows else np.empty((0, len(threshold_layers)), np.float32)
    del ds, ds_src, branch_score_model
    return nsb, gamma


  def find_paired_thresholds_for_target_rate(
        self, threshold_layers, gamma_files,
        target_rate_hz, tolerance_hz=2,
        N_event_esimate_threshold=25_000, batch_size=256):
    """Tune per-branch taus so the OR of the branches hits the target NSB rate.

    A single threshold has one tau per target rate; an OR of B branches has a
    whole surface of ``(tau_1..tau_B)`` that yield the same *combined* rate, so we
    need a policy to choose among them. This tuner:

      1. collects per-branch event-level scores on NSB (rate) and gamma (figure
         of merit) events,
      2. enumerates each branch's candidate taus (the NSB score quantiles),
      3. for the 2-branch case scores the *full* ``(tau_A, tau_B)`` grid: combined
         NSB fire fraction = mean over NSB events of ``OR_i(score_i > tau_i)``,
         combined gamma efficiency likewise on gamma events, and
      4. picks, among pairs whose combined NSB rate is within tolerance of the
         target, the one with the highest gamma efficiency (ties -> highest taus,
         i.e. the most NSB-robust corner).

    Assigns the chosen taus onto the branches' threshold layers and returns
    ``(taus, predicted_rate_hz, gamma_efficiency)``. For >2 branches it falls
    back to coordinate ascent over the same grid (cheap, near-optimal here).
    """
    if len(threshold_layers) < 2:
        raise ValueError("find_paired_thresholds_for_target_rate needs >= 2 branches.")

    nsb, gamma = self._collect_branch_event_scores(
        threshold_layers, gamma_files,
        max_events=N_event_esimate_threshold, batch_size=batch_size,
    )
    if nsb.shape[0] == 0:
        raise RuntimeError("No NSB events collected for paired-threshold tuning.")

    n_branches = nsb.shape[1]
    desired_fraction = float(np.clip(float(target_rate_hz) * self.window_size, 0.0, 1.0))

    # Candidate taus per branch: a bounded set of NSB-score quantiles, taken
    # *as-is* so the deploy-time ``score > tau`` rule spans the full rate range.
    # The q=1.0 candidate equals the max NSB score, and ``score > max`` fires on
    # nobody -> fraction 0; the q=0.0 candidate is the min score -> fraction ~1.
    # (Nudging the candidates downward, as an earlier version did, kept the top
    # event always firing and pinned the minimum achievable rate at 100%.)
    n_cand = 64
    qs = np.linspace(0.0, 1.0, n_cand)
    cand = [np.unique(np.quantile(nsb[:, i], qs).astype(np.float32)) for i in range(n_branches)]

    def or_fraction(scores, taus):
        # OR over branches of (score_i > tau_i), averaged over events.
        fired = np.zeros(scores.shape[0], dtype=bool)
        for i, t in enumerate(taus):
            fired |= scores[:, i] > t
        return float(np.mean(fired)) if scores.shape[0] else 0.0

    lower = float(target_rate_hz) * (1.0 - tolerance_hz / 100.0)
    upper = float(target_rate_hz) * (1.0 + tolerance_hz / 100.0)

    best = None  # (gamma_eff, sum_taus, taus, nsb_fraction)
    if n_branches == 2:
        # Full grid: per-event boolean fire masks, vectorized over candidate taus.
        for ta in cand[0]:
            fire_a_nsb = nsb[:, 0] > ta
            fire_a_gam = gamma[:, 0] > ta if gamma.shape[0] else None
            for tb in cand[1]:
                nsb_frac = float(np.mean(fire_a_nsb | (nsb[:, 1] > tb)))
                if not (nsb_frac > 0):
                    continue
                gam_eff = (
                    float(np.mean(fire_a_gam | (gamma[:, 1] > tb)))
                    if gamma.shape[0] else 0.0
                )
                rate = nsb_frac / self.window_size
                in_tol = lower <= rate <= upper
                # Tiered key (tuples compare element-wise, so the in_tol flag
                # dominates): among in-tolerance pairs maximize gamma efficiency
                # then prefer the higher (more NSB-robust) taus; when *no* pair is
                # in tolerance, fall back to the one closest to the target rate
                # rather than the highest gamma efficiency -- otherwise the tuner
                # would just fire on everything (rate -> max, eff -> 1).
                if in_tol:
                    cand_key = (1, gam_eff, float(ta + tb))
                else:
                    cand_key = (0, -abs(rate - float(target_rate_hz)), 0.0)
                if best is None or cand_key > best[0]:
                    best = (cand_key, [float(ta), float(tb)], nsb_frac, gam_eff)
    else:
        # Coordinate ascent: start at the per-branch tau that alone hits an equal
        # share of the rate budget, then refine one branch at a time.
        taus = []
        for i in range(n_branches):
            f_i = desired_fraction / n_branches
            taus.append(float(np.quantile(nsb[:, i], 1.0 - f_i)))
        for _ in range(3):
            for i in range(n_branches):
                best_i = None
                for t in cand[i]:
                    trial = list(taus); trial[i] = float(t)
                    nsb_frac = or_fraction(nsb, trial)
                    gam_eff = or_fraction(gamma, trial) if gamma.shape[0] else 0.0
                    err = abs(nsb_frac - desired_fraction)
                    key = (-err, gam_eff, float(t))
                    if best_i is None or key > best_i[0]:
                        best_i = (key, float(t), nsb_frac, gam_eff)
                taus[i] = best_i[1]
        nsb_frac = or_fraction(nsb, taus)
        gam_eff = or_fraction(gamma, taus) if gamma.shape[0] else 0.0
        best = (None, taus, nsb_frac, gam_eff)

    _, taus, nsb_frac, gam_eff = best
    predicted_rate = nsb_frac / self.window_size

    for tl, tau in zip(threshold_layers, taus):
        tl.tau.assign(tau)

    print(
        f"Paired thresholds: taus={[round(t, 4) for t in taus]} -> "
        f"combined NSB rate {predicted_rate:.1f} Hz (target {target_rate_hz} Hz, "
        f"±{tolerance_hz}%), gamma efficiency {gam_eff * 100.0:.2f}%."
    )
    if predicted_rate < lower or predicted_rate > upper:
        print(
            f"Warning: combined rate {predicted_rate:.1f} Hz is outside "
            f"[{lower:.1f}, {upper:.1f}] Hz; the grid may be too coarse or the OR's "
            "minimum achievable rate (both taus at max) already exceeds the target."
        )
    return taus, predicted_rate, gam_eff


  def get_layer(self, layer_name):
    """The layer of ``self.model`` with that name (``model.get_layer``)."""
    return self.model.get_layer(layer_name)
  
  def search_event(
    self,
    event_id=None,
    event_index=None,
    energy_range=None,
    minnpe=None,
    maxnpe=None,
    rangenpe=None,
    rangenpe2=None, # in case we search for an event captured by two 2 different telescopes
    skip_first_n_events=-1):
    
    """The first event of the gamma files that matches the criteria, as the lists the readers give, one entry per telescope:
    ``(r0, r1, dl0, dl1, true_image, pedestal, stats)``; every element is ``None`` when no event matches.

    ``event_id`` / ``event_index``: the event with that id, or at that position in its file. ``minnpe``, ``maxnpe``, ``energy_range=(low, high)`` and
    ``rangenpe=(low, high)`` (photoelectrons, bounds included): at least one telescope of the event must pass them all. With ``rangenpe`` AND ``rangenpe2``,
    one telescope must be in the first range and ANOTHER one in the second. ``skip_first_n_events``: skip that many matching events first.
    """
    cpt_skipped = 0
    simtel_files = (
        [self.simtel_path]
        if isinstance(self.simtel_path, str)
        else self.simtel_path
    )
    wf_r0_list_telescope = None
    wf_r1_list_telescope = None
    dl0_list_telescope = None
    dl1_list_telescope = None
    true_image_list_telescope = None
    pedestal_per_sample_list_telescope = None
    stat_event = None

    # --------------------------------------------------------------
    # 1. Find event that matches the selection criteria
    # --------------------------------------------------------------
    for simtel_file in simtel_files:
        # with FileOpenerCTAO(simtel_file) as fo:
        with AsyncFileOpenerProcess(simtel_file) as fo:
            for tel_ids_list, wf_r0_list, wf_r1_list, dl0_list, dl1_list, true_image_list, _peak_time_list, pedestal_per_sample_list, event_stat_list, i_event in fo:
                if not event_stat_list:
                    continue

                # Treat event_id and event_index as event-level
                ev_id0 = event_stat_list[0]["event_id"]

                if event_id is not None and ev_id0 != event_id:
                    continue
                if event_index is not None and i_event != event_index:
                    continue

                # Helper: per-telescope predicate
                def _tel_passes(stats, extra_range=None):
                    n_pe = stats["n_pe"]
                    if energy_range is not None:
                        energy = stats.get("energy", None)
                        if energy is None:
                            return False
                        if energy < energy_range[0] or energy > energy_range[1]:
                            return False
                    if minnpe is not None and n_pe < minnpe:
                        return False
                    if maxnpe is not None and n_pe > maxnpe:
                        return False
                    if extra_range is not None:
                        if n_pe < extra_range[0] or n_pe > extra_range[1]:
                            return False
                    return True

                # Event-level selection
                if rangenpe is not None and rangenpe2 is not None:
                    # We want at least one telescope in rangenpe
                    # and a different telescope in rangenpe2.
                    idx1 = [
                        i
                        for i, st in enumerate(event_stat_list)
                        if _tel_passes(st, extra_range=rangenpe)
                    ]
                    idx2 = [
                        i
                        for i, st in enumerate(event_stat_list)
                        if _tel_passes(st, extra_range=rangenpe2)
                    ]
                    event_ok = any(i != j for i in idx1 for j in idx2)
                else:
                    # Old behaviour: require at least one telescope
                    # that passes min/max and (optionally) one range.
                    extra_range = rangenpe if rangenpe is not None else rangenpe2
                    event_ok = any(
                        _tel_passes(st, extra_range=extra_range)
                        for st in event_stat_list
                    )

                if not event_ok:
                    continue

                # Skip first N matching events if requested
                if cpt_skipped < skip_first_n_events:
                    cpt_skipped += 1
                    continue

                # We keep the whole event once it passes
                wf_r0_list_telescope = wf_r0_list
                wf_r1_list_telescope = wf_r1_list
                dl0_list_telescope = dl0_list
                dl1_list_telescope = dl1_list
                true_image_list_telescope = true_image_list
                pedestal_per_sample_list_telescope = pedestal_per_sample_list
                stat_event = event_stat_list
                break  # break event loop

        if wf_r0_list_telescope is not None:
            break  # break file loop
    return wf_r0_list_telescope, wf_r1_list_telescope, dl0_list_telescope, dl1_list_telescope, true_image_list_telescope, pedestal_per_sample_list_telescope, stat_event

  def show_trigger_chain(
    self,
    event_id=None,
    event_index=None,
    minnpe=None,
    maxnpe=None,
    rangenpe=None,
    rangenpe2=None, # in case we search for an event captured by two 2 different telescopes
    skip_first_n_events=-1,
    time_roll=0,  # edge-hold time shift (samples) of the raw waveform before the chain (NOT circular) -- mirrors the gamma_time_shift CV fold augmentation
    generate_image_gif=False,
    # limit_telescope=None, # to limit the number of telescope for each event, if 1, 
    cmap='inferno',
    dpi=125,
    transpose_layout=False,
    stage_name_overrides=None,
    hide_stages=None,
    hide_range_axis=False,
    show_trigger_status=True,
    show_distrib=False,
    hex_size_scale=1.0,
    telescope_id_overrides=None
):
    
    """Draw one event after every stage of the chain, one camera map per stage and per telescope, animated over the samples.

    The event is chosen as in :meth:`search_event` (``event_id``, ``event_index``, ``minnpe``, ``maxnpe``, ``rangenpe``, ``rangenpe2``, ``skip_first_n_events``).
    ``time_roll``: shift the raw waveform by that many samples before the chain; the samples left empty repeat the edge sample (not a circular roll).

    ``generate_image_gif=False`` opens a window (it needs a display). ``True`` writes ``trigger_chain_event_<id>_<stages>.gif`` and a folder of one PNG per
    sample in the current directory instead.

    Layout: ``cmap``, ``dpi``, ``transpose_layout`` (stages in rows instead of columns), ``hex_size_scale`` (size of the hexagons, > 0),
    ``stage_name_overrides`` (``{stage: title}``), ``hide_stages`` (a stage name or a list), ``hide_range_axis``, ``show_trigger_status`` (say on each stage
    whether it fired), ``show_distrib`` (add the histogram of the values of each map), ``telescope_id_overrides`` (the telescope numbers to print).
    """
    wf_list_telescope, wf_r1_list_telescope, dl0_list_telescope, dl1_list_telescope, true_image_list_telescope, pedestal_per_sample_list_telescope, stat_event = self.search_event(
        event_id=event_id,
        event_index=event_index,
        minnpe=minnpe,
        maxnpe=maxnpe,
        rangenpe=rangenpe,
        rangenpe2=rangenpe2,
        skip_first_n_events=skip_first_n_events
    )

    # --------------------------------------------------------------
    # 2. Check that we found something
    # --------------------------------------------------------------
    if wf_list_telescope is None:
        print("No event found with the given criteria.")
        return

    num_telescopes = len(dl1_list_telescope)

    # Print info per telescope
    for stats in stat_event:
        print(
            f"Telescope {stats['telescope']}: "
            f"event_id={stats['event_id']}, "
            f"n_pe={stats['n_pe']}, "
            f"energy={stats['energy']:.2f} TeV"
        )

    # --------------------------------------------------------------
    # 3. Build waveform list per stage
    #    wf_list_result[stage][tel] has shape (n_pixels, n_samples)
    # --------------------------------------------------------------
    # Optional temporal augmentation: edge-hold shift the raw waveform on the
    # sample axis, exactly like the gamma_time_shift CV fold (see
    # compute_statistics's edge_hold_shift). NOT a circular roll: the vacated
    # region is filled with a repeat of that pixel's own boundary sample, not
    # the wrapped-in tail -- a circular roll manufactures a fake edge sharp
    # enough to fire TDSCAN's differencing kernel (measured ~20-25x NSB rate
    # inflation at shift=5; see [[tdscan-edge-blindspot]]).
    # Applied before any stage so every displayed stage sees the shifted pulse.
    if time_roll:
        shift = int(time_roll)
        def _edge_hold_shift_np(wf, shift):
            if shift == 0:
                return wf
            shift = max(-wf.shape[1], min(wf.shape[1], shift))
            if shift > 0:
                pad = np.repeat(wf[:, 0:1], shift, axis=1)
                return np.concatenate([pad, wf[:, :-shift]], axis=1)
            s = -shift
            pad = np.repeat(wf[:, -1:], s, axis=1)
            return np.concatenate([wf[:, s:], pad], axis=1)
        wf_list_telescope = [_edge_hold_shift_np(wf, shift) for wf in wf_list_telescope]
        print(f"Applied edge-hold time shift={shift} sample(s) to the raw waveform.")

    wf_list_result = [wf_list_telescope]

    # for stage in self.stages:
    #     wf_list_next = []
    #     for i, wf in enumerate(wf_list_result[-1]):
    #         wf_out = stage.execute(wf, baseline=pedestal_per_sample_list_telescope[i])
    #         wf_list_next.append(wf_out)
    #     wf_list_result.append(wf_list_next)
    # new version using tensorflow model prediction
    # prepare input tensors

    def _pedestal_to_baseline(pedestal, n_pixels, n_samples):
        if pedestal is None:
            return np.zeros(n_pixels, dtype=np.int32)
        ped = np.asarray(pedestal)
        if ped.ndim == 1:
            if ped.shape[0] != n_pixels:
                return np.zeros(n_pixels, dtype=np.int32)
            return ped.astype(np.int32)
        if ped.ndim == 2:
            # Reduce per-sample pedestal to per-pixel baseline.
            if ped.shape == (n_pixels, n_samples) or ped.shape[0] == n_pixels:
                return np.rint(ped.mean(axis=1)).astype(np.int32)
            if ped.shape == (n_samples, n_pixels) or ped.shape[1] == n_pixels:
                return np.rint(ped.mean(axis=0)).astype(np.int32)
        return np.zeros(n_pixels, dtype=np.int32)

    def _normalize_stage_key(value):
        return str(value).lower().replace("_", "").replace("-", "").replace(" ", "")

    def _stage_keys(layer, display_name=None):
        keys = set()
        if display_name is not None:
            keys.add(_normalize_stage_key(display_name))
        if layer is None:
            keys.add("input")
            return keys
        if hasattr(layer, "stage_type"):
            stage_type = layer.stage_type()
            keys.add(_normalize_stage_key(stage_type))
            keys.add(_normalize_stage_key(stage_type.replace("_", "")))
        if hasattr(layer, "stage_name"):
            keys.add(_normalize_stage_key(layer.stage_name()))
        keys.add(_normalize_stage_key(layer.__class__.__name__))
        return keys

    def _stage_identity_keys(layer):
        return _stage_keys(layer)

    def _display_stage_name(layer, default_name):
        for key in _stage_keys(layer, default_name):
            if key in normalized_stage_name_overrides:
                return normalized_stage_name_overrides[key]
        return default_name

    normalized_stage_name_overrides = {}
    if stage_name_overrides:
        normalized_stage_name_overrides = {
            _normalize_stage_key(stage): name
            for stage, name in stage_name_overrides.items()
        }

    normalized_hide_stages = set()
    if hide_stages:
        if isinstance(hide_stages, str):
            normalized_hide_stages = {_normalize_stage_key(hide_stages)}
        else:
            normalized_hide_stages = {
                _normalize_stage_key(stage)
                for stage in hide_stages
            }

    if hex_size_scale <= 0:
        raise ValueError(f"hex_size_scale must be > 0, got {hex_size_scale}.")

    def _display_telescope_id(tel_index, stats):
        if telescope_id_overrides is None:
            return tel_index + 1
        if isinstance(telescope_id_overrides, dict):
            original_tel_id = stats.get("telescope", tel_index + 1)
            return telescope_id_overrides.get(
                original_tel_id,
                telescope_id_overrides.get(tel_index, tel_index + 1),
            )
        if isinstance(telescope_id_overrides, (list, tuple)):
            if tel_index < len(telescope_id_overrides):
                return telescope_id_overrides[tel_index]
            return tel_index + 1
        return telescope_id_overrides

    scaled_geometry_cache = {}
    def _display_geometry(geom):
        if hex_size_scale == 1.0:
            return geom
        cache_key = id(geom)
        if cache_key not in scaled_geometry_cache:
            scaled_geometry_cache[cache_key] = CameraGeometry(
                name=geom.name,
                pix_id=geom.pix_id,
                pix_x=geom.pix_x,
                pix_y=geom.pix_y,
                pix_area=geom.pix_area * (hex_size_scale ** 2),
                pix_type=geom.pix_type,
                pix_rotation=geom.pix_rotation,
                cam_rotation=geom.cam_rotation,
                neighbors=getattr(geom, "neighbors", None),
                frame=getattr(geom, "frame", None),
            )
        return scaled_geometry_cache[cache_key]

    # add batch dimension
    stage_layers = []
    for layer in self.model.layers:
        if hasattr(layer, "stage_type"):
            stage_layers.append(layer)
    
    # pass over each stage and telescope to get the output
    for layer in stage_layers:
        wf_list_next = []
        for i, wf in enumerate(wf_list_result[-1]):
            # prepare input tensors
            print(f"Processing stage: {layer.stage_type()} for telescope {i+1}")
            wf_input = keras_ops.convert_to_tensor(wf[np.newaxis, :, :])  # add batch dimension, keep intermediate dtype
            if isinstance(layer, FADC):
                ped = None
                if pedestal_per_sample_list_telescope is not None and i < len(pedestal_per_sample_list_telescope):
                    ped = pedestal_per_sample_list_telescope[i]
                baseline = _pedestal_to_baseline(ped, wf.shape[0], wf.shape[1])
                pedestal_input = keras_ops.convert_to_tensor(baseline[np.newaxis, :], dtype="int32") # add batch dimension
                wf_out = layer([wf_input, pedestal_input], training=False)
            else:
                wf_out = layer(wf_input, training=False)
            wf_out_np = wf_out.numpy()[0] # remove batch dimension
            # if the output has a last dimension of 1, remove it
            if wf_out_np.ndim == 3 and wf_out_np.shape[2] == 1:
                wf_out_np = wf_out_np[:, :, 0]
            wf_list_next.append(wf_out_np)
        wf_list_result.append(wf_list_next)
    

    # --------------------------------------------------------------
    # 4. Prepare figure and data: wfs[stage][tel](frame, pixel)
    # --------------------------------------------------------------
    # n_stages_anim = len(self.stages) + 1  # input + stage outputs
    display_specs = []
    input_name = _display_stage_name(None, "Input")
    if not (_stage_identity_keys(None) & normalized_hide_stages):
        display_specs.append((0, None, input_name, _display_geometry(self.geom)))

    for source_index, stage_obj in enumerate(stage_layers, start=1):
        default_stage_name = (
            stage_obj.stage_name()
            if hasattr(stage_obj, "stage_name")
            else stage_obj.__class__.__name__
        )
        stage_name = _display_stage_name(stage_obj, default_stage_name)
        if _stage_identity_keys(stage_obj) & normalized_hide_stages:
            continue
        stage_geom = getattr(
            stage_obj,
            "output_geometry",
            getattr(stage_obj, "input_geometry", self.geom),
        )
        display_specs.append((source_index, stage_obj, stage_name, _display_geometry(stage_geom)))

    n_stages_anim = len(display_specs)
    if n_stages_anim == 0:
        print("No stages left to display after applying hide_stages.")
        return

    print(f"Number of stages to animate: {n_stages_anim}")
    # fig, axes = plt.subplots(
    #     num_telescopes, n_stages_total, figsize=(5 * n_stages_total, 5)
    # )

    if transpose_layout:
        nrows, ncols = n_stages_anim, num_telescopes
    else:
        nrows, ncols = num_telescopes, n_stages_anim

    if show_distrib:
        # Double each camera row: a camera panel row followed by a shorter
        # distribution (histogram) row right below it. In transpose layout the
        # stages are the rows, otherwise the telescopes are the rows.
        n_groups = n_stages_anim if transpose_layout else num_telescopes
        height_ratios = [3, 1] * n_groups  # camera taller than its histogram
        nrows = n_groups * 2
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5 * ncols, 1.5 * sum(height_ratios)),
            gridspec_kw={"height_ratios": height_ratios},
        )
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))

    axes = np.asarray(axes)
    if axes.ndim == 0:
        # Single Axes -> make it 2D (1,1)
        axes = axes.reshape(1, 1)
    else:
        # 1D or 2D -> force it to (nrows, ncols)
        axes = axes.reshape(nrows, ncols)

    # Resolve the camera (and, when show_distrib, the histogram) axes for a
    # given (stage, telescope). With show_distrib each group of camera panels
    # is followed by a distribution row directly below it.
    def _camera_ax(stage_idx, tel_idx):
        if show_distrib:
            if transpose_layout:
                return axes[2 * stage_idx, tel_idx]
            return axes[2 * tel_idx, stage_idx]
        if transpose_layout:
            return axes[stage_idx, tel_idx]
        return axes[tel_idx, stage_idx]

    def _distrib_ax(stage_idx, tel_idx):
        if transpose_layout:
            return axes[2 * stage_idx + 1, tel_idx]
        return axes[2 * tel_idx + 1, stage_idx]

    # Use input waveform shape for n_frames
    try:
        n_frames = wf_list_result[0][0].shape[1] # try with r0 waveform
        n_pixels = wf_list_result[0][0].shape[0]
    except IndexError:
        n_frames = wf_r1_list_telescope[0].shape[1] # try with r1 waveform
        n_pixels = wf_r1_list_telescope[0].shape[0]

    # wfs[stage][telescope] -> shape (n_frames, n_pixels)
    wfs = []
    for source_index, _, _, _ in display_specs:
        stage_wf_list = wf_list_result[source_index]
        stage_wfs = []
        if stage_wf_list is None or len(stage_wf_list) == 0:
            for _ in range(num_telescopes):
                arr_t = np.zeros((n_frames, n_pixels), dtype=np.float32)
                stage_wfs.append(arr_t)
            wfs.append(stage_wfs)
            continue
        for wf in stage_wf_list:
            arr = np.asarray(wf, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(
                    "Waveform must be 2D (n_pixels, n_samples), "
                    f"got shape {arr.shape}"
                )
            arr_t = arr.T  # (n_samples, n_pixels)
            stage_wfs.append(np.ascontiguousarray(arr_t[:n_frames]))
        wfs.append(stage_wfs)

    # --------------------------------------------------------------
    # 5. Create CameraDisplay for each (stage, telescope) animated panel
    # --------------------------------------------------------------
    disps = [[None for _ in range(num_telescopes)] for _ in range(n_stages_anim)]
    animated_artists = []

    for s in range(n_stages_anim):          # stage index, 0 = input
        for t in range(num_telescopes):     # telescope index
            ax = _camera_ax(s, t)
            wf = wfs[s][t]                  # (n_frames, n_pixels)

            source_index, stage_obj, stage_name, stage_geom = display_specs[s]
            if stage_obj is None:
                stage_label = stage_name
            else:
                stage_label = stage_name

            vmin_i = float(np.nanmin(wf))
            vmax_i = float(np.nanmax(wf))

            if np.isnan(wf).any():
                print(f"Warning: NaN values found in stage {s}, telescope {t}")

            # Simple trigger flag based on waveform content
            if show_trigger_status and stage_obj is not None:
                triggered = np.any(wf > 0)
                stage_label += "\n(Triggered)" if triggered else "\n(Not Triggered)"

            disp = CameraDisplay(stage_geom, ax=ax, title=stage_label, cmap=cmap)
            disp.set_limits_minmax(vmin_i, vmax_i)
            if not hide_range_axis:
                disp.add_colorbar(label="ADC counts")

            # Make it an animated artist for blitting
            disp.pixels.set_animated(True)
            ax.set_axis_off()

            disps[s][t] = disp
            animated_artists.append(disp.pixels)

            # Distribution of the whole datacube values for this stage (all
            # frames x pixels), drawn once on the row right below the camera.
            if show_distrib:
                hist_ax = _distrib_ax(s, t)
                values = wf[np.isfinite(wf)].ravel()
                if values.size > 0 and float(np.nanmax(wf)) > float(np.nanmin(wf)):
                    hist_ax.hist(values, bins=50, color="#3b6ea5")
                else:
                    hist_ax.hist(values, bins=10, color="#3b6ea5")
                hist_ax.set_yscale("log")
                hist_ax.set_ylabel("count", fontsize=8)
                hist_ax.tick_params(axis="both", labelsize=7)
                hist_ax.margins(x=0.01)

    # --------------------------------------------------------------
    # 7. Animation callbacks
    # --------------------------------------------------------------
    def init():
        for s in range(n_stages_anim):
            for t in range(num_telescopes):
                disp = disps[s][t]
                wf = wfs[s][t]
                disp.pixels.set_array(wf[0])
        return animated_artists

    def update(frame):
        for s in range(n_stages_anim):
            for t in range(num_telescopes):
                disp = disps[s][t]
                wf = wfs[s][t]
                disp.pixels.set_array(wf[frame])
        return animated_artists

    # First draw so that blitting works
    fig.canvas.draw()

    ani = FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=n_frames,
        interval=50,
        blit=True,
        repeat=True,
        repeat_delay=100,
        cache_frame_data=False,
    )

    # --------------------------------------------------------------
    # 8. Text box with per-telescope info
    # --------------------------------------------------------------
    fig.subplots_adjust(bottom=0.18)

    lines = []
    for tel_id, stats in enumerate(stat_event):
        telescope_label = _display_telescope_id(tel_id, stats)
        lines.append(
            f"Telescope {telescope_label}: "
            f"Event ID: {stats['event_id']} | "
            f"n_pe: {stats['n_pe']} | "
            f"Energy: {stats['energy']:.2f} TeV"
        )

    info_text = "\n".join(lines)

    fig.text(
        0.5,
        0.02,  # vertical position in figure coordinates
        info_text,
        ha="center",
        va="bottom",
        fontsize=11,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="black"),
    )

    # --------------------------------------------------------------
    # 9. Show or save to GIF
    # --------------------------------------------------------------
    signature_name = self.generate_chain_signature()
    if generate_image_gif:
        ev_id0 = stat_event[0]["event_id"]
        gif_filename = f"trigger_chain_event_{ev_id0}_{signature_name}.gif"

        ani.save(gif_filename, writer="pillow", fps=13, dpi=dpi)
        print(f"Saved animation to {gif_filename}")

        folder_name = f"trigger_chain_event_{ev_id0}_{signature_name}_frames"
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        for frame in range(n_frames):
            update(frame)
            fig.canvas.draw()
            plt.savefig(os.path.join(folder_name, f"frame_{frame:04d}.png"))

        print(f"Saved individual frames to folder {folder_name}")
    else:
        plt.show()

# show r0, r1, dl0, dl1 calibrated data like the above show_trigger_chain function but each stage is reaplced by r0, r1, dl0, dl1
  def show_data_calibrated(
        self,
        event_id=None,
        event_index=None,
        minnpe=None,
        maxnpe=None,
        rangenpe=None,
        rangenpe2=None, # in case we search for an event captured by two 2 different telescopes
        energy_range=None,
        skip_first_n_events=-1,
        generate_image_gif=False,
        # limit_telescope=None, # to limit the number of telescope for each event, if 1, 
        cmap='inferno',
        dpi=125,
        folder=".",
        base_name="calibrated_data",
        transpose_layout=False,
        stages_to_show=None,
        n_events=1
        ):

    """Draw the data levels of one or several events as stored in the files, like :meth:`show_trigger_chain` but without the chain: R0, R1, DL0, DL1 and the true image.

    The events are chosen as in :meth:`search_event`; ``n_events`` draws that many matching events in a row (1 when ``event_id`` or ``event_index`` is given).
    ``stages_to_show``: a name or a list among ``"r0"``, ``"r1"``, ``"dl0"``, ``"dl1"``, ``"true_image"`` (default: all).
    ``generate_image_gif=True`` writes ``<base_name>_event_<id>.gif`` and a folder of frames in ``folder`` instead of opening a window.
    """
    def _render_single_event(
        wf_r0_list_telescope,
        wf_r1_list_telescope,
        dl0_list_telescope,
        dl1_list_telescope,
        true_image_list_telescope,
        pedestal_per_sample_list_telescope,
        stat_event,
    ):
        num_telescopes = len(dl1_list_telescope)
        for stats in stat_event:
            print(
                f"Telescope {stats['telescope']}: "
                f"event_id={stats['event_id']}, "
                f"n_pe={stats['n_pe']}, "
                f"energy={stats['energy']:.2f} TeV"
            )

        stage_specs_all = [
            ("r0", wf_r0_list_telescope, "R0", "ADC counts"),
            ("r1", wf_r1_list_telescope, "R1", "photoelectrons"),
            ("dl0", dl0_list_telescope, "DL0", "photoelectrons"),
            ("dl1", dl1_list_telescope, "DL1", "photoelectrons"),
            ("true_image", true_image_list_telescope, "True Image", "photoelectrons"),
        ]

        if stages_to_show is None:
            stage_specs = stage_specs_all
        else:
            if isinstance(stages_to_show, str):
                requested = {stages_to_show.lower()}
            else:
                requested = {s.lower() for s in stages_to_show}

            alias_map = {
                "trueimage": "true_image",
                "true": "true_image",
                "truth": "true_image",
            }
            normalized = set()
            for item in requested:
                key = item.replace("_", "")
                key = alias_map.get(key, key)
                normalized.add(key)

            stage_specs = [spec for spec in stage_specs_all if spec[0].replace("_", "") in normalized]
            if not stage_specs:
                print("No valid stages_to_show provided. Valid options: r0, r1, dl0, dl1, true_image.")
                return

        wf_list_result = [spec[1] for spec in stage_specs]
        stage_names = [spec[2] for spec in stage_specs]
        stage_colorbars = [spec[3] for spec in stage_specs]
        n_stages_anim = len(stage_specs)

        if transpose_layout:
            nrows, ncols = n_stages_anim, num_telescopes
        else:
            nrows, ncols = num_telescopes, n_stages_anim

        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
        axes = np.asarray(axes)
        if axes.ndim == 0:
            axes = axes.reshape(1, 1)
        else:
            axes = axes.reshape(nrows, ncols)

        n_frames = None
        n_pixels = None
        for stage_wf_list in wf_list_result:
            if stage_wf_list is None:
                continue
            for wf in stage_wf_list:
                if wf is None:
                    continue
                arr = np.asarray(wf)
                if arr.ndim == 2:
                    n_pixels = arr.shape[0]
                    n_frames = arr.shape[1]
                    break
                if arr.ndim == 1:
                    n_pixels = arr.shape[0]
                    n_frames = 1
                    break
            if n_frames is not None:
                break

        if n_frames is None or n_pixels is None:
            print("No waveform data available to display for the requested stages.")
            plt.close(fig)
            return

        wfs = []
        for stage_wf_list in wf_list_result:
            stage_wfs = []
            if stage_wf_list is None or len(stage_wf_list) == 0:
                for _ in range(num_telescopes):
                    arr_t = np.zeros((n_frames, n_pixels), dtype=np.float32)
                    stage_wfs.append(arr_t)
                wfs.append(stage_wfs)
                continue
            for wf in stage_wf_list:
                if wf is None:
                    arr_t = np.zeros((n_frames, n_pixels), dtype=np.float32)
                    stage_wfs.append(arr_t)
                    continue
                arr = np.asarray(wf, dtype=np.float32)
                if arr.ndim != 2:
                    if arr.ndim == 1:
                        arr = np.tile(arr[:, np.newaxis], (1, n_frames))
                    else:
                        raise ValueError(
                            "Waveform must be 2D (n_pixels, n_samples), "
                            f"got shape {arr.shape}"
                        )
                arr_t = arr.T
                stage_wfs.append(np.ascontiguousarray(arr_t[:n_frames]))
            wfs.append(stage_wfs)

        disps = [[None for _ in range(num_telescopes)] for _ in range(n_stages_anim)]
        animated_artists = []
        for s in range(n_stages_anim):
            for t in range(num_telescopes):
                ax = axes[s, t] if transpose_layout else axes[t, s]
                wf = wfs[s][t]
                stage_label = f"{stage_names[s]} — Tel {t + 1}"
                vmin_i = float(np.nanmin(wf))
                vmax_i = float(np.nanmax(wf))
                if np.isnan(wf).any():
                    print(f"Warning: NaN values found in stage {s}, telescope {t}")
                disp = CameraDisplay(self.geom, ax=ax, title=stage_label, cmap=cmap)
                disp.set_limits_minmax(vmin_i, vmax_i)
                colorbar_label = stage_colorbars[s]
                if colorbar_label:
                    disp.add_colorbar(label=colorbar_label)
                disp.pixels.set_animated(True)
                ax.set_axis_off()
                disps[s][t] = disp
                animated_artists.append(disp.pixels)

        def init():
            for s in range(n_stages_anim):
                for t in range(num_telescopes):
                    disp = disps[s][t]
                    wf = wfs[s][t]
                    disp.pixels.set_array(wf[0])
            return animated_artists

        def update(frame):
            for s in range(n_stages_anim):
                for t in range(num_telescopes):
                    disp = disps[s][t]
                    wf = wfs[s][t]
                    disp.pixels.set_array(wf[frame])
            return animated_artists

        fig.canvas.draw()
        ani = FuncAnimation(
            fig,
            update,
            init_func=init,
            frames=n_frames,
            interval=50,
            blit=True,
            repeat=True,
            repeat_delay=100,
            cache_frame_data=False,
        )

        fig.subplots_adjust(bottom=0.18)
        lines = []
        for tel_id, stats in enumerate(stat_event):
            lines.append(
                f"Telescope {tel_id + 1}: "
                f"Event ID: {stats['event_id']} | "
                f"n_pe: {stats['n_pe']} | "
                f"Energy: {stats['energy']:.2f} TeV"
            )
        info_text = "\n".join(lines)
        fig.text(
            0.5,
            0.02,
            info_text,
            ha="center",
            va="bottom",
            fontsize=11,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="black"),
        )

        if generate_image_gif:
            ev_id0 = stat_event[0]["event_id"]
            gif_filename = f"{base_name}_event_{ev_id0}.gif"
            gif_path = os.path.join(folder, gif_filename)
            ani.save(gif_path, writer="pillow", fps=13, dpi=dpi)
            print(f"Saved animation to {gif_path}")
            folder_name = os.path.join(folder, f"{base_name}_event_{ev_id0}_frames")
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
            for frame in range(n_frames):
                update(frame)
                fig.canvas.draw()
                plt.savefig(os.path.join(folder_name, f"frame_{frame:04d}.png"))
            print(f"Saved individual frames to folder {folder_name}")
        else:
            plt.show()

        plt.close(fig)

    if n_events is None or n_events < 1:
        n_events = 1

    if (event_id is not None or event_index is not None) and n_events != 1:
        print("event_id or event_index specified; showing only that event.")
        n_events = 1

    base_skip = skip_first_n_events if skip_first_n_events is not None else -1
    events_rendered = 0

    while events_rendered < n_events:
        # base_skip=-1 means "skip nothing" == 0; either way the k-th rendered
        # event must skip the k events already shown, or n_events>1 repeats one.
        current_skip = max(base_skip, 0) + events_rendered

        wf_r0_list_telescope, wf_r1_list_telescope, dl0_list_telescope, dl1_list_telescope, true_image_list_telescope, pedestal_per_sample_list_telescope, stat_event = self.search_event(
            event_id=event_id,
            event_index=event_index,
            energy_range=energy_range,
            minnpe=minnpe,
            maxnpe=maxnpe,
            rangenpe=rangenpe,
            rangenpe2=rangenpe2,
            skip_first_n_events=current_skip
        )

        if wf_r0_list_telescope is None:
            if events_rendered == 0:
                print("No event found with the given criteria.")
            else:
                print(f"No more events found after {events_rendered} event(s).")
            break

        _render_single_event(
            wf_r0_list_telescope,
            wf_r1_list_telescope,
            dl0_list_telescope,
            dl1_list_telescope,
            true_image_list_telescope,
            pedestal_per_sample_list_telescope,
            stat_event,
        )

        events_rendered += 1
  def generate_chain_signature(self):
    """The names of the stages of the model joined by ``_``: what the output file names are made of."""
    stages_name = "_".join([layer.stage_name() for layer in self.model.layers if hasattr(layer, "stage_name")])
    return stages_name

  def generate_chain_list(self):
    """The chain as a list of ``(stage type, parameters)``, one per stage: what a statistics file stores to say which chain it measured."""
    trigger_chain_info = []
    for layer in self.model.layers:
        if hasattr(layer, "stage_type") and hasattr(layer, "get_params"):
            trigger_chain_info.append((layer.stage_type(), layer.get_params()))
    return trigger_chain_info
    
  def generate_output_filename(self, folder, base_name="gamma", suffix="stats.h5"):
    """``<folder>/<base_name>_stats_<stages>_<suffix>`` (the folder is created). When the name would exceed what a file system accepts, the stages are replaced
    by a hash of them, the same for every suffix.
    """
    folder = folder or "."                       # folder="" (the default of compute_statistics) is the current directory; os.makedirs("") raises
    if not os.path.exists(folder):
        os.makedirs(folder)
    stages_name = self.generate_chain_signature()
    # file_name = f"{base_name}_{stages_name}_stats.h5"
    file_name = f"{base_name}_stats_{stages_name}_{suffix}"
    # Most filesystems cap a single name component at 255 bytes. Chains with many
    # score-quantizer edges (each listed inline) overflow that; replace the long
    # stages_name with a stable hash so the name fits. The hash is deterministic
    # and identical across suffixes, so the model/history/weights still share a
    # prefix and inspect_training resolves them together.
    MAX_NAME_BYTES = 255 - len(".partial")      # the statistics writer works on <name>.partial: that name must fit too
    if len(file_name.encode("utf-8")) > MAX_NAME_BYTES:
        import hashlib
        digest = hashlib.md5(stages_name.encode("utf-8")).hexdigest()
        file_name = f"{base_name}_stats_chain{digest}_{suffix}"
    return os.path.join(folder, file_name)
    
  def plotDistribution(self, type_data='energy', dataset='gamma', bins=50, show=False):
    """Histogram of the energy (``type_data="energy"``) or of the photoelectrons (``"n_pe"``) of the events of the gamma or NSB files (``dataset="gamma"`` or
    ``"nsb"``), saved as ``<dataset>_distribution_<type_data>.png`` in the current directory; ``show=True`` also opens a window. It reads all the files.
    """
    event_stat_list = []
    if dataset == 'gamma':
        simtel_files = ([self.simtel_path] if isinstance(self.simtel_path, str) else self.simtel_path)
    elif dataset == 'nsb':
        simtel_files = ([self.simtel_nsb_path] if isinstance(self.simtel_nsb_path, str) else self.simtel_nsb_path)
    else:
        raise ValueError("dataset must be 'gamma' or 'nsb'")
    for simtel_file in simtel_files:
        # with FileOpenerCTAO(simtel_file) as fo:
        with AsyncFileOpenerProcess(simtel_file) as fo:
            for tel_ids_list, wf_list, _, _, _, true_image_list, _peak_time_list, pedestal_per_sample_list, event_stat_list_per_event, i_event in fo:
                for tel_id, stats in zip(tel_ids_list, event_stat_list_per_event):
                    n_pe = stats['n_pe']
                    energy = stats['energy']
                    event_stat_list.append( (n_pe, energy) )
                if i_event % 100 == 0:
                    print(f"Processed {i_event} events for distribution plot from {simtel_file}")
    # plot the distribution using matplotlib

    energy_bins = np.logspace(np.log10(0.005), np.log10(50), bins)
    n_pe_bins = np.linspace(0, 2000, num=bins)
    plt.figure(figsize=(10,6))
    if type_data == 'energy':
        plt.title(f"Energy Distribution - {dataset} dataset")
        energies = [stat[1] for stat in event_stat_list]
        plt.hist(energies, bins=energy_bins, alpha=0.7, label=f"{dataset} events", color='blue', edgecolor='black')
    elif type_data == 'n_pe':
        plt.title(f"Number of Photoelectrons (n_pe) Distribution - {dataset} dataset")
        n_pes = [stat[0] for stat in event_stat_list]
        plt.hist(n_pes, bins=n_pe_bins, alpha=0.7, label=f"{dataset} events", color='blue', edgecolor='black')
    else:
        raise ValueError("type_data must be 'energy' or 'n_pe'")
    if type_data == 'energy':
        plt.xlabel("Energy (TeV)")
        plt.xscale('log')
    elif type_data == 'n_pe':
        plt.xlabel("Number of Photoelectrons (n_pe)")
        plt.xscale('log')
    plt.ylabel("Number of Events")
    plt.grid()
    # plt.yscale('log')
    plt.legend()
    plt.savefig(f"{dataset}_distribution_{type_data}.png")
    if show:
        plt.show()
    else:
        plt.close()
