"""``TriggerDataset``: a single source of truth for the gamma/NSB data feeding a
trigger chain.

It is a thin facade over ``SimTelTFDataset`` / ``SimTelTFDatasetConfig`` (the
streaming reader already used by ``TriggerChain.train_chain``). It owns the file
lists and every dataset knob, does the train/val split (fold-aware for
cross-validation), and hands back the two raw ``tf.data`` pipelines of
``(features, label)`` pairs. Turning those into the exact ``(inputs, y)`` tuples a
model expects (the "pack" step) stays in ``TriggerChain`` because it depends on
the model signature, not on the data.

Design points agreed for the package refactor:

* NSB augmentation rule: a single NSB file is densified by a random per-batch
  circular pixel roll (``nsb_roll_augment``), exactly as ``train_chain`` already
  did. ``nsb_roll_copies`` (fixed +1,+2,... duplicates) is also exposed.
* ``targets``: ``"class"`` (the binary gamma/NSB label, mandatory) plus the
  auxiliary ``"true_image"`` and ``"peak_time"`` maps, which the streaming reader
  emits on request, and ``"true_signal"``: the noise-free signal ``(B, 432, T)`` in ADC per patch and sample (HDF5 files
  converted with ``triggerkit-convert --true-signal``), cut to the window like the waveform and permuted with it by the
  rotations and the NSB roll. A gamma with fewer than 9 p.e. has zeros, the NSB too. It is a feature of the batch, no
  model reads it yet. Any other target raises ``NotImplementedError``.
* ``window``: a window that does not depend on the event (``Fixed`` / ``Full``, or a ``Window`` around a trigger given with ``align="given"``) is cut by the
  reader BEFORE the shuffle, so the shuffle buffer holds the window and not the whole datacube; the cut is the one of
  :meth:`triggerkit.alignment.SourcePlan.static_cut`. A source aligned on the fly by an upstream chain, or ``gated_by``, cuts after the batches instead. In both
  cases the batch carries ``features["window_start"]`` and ``features["t_trig"]``.
* Batch sizes: with a ``window`` or ``gated_by``, every batch has exactly ``batch_size`` events (XLA compiles one static shape), so the last, shorter batch of a pass is dropped:
  up to ``batch_size - 1`` events of a pass are not seen, and with ``gated_by`` or a window that drops events (the survivors are re-batched) the same holds for the survivors.
  Without a window and without ``gated_by`` (the default) the last batch of a pass is kept, shorter (a second shape to compile under XLA). Compare counts with
  ``compute_statistics``, which reads every event, not with the batches of a dataset.
* NSB and validation: the gamma files (and the extra types) are split between training and validation; the NSB is NOT, BY DEFAULT: ``max_nsb_samples_train`` and
  ``max_nsb_samples_val`` then both read the FIRST events of the same NSB files, so the validation NSB events are all among the training ones (measured: 30 of 30, and
  100 of 100 without caps). The roll of the NSB rows differs between the two (another seed), the events do not, and the NSB side of a validation metric is not
  independent of the training. To separate them: ``split_nsb=True`` (the NSB files split like the gamma files) or ``NsbSet(train_files, val=val_files)`` (separate sets).
* ``gated_by``: cascade training -- keep only the events one or more frozen
  upstream chains fire on, so a downstream stage learns on what reaches it. The
  gates see the whole datacube (two streaming TDSCAN filters on the same data);
  a gate that would need a shorter, trigger-aligned window (CNN) is refused.
* ``split="board"``: the trigger runs on 3 FPGA boards (B1X, B2X, B3X), so the label
  becomes one 0/1 per board, shape ``(B, 3)``: a board is positive when the event is a
  gamma (or a ``positive_types`` event, label 1) AND the true p.e. summed over the board's OWN patches (not its overlap, which
  belongs to a neighbour) reaches ``board_n_pe_min``. NSB is negative on every board.
  Needs ``true_image`` (added to ``targets``); pair with
  :class:`~triggerkit.models.layers.ScatterToBoards` on the model side.
* ``npe_weighting``: a :class:`~triggerkit.training.npe_weighting.NpeWeighting`. Every batch gets ``features["npe_channels"]``,
  shape ``(B, 4)`` (``(B, 3, 4)`` with ``split="board"``) = ``[label, positive weight, negative weight, in zone]``, computed from the n_pe
  the model sees: the event's ``n_pe`` feature, or the true p.e. on each board's own patches with ``split="board"``. The labels are not
  changed; the loss and the metrics read the channels (see ``triggerkit.training.npe_weighting``).
* ``gamma_rotations``: camera rotations (degrees, multiples of 120: this camera is 3-fold symmetric) the TRAINING gammas are randomly given, one per
  gamma and per pass: ``(0, 120, 240)`` triples what the model sees over the epochs. It is a pixel permutation of the waveform, the pedestal and the true
  image (so the board labels, computed afterwards, follow the rotated camera), of the 432 patches or of the 1296 pixels of a raw r0. The NSB and the other
  showers are not rotated, except on a real noise (``RealNoise``), where every row is (the gammas carry the real noise: turning only them would let a model
  tell the classes apart by the turned features of the real camera); the validation is not. The scalar truth of the batch (``azimuth``, ``xcore``, ``ycore``) is NOT turned on the fly: a regression target
  on them would be wrong for a rotated row (``triggerkit-convert --rotations`` and ``triggerkit-merge --rotations`` turn the truth when they write a file).
"""

import warnings

import numpy as np
class _LazyTensorFlow:
    """TensorFlow, imported when it is first used: only the ``tf.data`` path of this module needs it, and the package must import (and its numpy loaders
    work) where TensorFlow is not installed."""

    def __getattr__(self, name):
        import tensorflow

        return getattr(tensorflow, name)


tf = _LazyTensorFlow()

from triggerkit.alignment import plan_sources
from triggerkit.cascade import Full
from triggerkit.camera import sst1m
from triggerkit.data.simulation import PARTICLES, Simulation, Watch
from triggerkit.FileIO.paths import normalize_files
from triggerkit.Stages.TrainableThreshold import CHAIN_LOCK, chain_fired
from triggerkit.FileIO.FileOpenerCTAO import (
    AsyncFileOpenerProcess,
    SimTelTFDataset,
    SimTelTFDatasetConfig,
)

# Same scalar event features train_chain requested, kept on the stream so a
# downstream pack step (or a future regression target) can read them.
DEFAULT_EVENT_FEATURE_KEYS = (
    "n_pe", "ev_time", "energy", "azimuth", "altitude",
    "h_first_int", "xmax", "xcore", "ycore",
)


def _cut_true_signal(out):
    """The true signal comes on the whole datacube: bring it to the window of the waveform (same samples, from ``window_start``)."""
    if "true_signal" not in out:
        return
    length = tf.shape(out["waveform"])[-1]
    samples = out["window_start"][:, None] + tf.range(length, dtype=out["window_start"].dtype)[None, :]          # (B, L)
    out["true_signal"] = tf.gather(out["true_signal"], samples, axis=2, batch_dims=1)


class TriggerDataset:
    """Gamma/NSB data source for a trigger chain.

    Pass a list of gamma files and a list of NSB files. Everything else mirrors
    the knobs ``TriggerChain.train_chain`` used to take directly, so the default
    construction inside ``train_chain`` (when no dataset is given) reproduces the
    old behaviour exactly.

    Parameters
    ----------
    gamma_files, nsb_files : sequence of str
        Input files. Gammas are label 1 (as are the ``positive_types``), NSB label 0 (as are the extra negative types). A single NSB file is fine
        (it gets roll-augmented). ``gamma_files`` can also be a :class:`~triggerkit.data.simulation.Simulation`
        (then ``nsb_files`` is left out): its ``gamma`` and ``nsb`` sources are the training data, its ``proton`` /
        ``muon`` sources can be evaluated through ``watch``.
    train_on : tuple of str
        The sources the training reads: ``"gamma"`` and ``"nsb"`` always, plus ``"proton"`` and / or ``"muon"``. The binary label is
        gamma = 1 against everything else = 0; protons and muons are extra NEGATIVES (unless named in ``positive_types``: then label 1), with ``features["particle"]`` (their code) and
        ``features["particle_weight"]`` (their ``negative_weights``, 1 for gammas, NSB and positive types) so the loss can count them less, or not at all. Their
        files are split between training and validation like the gamma files (``percent_validation`` / ``n_folds``).
    positive_types : tuple of str
        Extra types of ``train_on`` that are POSITIVES (label 1, like the gammas) instead of negatives: ``("muon",)`` trains the trigger to fire on the muons as well as the
        gammas. Their n_pe is weighted by ``npe_weighting`` like a gamma's, they are never down-weighted, and ``negative_weights`` does not apply to them. ``features["particle"]``
        still says which type an event is (the label no longer does).
    split_nsb : bool
        Split the NSB FILES between training and validation like the gamma files (``percent_validation`` / ``n_folds``), instead of sharing them (the default: the validation NSB events are then
        training ones). On a :class:`~triggerkit.data.real_noise.RealNoise` the merged showers of each split also meet only the noise of that split's files, so a validation shower never sits
        on a noise event the training saw. Needs several NSB files (with one, the split is empty: a warning, and the file is shared). When the NSB comes as separate sets (a file to train on, a file
        to validate on), give them as ``NsbSet(train_files, val=val_files)`` instead: nothing is split, and ``split_nsb=True`` with it is an error.
    negative_weights : dict {particle: weight} or None
        Weight of the events of the extra types as negatives (default 1). With ``npe_weighting`` it multiplies their negative weight in
        ``features["npe_channels"]``; without it, use ``features["particle_weight"]`` as the sample weight.
    max_extra_samples_train, max_extra_samples_val : int or None
        Cap on the events read per extra type.
    watch : sequence of str or Watch, or None
        Sources evaluated, not learned from (``"proton"``, ``"muon"``, or ``"gamma"``; a type the training reads is watched on its validation files):
        :meth:`watch_datasets` gives one
        ``tf.data`` per entry, read like the validation gammas (not shuffled, no NSB), every batch carrying ``features["particle"]``.
    watch_max : int or None
        Cap on the events READ per watched source (``None``: all). A capped source is only a sample of the written events: a
        statistic that divides by the simulated total has to scale it by the same fraction (the statistics step does).
    batch_size : int
        Events per batch (default 4096). With a ``window`` or ``gated_by`` every batch has exactly this size (see "Batch sizes" above).
    tel_id_only : int or None
        Keep only this telescope id for the showers (gamma, proton, muon); not applied to the NSB. Default 1, the one telescope of the converted SST-1M
        files; ``None`` keeps every telescope. A file with no event of that telescope is read for nothing, with a warning.
    n_pe_{min,max}_{train,val} : float or None
        Per-split ``n_pe`` window of the SHOWERS (gammas, and also the extra types, protons / muons, trained or watched); not applied to the NSB. STRICT: ``min < n_pe < max`` (an event at exactly ``min`` or ``max`` is dropped), unlike
        the inclusive window of an :class:`~triggerkit.training.npe_weighting.NpeWeighting`.
    max_{gamma,nsb}_samples_{train,val} : int or None
        Per-split global caps.
    load_ram : bool
        Cache the whole split in RAM (faster, memory-hungry), for the training AND the validation split.
    waveform_level : {"r0", "r1"}
        Which table the waveform is read from (default ``"r0"``): ``"r0"`` reads ``r0alpha`` (the FADC output, 432 patches) when the file has it, else
        computes the FADC of the raw ``r0`` (1296 pixels); ``"r1"`` reads the ``r1`` table (a copy of the alpha in the simulation files), and refuses a file
        without it. See :mod:`triggerkit.FileIO.layout`.
    percent_validation : float
        Fraction of the files held out for validation when ``n_folds == 1`` (the LAST files of each list): the gamma files, the files of the extra types
        (protons, muons), and the NSB files with ``split_nsb=True``.
    n_folds, fold : int
        K-fold cross-validation over the gamma file list (and the extra types). ``n_folds == 1`` falls back to the tail ``percent_validation`` split.
        The NSB files are shared across folds unless ``split_nsb=True`` (then split the same way) or given as ``NsbSet(train, val=...)``.
    targets : tuple of str
        Which targets the pipeline carries: ``"class"`` (mandatory), optionally
        ``"true_image"`` / ``"peak_time"`` / ``"true_signal"``. Other values raise ``NotImplementedError``.
    gated_by : TriggerChain, sequence of TriggerChain, or None
        Frozen upstream chain(s): only the events EVERY one of them fires on are
        kept, in both splits, after the NSB roll augmentation (so the gate sees the
        same NSB as the trained chain). Each gate must be compiled and see the whole
        datacube. The per-split caps (``max_*_samples_*``) count events READ, before
        the gate; the gate runs again at every epoch (the NSB rolls change).
    split : {None, "board"}
        ``"board"``: per-board labels ``(B, 3)`` instead of one label per event (see above).
    board_n_pe_min : float
        With ``split="board"``: minimum true p.e. on a board's own patches for a gamma to
        count as a positive for that board. It sets the ``(B, 3)`` labels only: a loss that reads
        ``features["npe_channels"]`` (``npe_weighting``) does not read it.
    npe_weighting : NpeWeighting or None
        Adds ``features["npe_channels"]`` (see above). ``None``: nothing is added.
    window : Window, Fixed, Full or None
        The samples every event is given (see :mod:`triggerkit.alignment`): ``Fixed(start, length)`` / ``Full()`` for the same samples
        everywhere, or ``Window(length, offset)``, ``length`` samples starting ``offset`` samples before a trigger. A ``Window`` needs
        every source to be aligned: ``align='given'`` (``NsbSet(..., at=22)``: cut around that sample, nothing computed) or
        ``align='on_the_fly'`` (the default of the sources with ``align_with``). The waveforms of the batches then have the window's
        length, and ``features["t_trig"]`` / ``features["window_start"]`` say where.
    align_with, observe, trig_time
        The upstream chain that aligns on the fly (a compiled ``TriggerChain`` built for the samples it ``observe`` s, e.g.
        ``Fixed(16, 50)``), and how its trigger time is read: ``trig_time="rising"`` (default: the first sample above the threshold),
        ``"falling"`` or ``"middle"`` (see :mod:`triggerkit.cascade`). The events it does not fire on are dropped, in both splits, at every epoch
        (like ``gated_by``); a NSB that says it was made by a trigger (``made_by``) is checked against it.
    gamma_rotations : tuple of int
        Rotations in degrees (multiples of 120) drawn at random for each training gamma (each training row on a ``RealNoise``), e.g. ``(0, 120, 240)``;
        ``(0,)``: none. Training only; the truth features ``azimuth`` / ``xcore`` / ``ycore`` are not turned.
    nsb_roll : bool
        Give each NSB window a random circular rotation of its pixel index (the default, as ``train_chain`` always did): it multiplies a triggerless NSB and
        blurs its pedestal. ``False`` for a NSB a trigger fired on, whose fluctuation sits where that trigger looked: a rotation would move it away from there.
    event_feature_keys : tuple of str
        The per-event truth values put in ``features`` (default ``DEFAULT_EVENT_FEATURE_KEYS``: ``n_pe``, ``ev_time``, ``energy``, ``azimuth``, ``altitude``, ``h_first_int``, ``xmax``,
        ``xcore``, ``ycore``; -1 where a file does not have one). ``npe_weighting`` needs ``"n_pe"`` among them unless ``split="board"``.
    opener_cls : class
        The class that opens and reads a file (default :class:`~triggerkit.FileIO.AsyncFileOpener.AsyncFileOpenerProcess`: each file is read in its own process).
    seed : int
        Seeds every random choice of the dataset (default 1337): the shuffle and the NSB roll of the training, the NSB roll of the validation (``seed + 2905``),
        the order of a validation read from RAM, and the ``gamma_rotations`` (``seed + 4711``). The same seed gives the same events in the same order; the
        weights of a model are seeded separately (``keras.utils.set_random_seed``).
    """

    def __init__(
        self,
        gamma_files,
        nsb_files=None,
        *,
        train_on=("gamma", "nsb"),
        negative_weights=None,
        positive_types=(),
        split_nsb=False,
        max_extra_samples_train=None,
        max_extra_samples_val=None,
        watch=None,
        watch_max=None,
        batch_size=4096,
        tel_id_only=1,
        n_pe_min_train=None,
        n_pe_max_train=None,
        n_pe_min_val=None,
        n_pe_max_val=None,
        max_gamma_samples_train=None,
        max_gamma_samples_val=None,
        max_nsb_samples_train=None,
        max_nsb_samples_val=None,
        load_ram=True,
        waveform_level="r0",
        percent_validation=0.2,
        n_folds=1,
        fold=0,
        targets=("class",),
        gated_by=None,
        split=None,
        board_n_pe_min=10.0,
        npe_weighting=None,
        window=None,
        align_with=None,
        observe=None,
        trig_time="rising",
        gamma_rotations=(0,),
        nsb_roll=True,
        event_feature_keys=DEFAULT_EVENT_FEATURE_KEYS,
        opener_cls=AsyncFileOpenerProcess,
        seed=1337,
    ):
        if isinstance(gamma_files, Simulation):
            if nsb_files is not None:
                raise ValueError("TriggerDataset(sim): the NSB files are the Simulation's, do not pass nsb_files too.")
            self.simulation = gamma_files
            for particle in ("gamma", "nsb"):
                if particle not in self.simulation:
                    raise ValueError(f"the Simulation has no {particle!r} source: it is needed to train.")
            gamma_files, nsb_files = self.simulation.files("gamma"), self.simulation.files("nsb")
        else:
            if nsb_files is None:
                raise TypeError("TriggerDataset(gamma_files, nsb_files): nsb_files is missing (or give one Simulation).")
            self.simulation = Simulation.from_lists(gamma_files, nsb_files)
            gamma_files, nsb_files = self.simulation.files("gamma"), self.simulation.files("nsb")          # the lists the Simulation expanded (a glob pattern is not a file)
        self.gamma_files = normalize_files(gamma_files, name="gamma_files")
        self.nsb_files = normalize_files(nsb_files, name="nsb_files")

        train_on = tuple(train_on)
        if not {"gamma", "nsb"} <= set(train_on) or set(train_on) - set(PARTICLES) or len(set(train_on)) != len(train_on):
            raise ValueError(f"train_on={train_on!r}: it must hold 'gamma' and 'nsb' (once each), plus 'proton' and / or 'muon'.")
        self.train_on = train_on
        self.extra_types = [p for p in ("proton", "muon") if p in train_on]
        for p in self.extra_types:
            if p not in self.simulation:
                raise ValueError(f"train_on has {p!r} but the Simulation has no such source.")
        positive_types = tuple(positive_types)
        if set(positive_types) - set(self.extra_types) or len(set(positive_types)) != len(positive_types):
            raise ValueError(f"positive_types={positive_types!r}: only the extra types of train_on {self.extra_types} can be positives (once each).")
        self.positive_types = positive_types
        negative_weights = dict(negative_weights or {})
        both = set(negative_weights) & set(positive_types)
        if both:
            raise ValueError(f"negative_weights for {sorted(both)}, which are positive_types: a positive has no negative weight.")
        bad = set(negative_weights) - set(self.extra_types)
        if bad:
            raise ValueError(f"negative_weights for {sorted(bad)}: only the extra types of train_on {self.extra_types} have one.")
        for p, w in negative_weights.items():
            if not float(w) >= 0.0:
                raise ValueError(f"negative_weights[{p!r}] must be >= 0, got {w}")
        self.negative_weights = {p: float(negative_weights.get(p, 1.0)) for p in self.extra_types}
        self.split_nsb = bool(split_nsb)
        nsb_source = self.simulation.sources.get("nsb") if getattr(self, "simulation", None) is not None else None
        self.nsb_val_files = list(getattr(nsb_source, "val", None) or [])           # NsbSet(files, val=...): the NSB files of the validation, given as such
        if self.nsb_val_files and self.split_nsb:
            raise ValueError("NsbSet(val=...) already gives the NSB files of the validation: do not pass split_nsb=True too.")
        self.max_extra_samples_train, self.max_extra_samples_val = max_extra_samples_train, max_extra_samples_val
        self.watch = [Watch(item) if isinstance(item, str) else item for item in (watch or ())]
        for item in self.watch:
            if not isinstance(item, Watch):
                raise TypeError(f"watch entries are a particle name or a Watch, not {type(item).__name__}.")
            if item.particle not in self.simulation:
                raise ValueError(f"watch: the Simulation has no {item.particle!r} source.")
        names = [item.label for item in self.watch]
        if len(set(names)) != len(names):
            raise ValueError(f"watch: duplicate names {names}; give a name= to tell them apart.")
        if watch_max is not None and int(watch_max) <= 0:
            raise ValueError(f"watch_max must be > 0, got {watch_max}")
        self.watch_max = None if watch_max is None else int(watch_max)

        self.window, self.align_with, self.observe, self.trig_time = window, align_with, observe, trig_time
        # how each trained source is brought to the window (None: the batches are the whole datacube)
        self._plans = plan_sources(self.simulation, ["gamma", "nsb", *self.extra_types], window=window, align_with=align_with,
                                   observe=observe, trig_time=trig_time)
        self._watch_plans = {}
        for item in self.watch:
            overrides = {item.particle: (item.align, item.window)} if (item.align is not None or item.window is not None) else None
            self._watch_plans[item.label] = plan_sources(self.simulation, [item.particle], window=window, align_with=align_with,
                                                        observe=observe, trig_time=trig_time, overrides=overrides) \
                if (window is not None or overrides) else None

        self.batch_size = batch_size
        self.tel_id_only = tel_id_only
        self.n_pe_min_train = n_pe_min_train
        self.n_pe_max_train = n_pe_max_train
        self.n_pe_min_val = n_pe_min_val
        self.n_pe_max_val = n_pe_max_val
        self.max_gamma_samples_train = max_gamma_samples_train
        self.max_gamma_samples_val = max_gamma_samples_val
        self.max_nsb_samples_train = max_nsb_samples_train
        self.max_nsb_samples_val = max_nsb_samples_val
        self.load_ram = load_ram
        self.waveform_level = waveform_level
        self.percent_validation = max(0.0, min(1.0, percent_validation))
        self.event_feature_keys = tuple(event_feature_keys)
        self.opener_cls = opener_cls
        self.seed = seed

        if n_folds < 1:
            raise ValueError(f"n_folds must be >= 1, got {n_folds}")
        if not (0 <= fold < n_folds):
            raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
        self.n_folds = n_folds
        self.fold = fold

        if split not in (None, "board"):
            raise ValueError(f"split must be None or 'board', got {split!r}")
        self.split = split
        self.board_n_pe_min = float(board_n_pe_min)
        self.npe_weighting = npe_weighting
        if npe_weighting is not None and split != "board" and "n_pe" not in event_feature_keys:
            raise ValueError("npe_weighting needs the 'n_pe' event feature (or split='board', which uses the true image)")

        self.targets = tuple(targets)
        if split == "board" and "true_image" not in self.targets:
            self.targets += ("true_image",)       # the per-board p.e. sums come from it
        self._validate_targets()

        if gated_by is None:
            self.gated_by = []
        elif isinstance(gated_by, (list, tuple)):
            self.gated_by = list(gated_by)
        else:
            self.gated_by = [gated_by]
        for k, gate in enumerate(self.gated_by):
            if getattr(gate, "model", None) is None:
                raise ValueError(f"gated_by[{k}] has no model: call compile_chain() first.")
            if gate.num_samples != getattr(gate, "file_num_samples", gate.num_samples):
                raise ValueError(
                    f"gated_by[{k}] takes {gate.num_samples} of the {gate.file_num_samples} "
                    "samples: a gate must see the whole datacube (use TriggerCascade windows "
                    "for windowed stages).")
            if gate.num_pixels != self.gated_by[0].num_pixels:
                raise ValueError("all gated_by chains must take the same number of pixels.")

        self.nsb_roll = bool(nsb_roll)
        self.gamma_rotations = tuple(int(r) % 360 for r in gamma_rotations)
        if not self.gamma_rotations or len(set(self.gamma_rotations)) != len(self.gamma_rotations):
            raise ValueError(f"gamma_rotations={tuple(gamma_rotations)!r}: give each rotation once, e.g. (0, 120, 240).")
        self._rotation_index = self._pixel_rotation_index = None
        if self.gamma_rotations != (0,):
            from triggerkit.augment import rotation_index
            from triggerkit.models.boards import patch_geometry

            geometry = patch_geometry()          # raises for an angle that is not an exact symmetry of the camera
            self._rotation_index = np.stack([np.arange(len(geometry.pix_x)) if r == 0 else rotation_index(geometry, r)
                                             for r in self.gamma_rotations]).astype(np.int64)         # (R, 432)
            pixels = self._pixel_geometry()      # the same rotations of the 1296 pixels, for a raw r0 (the patch of a turned pixel is the turned patch)
            self._pixel_rotation_index = np.stack([np.arange(sst1m.N_PIXELS) if r == 0 else rotation_index(pixels, r)
                                                   for r in self.gamma_rotations]).astype(np.int64)   # (R, 1296)

    # ------------------------------------------------------------------ #
    #: Targets the streaming reader can emit today.
    SUPPORTED_TARGETS = ("class", "true_image", "peak_time", "true_signal")

    def _validate_targets(self):
        if "class" not in self.targets:
            raise ValueError(
                f"targets={self.targets!r}: 'class' is mandatory (it is the "
                "gamma/NSB label the trigger is trained on)."
            )
        unsupported = [t for t in self.targets if t not in self.SUPPORTED_TARGETS]
        if unsupported:
            raise NotImplementedError(
                f"targets={self.targets!r}: {unsupported} not implemented. "
                f"Supported today: {self.SUPPORTED_TARGETS}."
            )

    # ------------------------------------------------------------------ #
    def _split(self, files, what="gamma"):
        files = list(files)
        if self.n_folds == 1:
            if self.percent_validation <= 0.0:
                return list(files), []
            n_val = int(len(files) * self.percent_validation)
            if n_val == 0:
                warnings.warn(
                    f"percent_validation={self.percent_validation} of {len(files)} {what} "
                    "file(s) rounds to 0 validation files: there will be NO validation "
                    "split. Pass more files or a larger percent_validation.",
                    stacklevel=3)
                return list(files), []
            return files[:-n_val], files[-n_val:]

        # K-fold: contiguous chunks (files are typically sorted; the caller can
        # pre-shuffle the list with a fixed seed if a random assignment is wanted).
        n = len(files)
        bounds = [round(i * n / self.n_folds) for i in range(self.n_folds + 1)]
        lo, hi = bounds[self.fold], bounds[self.fold + 1]
        if hi <= lo:
            warnings.warn(
                f"fold {self.fold} of {self.n_folds} is empty ({n} {what} file(s)): "
                "no validation split.", stacklevel=3)
        return files[:lo] + files[hi:], files[lo:hi]

    def split_files(self):
        """Return ``(train_gamma_files, val_gamma_files)`` for the current fold.

        ``n_folds == 1`` -> tail ``percent_validation`` split (old behaviour).
        ``n_folds > 1``  -> gamma files chunked into ``n_folds`` contiguous folds;
        the current ``fold`` is validation, the rest is training. The NSB files
        are split by :meth:`split_nsb_files` (shared unless ``split_nsb=True`` or ``NsbSet(val=...)``).
        """
        return self._split(self.gamma_files, "gamma")

    def split_nsb_files(self):
        """``(train_nsb_files, val_nsb_files)``: the NSB files split like the gamma files with ``split_nsb=True``, else all of them for both (shared)."""
        if self.nsb_val_files:
            return list(self.nsb_files), list(self.nsb_val_files)
        if not self.split_nsb:
            return list(self.nsb_files), list(self.nsb_files)
        train, val = self._split(self.nsb_files, "nsb")
        return (train, val) if val else (list(self.nsb_files), list(self.nsb_files))          # one file: nothing to split (warned by _split), shared

    def split_extra_files(self):
        """``{particle: (train_files, val_files)}`` of the extra training types, split like the gamma files."""
        return {p: self._split(self.simulation.files(p), p) for p in self.extra_types}

    # ------------------------------------------------------------------ #
    def _config(self, *, training):
        """Build the ``SimTelTFDatasetConfig`` for the train or val split.

        Mirrors the two configs ``train_chain`` used to build inline: train
        shuffles and uses the train-side caps/n_pe window and roll seed 1337; val
        does not shuffle and uses the val-side caps/window and roll seed 4242.
        """
        if training:
            n_pe_min, n_pe_max = self.n_pe_min_train, self.n_pe_max_train
            max_gamma, max_nsb = self.max_gamma_samples_train, self.max_nsb_samples_train
            shuffle, roll_seed = True, self.seed
        else:
            n_pe_min, n_pe_max = self.n_pe_min_val, self.n_pe_max_val
            max_gamma, max_nsb = self.max_gamma_samples_val, self.max_nsb_samples_val
            shuffle, roll_seed = False, self.seed + 2905  # 1337 -> 4242, as before

        return SimTelTFDatasetConfig(
            # gated: read big batches so the gate model runs on many events at once;
            # the survivors are re-batched to batch_size in _gate()
            batch_size=max(self.batch_size, 1024) if self.gated_by else self.batch_size,
            shuffle_samples=shuffle,
            reseed_each_pass=not training,               # validation: every pass is the same events in the same order, with the same NSB rolls
            sample_shuffle_buffer=10000,
            seed=self.seed,
            load_ram=self.load_ram,
            permute_cache=True,                          # the validation read from RAM in a random order (fixed seed, same at every pass), not the gammas first and the NSB last
            interleave_files=True,
            waveform_level=self.waveform_level,
            gamma_tel_id_only=self.tel_id_only,
            gamma_n_pe_max=n_pe_max,
            gamma_n_pe_min=n_pe_min,
            gamma_skip_if_missing_n_pe=True,
            emit_true_image=("true_image" in self.targets),
            emit_peak_time=("peak_time" in self.targets),
            emit_true_signal=("true_signal" in self.targets),
            real_noise=self._real_noise_for(training),
            include_event_features=True,
            event_feature_keys=self.event_feature_keys,
            nsb_skip_original_events=False,
            nsb_roll_copies=0,
            nsb_roll_axis=1,
            nsb_roll_augment=self.nsb_roll,
            nsb_roll_seed=roll_seed,
            max_gamma_samples_total=max_gamma,
            max_nsb_samples_total=max_nsb,
            max_samples_by_label=({PARTICLES[p]: (self.max_extra_samples_train if training else self.max_extra_samples_val)
                                   for p in self.extra_types
                                   if (self.max_extra_samples_train if training else self.max_extra_samples_val) is not None} or None),
            repeat=False,
            ignore_errors=True,
        )

    def _check_real_noise(self, real_noise):
        """Everything that would otherwise fail INSIDE the pipeline, where ``ignore_errors`` only skips the file with a warning.

        The real files are read now; the window of every source that is not aligned on a trigger must fit the samples of the real data (the merged events have those, not the
        82 of the simulation files: ``Fixed(16, 50)`` does not fit 50); and the NSB roll, which would turn the pixels of the real noise rows only, is flagged.
        """
        n_samples = real_noise.n_samples
        if real_noise.target_sample >= n_samples:
            raise ValueError(f"RealNoise(target_sample={real_noise.target_sample}) is outside the {n_samples} samples of the real noise: every gamma would be put on pure noise")
        if real_noise.target_sample - real_noise.max_shift < 0 or real_noise.target_sample + real_noise.max_shift >= n_samples:
            warnings.warn(f"RealNoise(target_sample={real_noise.target_sample}, max_shift={real_noise.max_shift}) can put the peak outside the {n_samples} samples of the real noise: the part of "
                          "the pulse that leaves the window is cut, and a gamma whose whole pulse leaves it is skipped", UserWarning, stacklevel=3)
        for particle, plan in (self._plans or {}).items():
            if plan.mode == "on_the_fly":
                continue
            try:
                plan.static_cut(n_samples)
            except ValueError as exc:
                raise ValueError(f"{particle}: the window {plan.window} does not fit the {n_samples} samples of the real noise (the merged events have the samples of the real "
                                 f"data, not those of the simulation files): {exc}") from exc
        if self.nsb_roll:
            warnings.warn("RealNoise with nsb_roll=True: the NSB rows are rolled on the pixel axis but the gammas are merged on UNROLLED real noise, so the two classes differ "
                          "by the broken neighbour correlations of the rolled rows, which a model can learn. Pass nsb_roll=False.", UserWarning, stacklevel=3)

    def _real_noise_for(self, training):
        """The :class:`~triggerkit.data.real_noise.RealNoise` of the split (only the files of that split with ``split_nsb``), or ``None``."""
        real_noise = self._real_noise()
        if real_noise is None or not self.split_nsb:
            return real_noise
        return real_noise.subset(self.split_nsb_files()[0 if training else 1])

    def _real_noise(self):
        """The :class:`~triggerkit.data.real_noise.RealNoise` that is the NSB source of this dataset, or ``None``."""
        from triggerkit.data.real_noise import RealNoise
        nsb = self.simulation.sources.get("nsb")
        return nsb if isinstance(nsb, RealNoise) else None

    @staticmethod
    def _check_files(files, true_signal=None, raw=False, level="r0"):
        """What a reader error would only turn into a silently skipped file (``ignore_errors``), checked now on the HDF5 ``files`` (a simtel file is read as it is, nothing to check):
        a waveform table must be there and a raw ``r0`` must be ``(1296, T)`` (an older layout is refused, see :mod:`triggerkit.FileIO.layout`); with ``true_signal`` the table
        ``true_signal`` must hold that column (``"true_signal_r0_alpha"`` for the feature, ``"true_signal_r0"`` to merge onto a real noise); with ``raw`` a raw ``r0`` must exist."""
        import h5py
        from triggerkit.FileIO import layout
        for path in files:
            if not str(path).endswith((".h5", ".hdf5")):
                if true_signal or raw:
                    raise ValueError(f"{path!r}: the true signal and the raw r0 are read from HDF5 files converted with `triggerkit-convert`")
                continue
            with h5py.File(path, "r") as f:
                layout.check_file(path, level)
                tables = layout.waveform_tables(f)
                if raw and layout.R0 not in tables:
                    raise ValueError(f"{path!r} has no raw r0 table: convert it again with `triggerkit-convert --waveform r0` (or both)")
                if true_signal:
                    if layout.TRUE_SIGNAL not in f:
                        raise ValueError(f"{path!r} has no {layout.TRUE_SIGNAL}: convert it again with `triggerkit-convert --true-signal`")
                    group = f[layout.TRUE_SIGNAL]
                    if not all(true_signal in (group[name].dtype.names or ()) for name in group):
                        raise ValueError(f"{path!r}: the true_signal table has no {true_signal} column (it was converted before the layout 'true_signal_r0 / true_signal_r0_alpha'): convert it "
                                         "again with `triggerkit-convert --true-signal`")

    def _reader(self, gamma_files, *, training, extra_files=None):
        """``(reader, static)``: the ``SimTelTFDataset`` of a gamma-file subset, its files checked, and whether the window is cut by the reader (``static``: it does not
        depend on the event). What the ``tf.data`` path (:meth:`_dataset`) and the numpy one (:mod:`triggerkit.data.keras_dataset`) both read from."""
        real_noise = self._real_noise()
        if real_noise is not None:
            self._check_real_noise(real_noise)
        shower_files = [*gamma_files, *(f for files in (extra_files or {}).values() for f in files)]
        if real_noise is not None:
            # merging onto a real noise: the pixel signal of the gammas (true-signal) or their raw r0 (r0); the true signal of the batch is the merged one, not read
            self._check_files(shower_files, true_signal="true_signal_r0" if real_noise.signal == "true-signal" else None, raw=real_noise.signal == "r0", level=self.waveform_level)
        else:
            self._check_files(shower_files, true_signal="true_signal_r0_alpha" if "true_signal" in self.targets else None, level=self.waveform_level)
            self._check_files([*(self.nsb_files or []), *self.nsb_val_files], level=self.waveform_level)
        nsb_files = self.split_nsb_files()[0 if training else 1]
        config = self._config(training=training)
        # a window that does not depend on the event (no source aligned on a trigger) is cut by the reader, before the shuffle: its buffer then holds
        # 50 samples of an event and not 82. The gates need the whole datacube, so with them the cut stays after.
        static = self._plans is not None and not self.gated_by and not self._drops_events(self._plans)
        if static:
            config.crop = {PARTICLES[particle]: plan for particle, plan in self._plans.items()}
        reader = SimTelTFDataset(
            gamma_files=gamma_files,
            nsb_files=nsb_files,
            opener_cls=self.opener_cls,
            config=config,
            extra_files={PARTICLES[p]: files for p, files in (extra_files or {}).items() if files},
        )
        return reader, static

    def _dataset(self, gamma_files, *, training, extra_files=None):
        """Raw ``tf.data`` of ``(features, label)`` for a gamma-file subset.

        ``features`` is the dict emitted by ``SimTelTFDataset`` (waveform,
        pedestal, event_id, tel_id, and the scalar event features). Packing to
        model inputs happens downstream.
        """
        reader, static = self._reader(gamma_files, training=training, extra_files=extra_files)
        nsb_files = reader.nsb_files
        ds = reader.dataset()
        # read from RAM, the number of events is known, so the number of full batches too: _full_batches tells it to tf.data, whose filter would otherwise
        # make it unknown (Keras then warns "Your input ran out of data" at the end of every epoch). Not with a gate or a trigger alignment: they drop events.
        self._known_events = reader.n_cached_events if not self.gated_by and not (self._plans is not None and self._drops_events(self._plans)) else None
        if self.extra_types:
            ds = self._particle_codes(ds)                     # the codes of the reader's labels, before they become binary
        if self.gated_by:
            ds = self._gate(ds)
        if self._plans is not None:
            ds = self._full_batches(ds) if static else self._align(ds, self._plans)
        if self.extra_types:
            ds = self._binary_label(ds)
        else:
            ds = self._particle_codes(ds)
        if training and self._rotation_index is not None:
            ds = self._rotate_gammas(ds)               # before the board labels: they are computed from the rotated true image
        if self.npe_weighting is not None:         # before the board labels replace the event label: the channels come from the gamma flag
            ds = self._npe_channels(ds)
        ds = self._board_labels(ds) if self.split == "board" else ds
        files = {"gamma": list(gamma_files), "nsb": list(nsb_files), **{p: list(f) for p, f in (extra_files or {}).items()}}
        self._splits = {**getattr(self, "_splits", {}), ("train" if training else "val"): {"files": files, "ds": ds, "in_ram": reader.n_cached_events is not None}}
        return ds

    def _align(self, ds, plans, label_names=None):
        """Bring the events to the window: cut (or align on the fly) the waveforms, drop what the upstream chain does not fire on, re-batch.

        Adds ``features["t_trig"]`` (the trigger sample, -1 when the source is not aligned) and ``features["window_start"]``.
        """
        names = label_names or {PARTICLES[p]: p for p in PARTICLES}
        if not self._drops_events(plans) and self._tf_cut_possible(plans.values()):
            # nothing is refused and the cut is the same arithmetic for every event: tensor operations, no Python function in the pipeline
            cutter = self._tf_cutter({code: plans[name] for code, name in names.items() if name in plans})
            return self._full_batches(ds.map(cutter))

        def apply(wf, ped, label):
            wf, ped, label = wf.numpy(), ped.numpy(), label.numpy().reshape(-1)
            keep, parts_wf, parts_ped, trig, start = [], [], [], [], []
            for code in np.unique(label):
                rows = np.flatnonzero(label == code)
                res = plans[names[int(code)]].apply(wf[rows, 0], ped[rows])
                ok = res["passed"]
                keep.append(rows[ok]); parts_wf.append(res["wf"]); parts_ped.append(res["ped"])
                trig.append(res["t_trig"][ok]); start.append(res["start"][ok])
            order = np.argsort(np.concatenate(keep), kind="stable") if keep else np.zeros(0, dtype=np.int64)
            cat = lambda parts, empty: np.concatenate(parts)[order] if parts else empty
            return (np.concatenate(keep)[order].astype(np.int64),
                    cat(parts_wf, np.zeros((0, wf.shape[2], 0), np.uint16))[:, None],
                    cat(parts_ped, np.zeros((0, wf.shape[2]), np.int32)),
                    cat(trig, np.zeros(0, np.int64)).astype(np.int64), cat(start, np.zeros(0, np.int64)).astype(np.int64))

        def align(features, label):
            keep, wf, ped, trig, start = tf.py_function(apply, [features["waveform"], features["pedestal"], label],
                                                       [tf.int64, features["waveform"].dtype, features["pedestal"].dtype, tf.int64, tf.int64])
            keep.set_shape([None]); trig.set_shape([None]); start.set_shape([None])
            wf.set_shape([None, 1, None, None]); ped.set_shape([None, None])
            if not drops:
                # every event passes (nothing is aligned on a trigger): ``keep`` is the identity, so no feature is copied by a gather
                out = dict(features)
                out["waveform"], out["pedestal"], out["t_trig"], out["window_start"] = wf, ped, trig, start
                _cut_true_signal(out)
                return out, label
            out = {key: tf.gather(value, keep) for key, value in features.items()}
            out["waveform"], out["pedestal"], out["t_trig"], out["window_start"] = wf, ped, trig, start
            _cut_true_signal(out)
            return out, tf.gather(label, keep)

        drops = self._drops_events(plans)
        ds = ds.map(align)
        if drops:
            # the number of survivors changes: re-batch to full batches
            return ds.unbatch().batch(self.batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
        return self._full_batches(ds)

    def _full_batches(self, ds):
        """Only the batches of ``batch_size`` events, with that size static: the last one can be short, and XLA does not compile it."""
        size = self.batch_size
        ds = ds.filter(lambda features, label: tf.equal(tf.shape(label)[0], size))
        known = getattr(self, "_known_events", None)
        if known is not None:
            ds = ds.apply(tf.data.experimental.assert_cardinality(known // size))     # every batch is full but the last one: N // size full batches (checked by tf.data while it reads)

        def static_batch(features, label):
            return ({key: tf.ensure_shape(value, [size] + value.shape[1:].as_list()) for key, value in features.items()},
                    tf.ensure_shape(label, [size] + label.shape[1:].as_list()))

        return ds.map(static_batch).prefetch(tf.data.AUTOTUNE)

    @staticmethod
    def _tf_cut_possible(plans):
        """True when the cut can be written in tensor operations: every source has the same window length (or none cuts: ``Full``)."""
        lengths = {None if isinstance(plan.window, Full) else int(plan.window.length) for plan in plans}
        return len(lengths) == 1

    @staticmethod
    def _tf_cutter(plan_of_code, single=None):
        """``map`` function that cuts a batch to the window of its sources (``{label code: SourcePlan}``, or one ``single`` plan for every row).

        The arithmetic of :meth:`triggerkit.alignment.SourcePlan.static_cut`, on tensors: ``features["waveform"]`` ``(B, 1, P, T)`` -> ``(B, 1, P, L)``,
        ``window_start`` and ``t_trig`` ``(B,)`` int64, the true signal cut with it. A window that leaves the datacube is an error.
        """
        some = single if single is not None else next(iter(plan_of_code.values()))
        length = None if isinstance(some.window, Full) else int(some.window.length)

        def start_and_trigger(plan, n_t):
            if plan.mode == "given":
                window = plan.window
                start = tf.constant(plan.at - window.offset, tf.int64)
                if window.clamp:
                    start = tf.clip_by_value(start, tf.constant(0, tf.int64), n_t - window.length)
                return start, tf.constant(plan.at, tf.int64)
            if isinstance(plan.window, Full):
                return tf.constant(0, tf.int64), tf.constant(-1, tf.int64)
            return tf.constant(plan.window.start, tf.int64), tf.constant(-1, tf.int64)

        def cut(features, label):
            wf = features["waveform"]                                                  # (B, 1, P, T)
            n_t = tf.cast(tf.shape(wf)[-1], tf.int64)
            n_rows = tf.shape(wf)[0]
            if single is not None:
                start, trig = start_and_trigger(single, n_t)
                start, trig = tf.fill([n_rows], start), tf.fill([n_rows], trig)
            else:
                pairs = [start_and_trigger(plan_of_code[code], n_t) if code in plan_of_code else (tf.constant(-1, tf.int64), tf.constant(-1, tf.int64))
                         for code in range(len(PARTICLES))]
                rows = tf.cast(tf.reshape(label, (-1,)), tf.int32)
                start, trig = (tf.gather(tf.stack([pair[i] for pair in pairs]), rows) for i in (0, 1))
            width = n_t if length is None else tf.constant(length, tf.int64)
            inside = tf.logical_and(tf.reduce_all(start >= 0), tf.reduce_all(start + width <= n_t))
            tf.debugging.Assert(inside, ["the window leaves the datacube (or a source has no plan): window starts", start, "datacube samples", n_t])
            out = dict(features)
            if length is not None:
                samples = start[:, None] + tf.range(length, dtype=tf.int64)[None, :]
                out["waveform"] = tf.gather(wf, samples, axis=3, batch_dims=1)
            out["t_trig"], out["window_start"] = trig, start
            _cut_true_signal(out)
            return out, label

        return cut

    @staticmethod
    def _drops_events(plans):
        """True when a source is aligned on a trigger: the upstream chain can refuse an event, so the batches have to be rebuilt."""
        return any(plan.mode == "on_the_fly" for plan in plans.values())

    @staticmethod
    def _pixel_geometry():
        """The 1296-pixel SST-1M camera geometry (the input of the FADC stage), to turn a raw r0."""
        import astropy.units as u
        from ctapipe.instrument import CameraGeometry

        x, y = sst1m.pixel_positions().T
        return CameraGeometry(name="DigiCam pixels", pix_id=np.arange(len(x)), pix_x=x * u.m, pix_y=y * u.m, pix_area=np.ones(len(x)) * u.m ** 2,
                              pix_type="hexagonal")

    def _rotate_gammas(self, ds):
        """Give each gamma of the batch a random one of the ``gamma_rotations``: the same pixel permutation of its waveform, pedestal and maps.

        Each array is turned with the table of its own size on the pixel axis: 432 patches, or the 1296 pixels of a raw r0 (its pedestal too; the true image and
        the true signal stay per patch). On a REAL noise (:class:`~triggerkit.data.real_noise.RealNoise`) every row is turned, NSB and other showers too: the
        merged gammas carry the real noise, and turning only them would put the features of the real camera (dead pixels, stars, the pedestal pattern) at turned
        places in the gammas and at their own places in the NSB, a difference between the classes a model can learn."""
        n_rotations = int(self._rotation_index.shape[0])
        # one more row, the identity, for the rows that are not turned: the row 0 of the tables is the FIRST rotation asked for, not 0 degrees
        # (gamma_rotations=(120, 240) turned the NSB by 120 degrees)
        patches = tf.constant(np.vstack([self._rotation_index, np.arange(sst1m.N_PATCHES)[None, :]]))            # (R + 1, 432)
        pixels = tf.constant(np.vstack([self._pixel_rotation_index, np.arange(sst1m.N_PIXELS)[None, :]]))        # (R + 1, 1296)
        every_row = self._real_noise() is not None
        generator = tf.random.Generator.from_seed(int(self.seed) + 4711)             # seeded: two runs with the same seed give the same rotations (a bare tf.random.uniform did not)

        def turn(x, choice, axis):
            size = x.shape[axis]
            if size is not None:                                                                  # known when the graph is built
                if size not in (sst1m.N_PATCHES, sst1m.N_PIXELS):
                    raise ValueError(f"gamma_rotations: an array of {size} pixels on axis {axis} ({x.shape}), the rotations are known for {sst1m.N_PATCHES} "
                                     f"patches and {sst1m.N_PIXELS} pixels")
                perm = tf.gather(pixels if size == sst1m.N_PIXELS else patches, choice)      # (B, P): out[p] = in[perm[p]], the fold plumbing's convention
            else:
                size = tf.shape(x)[axis]
                tf.debugging.Assert(tf.logical_or(tf.equal(size, sst1m.N_PATCHES), tf.equal(size, sst1m.N_PIXELS)),
                                    ["gamma_rotations: the pixel axis is neither 432 patches nor 1296 pixels:", tf.shape(x)])
                perm = tf.cond(tf.equal(size, sst1m.N_PIXELS), lambda: tf.gather(pixels, choice), lambda: tf.gather(patches, choice))
            return tf.gather(x, perm, axis=axis, batch_dims=1)

        def rotate(features, label):
            draw = generator.uniform(tf.shape(features["particle"]), 0, n_rotations, dtype=tf.int32)
            choice = draw if every_row else tf.where(tf.equal(features["particle"], PARTICLES["gamma"]), draw, n_rotations)
            out = dict(features)
            out["waveform"] = turn(features["waveform"], choice, 2)                              # (B, 1, P, T)
            for key in ("pedestal", "true_image", "peak_time", "true_signal"):
                if key in features:
                    out[key] = turn(features[key], choice, 1)                                     # (B, P), (B, P, T) for the true signal
            return out, label

        return ds.map(rotate, num_parallel_calls=1)            # sequential: the generator is stateful, parallel calls would draw in a nondeterministic order

    def _binary_label(self, ds):
        """gamma (and the ``positive_types``) = 1 against everything else = 0, and ``features["particle_weight"]`` (the negative weight of the extra types)."""
        table = tf.constant([self.negative_weights.get(name, 1.0) for name in PARTICLES], dtype=tf.float32)
        positive_table = tf.constant([name == "gamma" or name in self.positive_types for name in PARTICLES])

        def to_binary(features, label):
            positive = tf.gather(positive_table, features["particle"])
            weight = tf.where(positive, 1.0, tf.gather(table, features["particle"]))      # a gamma (or a positive type) is never down-weighted
            return {**features, "particle_weight": weight}, tf.cast(positive, label.dtype)

        return ds.map(to_binary, num_parallel_calls=tf.data.AUTOTUNE)

    @staticmethod
    def _particle_codes(ds):
        """Add ``features["particle"]``, the event type code (``PARTICLES``): the label of the gamma / NSB stream (1 / 0)."""
        def add_particle(features, label):
            return {**features, "particle": tf.cast(tf.reshape(label, (-1,)), tf.int32)}, label

        return ds.map(add_particle, num_parallel_calls=tf.data.AUTOTUNE)

    def board_n_pe(self, true_image):
        """``(B, 3)`` true p.e. on each board's own patches, from a ``(B, 432)`` true image."""
        own = tf.constant(sst1m.board_own_mask().T.astype(np.float32))        # (432, 3)
        return tf.matmul(tf.cast(true_image, tf.float32), own)

    def _board_labels(self, ds):
        """Replace the event label by the per-board one, ``(B, 3)`` (see the module docstring)."""
        def to_board_labels(features, label):
            n_pe = self.board_n_pe(features["true_image"])
            positive = tf.logical_and(tf.equal(label, 1)[:, None], n_pe >= self.board_n_pe_min)
            return features, tf.cast(positive, label.dtype)

        return ds.map(to_board_labels, num_parallel_calls=tf.data.AUTOTUNE)

    def _npe_channels(self, ds):
        """Add ``features["npe_channels"]`` (see the module docstring): the n_pe of what the model sees (a board, or the event).

        The label of the channels is the EVENT's (1 = gamma), also with ``split="board"``: there the weighting replaces the ``board_n_pe_min``
        cut, which still sets the (B, 3) labels but is not read by a weighted loss.
        """
        def add_channels(features, label):
            if self.split == "board":
                n_pe = self.board_n_pe(features["true_image"])
                channels = self.npe_weighting.channels(tf.tile(tf.reshape(label, (-1, 1)), (1, n_pe.shape[1])), n_pe)
            else:
                channels = self.npe_weighting.channels(label, features["n_pe"])
            if "particle_weight" in features:                 # protons / muons as negatives count as much as they are told to
                weight = features["particle_weight"]
                weight = weight[:, None] if self.split == "board" else weight
                channels = tf.concat([channels[..., :2], (channels[..., 2] * weight)[..., None], channels[..., 3:]], axis=-1)
            return {**features, "npe_channels": channels}, label

        return ds.map(add_channels, num_parallel_calls=tf.data.AUTOTUNE)

    # ------------------------------------------------------------------ #
    def gate_mask(self, wf, ped):
        """Boolean (B,) mask of the events every ``gated_by`` chain fires on (numpy in/out)."""
        keep = np.ones(wf.shape[0], dtype=bool)
        for gate in self.gated_by:
            rows = np.flatnonzero(keep)
            if rows.size == 0:
                break
            with CHAIN_LOCK:                                # the train and the validation streams share the gate: the call and the decision on its score are one step
                out = gate.model(gate.pack_model_inputs(wf[rows], ped[rows]), training=False)       # numpy in: no tensor of one backend
                fired = chain_fired(gate.model, out)        # the gate's threshold comparison of its score, not a soft output against 0.5
            keep[rows[~fired]] = False
        return keep

    def _gate(self, ds):
        """Keep the events the gates fire on, then re-batch to full ``batch_size`` batches."""
        n_pix = self.gated_by[0].num_pixels
        n_t = self.gated_by[0].num_samples

        def mask(wf, ped):
            return self.gate_mask(wf.numpy().reshape(-1, n_pix, n_t).astype(np.uint16),
                                  ped.numpy().reshape(-1, n_pix).astype(np.int32))

        def gate(features, label):
            keep = tf.py_function(mask, [features["waveform"], features["pedestal"]], tf.bool)
            keep.set_shape([None])
            features = {key: tf.boolean_mask(value, keep) for key, value in features.items()}
            return features, tf.boolean_mask(label, keep)

        # drop_remainder: the number of survivors changes every epoch (NSB rolls, shuffle),
        # so the last batch can hold a single event, which XLA cannot compile
        return (ds.map(gate).unbatch().batch(self.batch_size, drop_remainder=True)
                .prefetch(tf.data.AUTOTUNE))

    # ------------------------------------------------------------------ #
    def watch_datasets(self):
        """``{name: tf.data}`` of the watched sources: ``(features, label)`` batches, ``features["particle"]`` = the type code.

        Read like the validation gammas (the validation n_pe window and telescope, no shuffling, no NSB, no roll); the label is the
        reader's (1) and means nothing here, use ``particle``. Not gated, not weighted: they are not learned from. A type the training
        also reads (``"gamma"``, or a type of ``train_on``) is watched on its VALIDATION files only, never on the files the model learns from.
        On a :class:`~triggerkit.data.real_noise.RealNoise` the watched showers are merged onto it like the trained ones (their files need the same conversion); its files and the window are checked like those of ``train_val_datasets`` (a file without the signal or a window that does not fit the real samples is refused here).
        """
        out = {}
        real_noise = self._real_noise()
        if real_noise is not None and self.watch:
            self._check_real_noise(real_noise)                  # as train_val_datasets: a window that does not fit the real samples is refused now, not inside the reader
        for item in self.watch:
            files = self._watch_files(item.particle)
            if real_noise is not None:
                self._check_files(files, true_signal="true_signal_r0" if real_noise.signal == "true-signal" else None, raw=real_noise.signal == "r0", level=self.waveform_level)
            config = self._config(training=False)
            config.max_gamma_samples_total = self.watch_max
            ds = SimTelTFDataset(gamma_files=files, nsb_files=[], opener_cls=self.opener_cls, config=config).dataset()
            code = PARTICLES[item.particle]

            def to_particle(features, label, code=code):
                return {**features, "particle": tf.fill(tf.shape(tf.reshape(label, (-1,))), code)}, label

            ds = ds.map(to_particle, num_parallel_calls=tf.data.AUTOTUNE)
            plans = self._watch_plans.get(item.label)
            if plans is not None:
                ds = self._align_watch(ds, plans[item.particle])
            out[item.label] = ds
        return out

    def _watch_files(self, particle):
        """The files a watched type is read from: all of them, or its validation files when the training reads that type too."""
        if particle == "gamma":
            files = self.split_files()[1]
        elif particle in self.extra_types:
            files = self.split_extra_files()[particle][1]
        else:
            return list(self.simulation[particle].files)
        if not files:
            raise ValueError(f"watch: {particle!r} is also a training type and has no validation file (percent_validation / n_folds): watching it would "
                             "measure the model on the events it learns from")
        return list(files)

    def _align_watch(self, ds, plan):
        """A watched source brought to its window: cut / aligned like the training sources, the batches keep the events that pass."""
        if plan.mode != "on_the_fly":                               # every event passes: the same cut in tensor operations
            return ds.map(self._tf_cutter({}, single=plan))

        def apply(wf, ped):
            res = plan.apply(wf.numpy()[:, 0], ped.numpy())
            ok = res["passed"]
            return (np.flatnonzero(ok).astype(np.int64), res["wf"][:, None], res["ped"], res["t_trig"][ok], res["start"][ok])

        def align(features, label):
            keep, wf, ped, trig, start = tf.py_function(apply, [features["waveform"], features["pedestal"]],
                                                       [tf.int64, features["waveform"].dtype, features["pedestal"].dtype, tf.int64, tf.int64])
            keep.set_shape([None]); trig.set_shape([None]); start.set_shape([None])
            wf.set_shape([None, 1, None, None]); ped.set_shape([None, None])
            out = {key: tf.gather(value, keep) for key, value in features.items()}
            out["waveform"], out["pedestal"], out["t_trig"], out["window_start"] = wf, ped, trig, start
            _cut_true_signal(out)
            return out, tf.gather(label, keep)

        return ds.map(align)

    def n_simulated(self, particle):
        """Showers simulated for a type of the Simulation (the denominator of "triggered / simulated")."""
        return self.simulation.simulated(particle)

    # ------------------------------------------------------------------ #
    def train_val_datasets(self):
        """Return ``(train_ds, val_ds)`` raw ``tf.data`` pipelines, and print what they hold (:meth:`summary`).

        ``val_ds`` is ``None`` when the split yields no validation files.
        """
        self._splits = {}
        train_files, val_files = self.split_files()
        extra = self.split_extra_files()
        train_ds = self._dataset(train_files, training=True, extra_files={p: tr for p, (tr, _) in extra.items()})
        val_ds = self._dataset(val_files, training=False, extra_files={p: va for p, (_, va) in extra.items()}) if val_files else None
        print(self.summary(), flush=True)
        return train_ds, val_ds

    def summary(self):
        """What the training and the validation hold, as a table: for each type, the files, the events and, with ``npe_weighting``, the events in its zone (``n_cut`` .. ``n_max``;
        per board with ``split="board"``: at least one board in the zone). Printed by :meth:`train_val_datasets`.

        The events are counted only when the splits are read from RAM (``load_ram=True``): one pass over the cached events, which also runs the rotations and the labels, so the
        numbers are those the training sees (only full batches: the training, reshuffled at every epoch, drops a different short batch each time, so its counts move by less than one
        batch from an epoch to the next; the validation is the same events at every pass). A streamed split would have to read every file again: its events are not counted. The
        counts are kept (a second call is free).
        """
        splits = getattr(self, "_splits", None)
        if not splits:
            return "TriggerDataset: nothing is built yet (call train_val_datasets())."
        names = {code: name for name, code in PARTICLES.items()}
        zone_on = self.npe_weighting is not None
        for info in splits.values():
            if info["in_ram"] and "events" not in info:
                events, zone = {}, {}
                for features, _ in info["ds"]:
                    particle = np.asarray(features["particle"]).reshape(-1)            # a tf.data batch or a numpy one
                    in_zone = (np.asarray(features["npe_channels"])[..., 3].reshape(len(particle), -1).max(axis=1) > 0.5) if zone_on else np.zeros(len(particle), bool)
                    for code in np.unique(particle):
                        name = names[int(code)]
                        events[name] = events.get(name, 0) + int((particle == code).sum())
                        zone[name] = zone.get(name, 0) + int(((particle == code) & in_zone).sum())
                info["events"], info["zone"] = events, zone
        kinds = [k for k in ("gamma", "nsb", "proton", "muon") if any(k in info["files"] for info in splits.values())]
        cut = self.npe_weighting
        zone_text = (f"zone = n_pe >= {cut.n_cut:g}" + (f" and <= {cut.n_max:g}" if cut.n_max is not None else "") + (" on at least one board" if self.split == "board" else "")) if zone_on else ""
        head = f"{'type':8s}" + "".join(f" | {split + ': files':>12s} {'events':>9s}" + (f" {'in zone':>8s}" if zone_on else "") for split in splits)
        lines = ["TriggerDataset: what each split holds" + (f" ({zone_text})" if zone_text else ""), head, "-" * len(head)]
        for kind in kinds:
            line = f"{kind:8s}"
            for info in splits.values():
                n_files = len(info["files"].get(kind, []))
                events = info.get("events", {}).get(kind, 0) if info["in_ram"] else None
                line += f" | {n_files:12d} " + (f"{events:9d}" if events is not None else f"{'?':>9s}")
                if zone_on:
                    line += f" {info['zone'].get(kind, 0):8d}" if info["in_ram"] else f" {'?':>8s}"
            lines.append(line)
        total = f"{'total':8s}"
        for info in splits.values():
            total += f" | {'':12s} " + (f"{sum(info['events'].values()):9d}" if info["in_ram"] else f"{'?':>9s}") + (f" {'':8s}" if zone_on else "")
        lines.append(total)
        if not all(info["in_ram"] for info in splits.values()):
            lines.append("?: a streamed split (load_ram=False) is not counted, that would read every file again.")
        return "\n".join(lines)
