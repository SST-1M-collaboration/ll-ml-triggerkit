"""Synthetic events for the SST-1M trigger: gammas, protons and muons from statistical laws fitted on the simulation, and the night-sky background
(NSB) of the sim_telarray configuration or of the real camera, without running CORSIKA or sim_telarray.

* :mod:`~triggerkit.synthetic.gammas`: :class:`GammaGenerator`, :class:`ShowerLaw`;
* :mod:`~triggerkit.synthetic.protons`: :class:`ProtonGenerator`, :class:`ProtonLaw` (KNOWN GAPS, see the module);
* :mod:`~triggerkit.synthetic.muons`: :class:`MuonGenerator`, :class:`MuonLaw` (realistic overall, known gap on the faint muons, see the module);
* :mod:`~triggerkit.synthetic.nsb`: :class:`NsbGenerator`, the sim_telarray configuration (one NSB level);
* :mod:`~triggerkit.synthetic.nsb_real`: :class:`RealNsbGenerator`, the NSB of the real camera at any level, tuned on real pedestal events
  (good for training, to be used with caution: see the module);
* :mod:`~triggerkit.synthetic.measure`: the measurements the laws are fitted on, to refit them on another production.

A shower generator gives the noise-free signal ``(432, 82)`` in ADC before the FADC clip (what ``true_signal_r0_alpha`` is in a converted simulation),
the true p.e. per patch and a dict of what was drawn; the NSB generator gives the signed patch sums ``(432, 82)`` before the clip. One ``r0alpha``::

    from triggerkit.synthetic import GammaGenerator, NsbGenerator
    gammas, nsb = GammaGenerator(seed=1), NsbGenerator(seed=2)
    signal, true_image, info = gammas.event()
    r0alpha = np.clip(np.rint(nsb.event() + signal), 0, 255).astype(np.uint8)

The showers have the voltage drop of a 300 MHz sky, the level of ``NsbGenerator()``. For another level give it to both generators::

    level = 1000.0                                                  # MHz, sst1mpipe convention
    gammas, nsb = GammaGenerator(seed=1), RealNsbGenerator(level, seed=2)
    signal, true_image, info = gammas.event(nsb_mhz=level)

The laws fitted on ``dataset_hdf5_v1`` (2026-12-07 / 08) are shipped with the package and used by default. A generator draws one event at a time in
one process; to fill a training stream, give each worker process its own generators and seeds (the NSB generator uses numba's process-wide random
generator; :class:`RealNsbGenerator` has its own stream per event). Each module docstring says what was validated against the simulation, how, and
what is not reproduced.
"""
from triggerkit.synthetic.gammas import GammaGenerator, KnownGapsWarning, Library, ShowerLaw
from triggerkit.synthetic.muons import MuonGenerator, MuonLaw
from triggerkit.synthetic.nsb import PATTERN_EVENTS, NsbGenerator
from triggerkit.synthetic.nsb_real import RealNsbGenerator
from triggerkit.synthetic.protons import ProtonGenerator, ProtonLaw

__all__ = ["GammaGenerator", "KnownGapsWarning", "Library", "MuonGenerator", "MuonLaw", "NsbGenerator", "PATTERN_EVENTS", "ProtonGenerator",
           "ProtonLaw", "RealNsbGenerator", "ShowerLaw"]
