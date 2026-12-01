"""The data of a training or of the statistics: which files (:class:`~triggerkit.data.simulation.Simulation`), how they become batches
(:class:`~triggerkit.data.dataset.TriggerDataset`) and real noise merged with simulated showers when the batches are read (:class:`~triggerkit.data.real_noise.RealNoise`).

``Simulation``, ``Source``, ``NsbSet``, ``Watch``, ``RealNoise``, ``TriggerDataset``, ``PARTICLES`` and ``read_n_simulated`` are importable from here.
"""
from triggerkit.data.dataset import TriggerDataset
from triggerkit.data.real_noise import RealNoise
from triggerkit.data.simulation import PARTICLES, NsbSet, Simulation, Source, Watch, read_n_simulated

__all__ = ["TriggerDataset", "Simulation", "Source", "NsbSet", "RealNoise", "Watch", "PARTICLES", "read_n_simulated"]
