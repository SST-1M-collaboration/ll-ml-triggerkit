"""How a chain is given to the statistics report: its config, the fold to read it under, its label and, when it has an FPGA implementation, its timing::

    from triggerkit.Statistics.chains import Chain, FpgaTiming

    chains = [
        Chain(CONFIG_PATCH7, label="PATCH7"),
        Chain(cnn_config, label="HexCNN per board, QAT ring",
              fpga=FpgaTiming(clock_ns=4.0, interval_cycles=330, latency_cycles=358, source="Vivado OOC, build_qat7_ring_rf1_4ns")),
    ]
    plotter.generateReport(configs=chains, output_dir="report", target_rate_hz=50_000, fpga_output_rate_hz=7_000)

A chain with a ``fpga`` timing is also drawn in the section "under the FPGA limits" (``generateReport(..., fpga_output_rate_hz=...)``), a hypothetical
case without pre-trigger: the chain is fed with pure NSB at the rate its implementation can take, f_max = ``1 / (interval_cycles x clock_ns)`` (at most
one window of the statistics per window duration), and its threshold is lowered until its output is the output rate. A cascade (the CNN behind a
pre-trigger) needs statistics of the chain on the noise the pre-trigger lets through, not the triggerless noise.

No dependency: this module is imported by ``StatPlotter`` and ``report``.
"""
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


class _PlotterFold:
    """The fold the plotter was built with (``None`` is a fold value of its own: every fold together)."""

    def __repr__(self) -> str:
        return "<plotter fold>"


PLOTTER_FOLD = _PlotterFold()


@dataclass(frozen=True)
class FpgaTiming:
    """The timing of the FPGA implementation of a chain, for ONE camera event.

    ``clock_ns``: the clock period it meets. ``interval_cycles``: cycles between two camera events it can accept (the initiation interval; when one
    instance handles the boards one after the other, the interval of the whole camera). ``latency_cycles``: cycles from the input to the decision,
    shown only (it does not limit the rate of a pipelined design). ``source``: where the numbers come from (a report, a build folder).
    """

    clock_ns: float
    interval_cycles: int
    latency_cycles: Optional[int] = None
    source: str = ""

    def __post_init__(self):
        if not self.clock_ns > 0:
            raise ValueError(f"clock_ns must be > 0, not {self.clock_ns!r}")
        if not int(self.interval_cycles) >= 1:
            raise ValueError(f"interval_cycles must be >= 1, not {self.interval_cycles!r}")

    @property
    def max_rate_hz(self) -> float:
        """The highest rate of camera events the implementation can take: ``1 / (interval_cycles x clock_ns)``."""
        return 1e9 / (float(self.interval_cycles) * float(self.clock_ns))

    @property
    def latency_us(self) -> Optional[float]:
        return None if self.latency_cycles is None else float(self.latency_cycles) * float(self.clock_ns) / 1e3


@dataclass(frozen=True)
class Chain:
    """A chain of the report. ``config``: the list of ``(stage, parameters)`` that names its stats file. ``fold``: the fold to read it under (default:
    the fold of the plotter; ``None`` = every fold together). ``label``: its name in the legends (default: made from the config). ``fpga``: the timing
    of its FPGA implementation, when there is one."""

    config: List[Tuple[str, Any]]
    fold: Any = PLOTTER_FOLD
    label: Optional[str] = None
    fpga: Optional[FpgaTiming] = None
