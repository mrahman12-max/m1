r"""The simulator abstraction that makes Gabriel sim-agnostic (Manual §0.3).

Any backend that can fly a commanded flight state and return synchronized RGB + IMU +
ground-truth pose satisfies :class:`Simulator`. Because the failure envelope is defined
in SI flight-state units (not pixels), envelopes collected from Flightmare, Cosys-AirSim,
Isaac Sim or real logs are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol, runtime_checkable

import numpy as np

from gabriel.types import Frame

__all__ = ["Simulator", "SweepSpec"]


@dataclass
class SweepSpec:
    """A reconfigurable N-axis sweep over the flight-state space ("all envelopes").

    ``axes`` names the swept quantities; ``grid`` gives the sampled values per axis;
    ``duration`` and ``dt`` set per-condition flight length.
    """

    axes: tuple[str, ...]
    grid: list[np.ndarray]
    duration: float = 4.0
    dt: float = 0.05
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def conditions(self) -> Iterable[dict]:
        """Yield one ``{axis: value}`` dict per point in the Cartesian product grid."""
        import itertools

        for combo in itertools.product(*self.grid):
            yield dict(zip(self.axes, combo))


@runtime_checkable
class Simulator(Protocol):
    """A drone simulator producing ground-truthed flights."""

    def fly(self, condition: dict, duration: float, dt: float) -> list[Frame]:
        """Fly a single condition (a point in flight-state space) and return frames."""
        ...
