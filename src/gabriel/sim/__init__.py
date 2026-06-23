"""Simulator backends behind one Protocol.

The mock backend runs everywhere (no native deps) and is what the test-suite and the
in-environment study use. ``airsim_backend`` / ``flightmare_backend`` /
``pybullet_backend`` / ``isaac_backend`` are import-guarded stubs documenting how each
real simulator plugs into the same :class:`~gabriel.sim.interface.Simulator` Protocol.
"""

from __future__ import annotations

from gabriel.sim.interface import Simulator, SweepSpec
from gabriel.sim.mock_backend import MockSimulator

__all__ = ["Simulator", "SweepSpec", "MockSimulator"]
