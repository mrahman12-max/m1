r"""Run a baseline sweep: fly every condition, run odometry, label failures, bin the envelope.

This realizes the "study" half of the deliverable: a measured, multi-axis failure envelope
(Manual §11). The per-sample failure label is the odometry tracking-lost flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gabriel.components.mock import MockOdometry
from gabriel.envelope.characterize import FailureEnvelope, characterize
from gabriel.envelope.features import extract_state
from gabriel.sim.interface import SweepSpec
from gabriel.sim.mock_backend import MockSimulator

__all__ = ["run_sweep", "SweepOutcome"]


@dataclass
class SweepOutcome:
    """Raw per-sample data plus the binned envelope from a sweep."""

    states: np.ndarray          # (N, d)
    failed: np.ndarray          # (N,) bool
    envelope: FailureEnvelope


def run_sweep(
    spec: SweepSpec,
    simulator: MockSimulator | None = None,
    odometry_factory=lambda: MockOdometry(),
    bins: int = 12,
    threshold: float = 0.5,
) -> SweepOutcome:
    """Fly ``spec`` and return the labelled samples + the failure envelope."""
    sim = simulator or MockSimulator(seed=spec.seed)
    states: list[np.ndarray] = []
    failed: list[float] = []

    for condition in spec.conditions():
        frames = sim.fly(condition, duration=spec.duration, dt=spec.dt)
        odom = odometry_factory()
        prev = None
        for frame in frames:
            reading = odom.step(frame)
            st = extract_state(frame, prev)
            states.append(st.as_vector(spec.axes))
            failed.append(1.0 if reading.lost else 0.0)
            prev = frame

    S = np.asarray(states)
    F = np.asarray(failed)
    ranges = [(float(g.min()), float(g.max())) for g in spec.grid]
    env = characterize(S, F, axes=spec.axes, bins=bins, threshold=threshold, ranges=ranges)
    return SweepOutcome(states=S, failed=F.astype(bool), envelope=env)
