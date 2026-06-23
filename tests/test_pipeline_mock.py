"""End-to-end: the self-aware controller shrinks the envelope (Manual P6)."""

import numpy as np

from gabriel.sim.interface import SweepSpec
from gabriel.study.run_sweep import run_sweep
from gabriel.study.run_with_controller import compare_shrinkage


def _spec():
    return SweepSpec(
        axes=("pitch_rate", "velocity"),
        grid=[np.linspace(0.0, 3.0, 8), np.linspace(0.5, 6.0, 8)],
        duration=2.0,
        dt=0.05,
    )


def test_baseline_sweep_has_failures():
    outcome = run_sweep(_spec())
    # The mock odometry must actually fail somewhere (else there's nothing to study).
    assert outcome.failed.any()
    assert outcome.envelope.volume() > 0.0


def test_controller_reduces_ate():
    rep = compare_shrinkage(_spec())
    # Controller-on trajectory error must be meaningfully lower than odometry-only.
    assert rep.ate_controller < rep.ate_baseline
    assert rep.ate_reduction > 0.1
    assert rep.anchored_fraction > 0.0


def test_disabling_controller_hurts():
    # Sanity: the comparison's baseline (controller disabled) is the weaker arm.
    rep = compare_shrinkage(_spec())
    assert rep.ate_baseline >= rep.ate_controller
