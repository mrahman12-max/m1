"""Failure-envelope characterization recovers an injected failure region (Manual Ch. 11)."""

import numpy as np

from gabriel.envelope.characterize import characterize
from gabriel.envelope.metrics import envelope_volume, tracking_loss_rate


def test_injected_envelope_recovered():
    rng = np.random.default_rng(0)
    pitch_rate = rng.uniform(0, 3, size=4000)
    velocity = rng.uniform(0, 6, size=4000)
    states = np.column_stack([pitch_rate, velocity])
    # Ground-truth failure rule: high pitch-rate AND high velocity.
    failed = (pitch_rate > 1.8) & (velocity > 3.5)

    env = characterize(
        states, failed, axes=("pitch_rate", "velocity"), bins=10,
        ranges=[(0, 3), (0, 6)],
    )
    # Corner (high, high) should be in the envelope; origin should not.
    assert env.occupied[-1, -1]
    assert not env.occupied[0, 0]
    assert env.volume() > 0.0


def test_tracking_loss_rate_and_volume():
    assert tracking_loss_rate([False, True, True, False]) == 0.5
    grid = np.array([[True, False], [False, True]])
    assert envelope_volume(grid, cell_volume=2.0) == 4.0
