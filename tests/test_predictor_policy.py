"""Predictor flags failures; hysteresis policy switches without chatter (Manual Ch. 12-13)."""

import numpy as np

from gabriel.core.policy import Mode, SwitchingPolicy
from gabriel.core.predictor import FailurePredictor
from gabriel.types import FlightState


def _make_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    pr = rng.uniform(0, 3, size=n)
    v = rng.uniform(0, 6, size=n)
    failed = ((pr > 1.8) & (v > 3.5)).astype(float)
    return np.column_stack([pr, v]), failed


def test_predictor_learns_failure_region():
    X, y = _make_data()
    pred = FailurePredictor(axes=("pitch_rate", "velocity")).fit(X, y)
    safe = pred.predict_state(FlightState(t=0, pitch_rate=0.2, velocity=1.0))
    risky = pred.predict_state(FlightState(t=0, pitch_rate=2.8, velocity=5.5))
    assert risky > 0.5 > safe


def test_envelope_lookup_predictor():
    from gabriel.envelope.characterize import characterize

    X, y = _make_data()
    env = characterize(X, y, axes=("pitch_rate", "velocity"), bins=10, ranges=[(0, 3), (0, 6)])
    pred = FailurePredictor.from_envelope(env)
    assert pred.predict_state(FlightState(t=0, pitch_rate=2.9, velocity=5.9)) > 0.5
    assert pred.predict_state(FlightState(t=0, pitch_rate=0.1, velocity=0.5)) < 0.5


def test_hysteresis_no_chatter():
    pol = SwitchingPolicy(tau_on=0.6, tau_off=0.3, dwell=3)
    assert pol.select(0.1, lost=False) == Mode.ODOM
    assert pol.select(0.7, lost=False) == Mode.FUSE          # engage (pre-empt)
    # risk dithers between thresholds: must stay engaged, not flip-flop.
    for r in [0.5, 0.4, 0.45, 0.5]:
        assert pol.select(r, lost=False) == Mode.FUSE
    assert pol.select(0.0, lost=True) == Mode.RELOC          # hard loss overrides


def test_blend_weight_inverse_variance():
    # Equal covariances at full risk -> equal weight 0.5.
    assert abs(SwitchingPolicy.blend_weight(1.0, 1.0, 1.0) - 0.5) < 1e-9
    # Lower anchor covariance -> more weight on the anchor.
    assert SwitchingPolicy.blend_weight(1.0, 0.1, 1.0) > 0.5
