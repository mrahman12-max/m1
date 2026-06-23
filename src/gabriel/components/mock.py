r"""Analytic mock components standing in for ORB-SLAM3 and DFNet.

* :class:`MockOdometry` reproduces ORB-SLAM3's *weakness*: accurate-but-drifting
  relative motion that **loses tracking inside a flight-state failure envelope**
  (high pitch-rate x velocity / high blur). This is the phenomenon Gabriel detects
  and pre-empts.
* :class:`MockGlobalLocalizer` reproduces DFNet's *strength*: drift-free absolute pose
  (with noise) that stays valid exactly where odometry fails.
"""

from __future__ import annotations

import numpy as np

from gabriel.core.interfaces import OdometryReading
from gabriel.envelope.features import extract_state
from gabriel.types import Frame, Pose

__all__ = ["MockOdometry", "MockGlobalLocalizer"]


class MockOdometry:
    """Drifting relative odometry that fails inside a failure envelope."""

    def __init__(
        self,
        drift_per_step: float = 0.01,
        scale_bias: float = 0.04,
        blur_fail_threshold: float = 0.35,
        seed: int = 0,
    ) -> None:
        self.drift = drift_per_step
        self.scale_bias = scale_bias  # systematic per-step scale error (realistic SLAM drift)
        self.blur_fail = blur_fail_threshold
        self.rng = np.random.default_rng(seed)
        self._prev: Frame | None = None

    def step(self, frame: Frame) -> OdometryReading:
        state = extract_state(frame, self._prev)
        if self._prev is None or self._prev.gt_pose is None or frame.gt_pose is None:
            self._prev = frame
            return OdometryReading(Pose.identity(), lost=False)

        # True relative motion, corrupted by (a) a systematic scale bias that makes the
        # estimate drift roughly linearly with distance, and (b) zero-mean noise.
        true_rel = self._prev.gt_pose.inverse() * frame.gt_pose
        t = true_rel.translation * (1.0 + self.scale_bias) + self.rng.normal(
            scale=self.drift, size=3
        )
        rel = Pose.from_Rt(true_rel.rotation, t)

        # Tracking is lost when the appearance-invariant blur proxy is too high
        # (the failure envelope): high pitch-rate combined with high velocity.
        lost = bool(state.blur >= self.blur_fail)
        self._prev = frame
        cov = 1e-3 * (1.0 + 10.0 * state.blur)
        return OdometryReading(rel, lost=lost, covariance=cov)


class MockGlobalLocalizer:
    """Drift-free absolute pose with bounded noise (DFNet stand-in)."""

    def __init__(self, noise: float = 0.05, seed: int = 1) -> None:
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def localize(self, frame: Frame) -> tuple[Pose, float] | None:
        if frame.gt_pose is None:
            return None
        t = frame.gt_pose.translation + self.rng.normal(scale=self.noise, size=3)
        pose = Pose.from_Rt(frame.gt_pose.rotation, t)
        return pose, self.noise**2
