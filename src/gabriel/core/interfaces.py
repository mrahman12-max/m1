r"""Protocols that make every heavy component interchangeable.

ORB-SLAM3 and DFNet are merely *instances* of ``LocalOdometryProvider`` and
``GlobalLocalizer``; the study and controller depend only on these Protocols, so the
whole pipeline runs with mock implementations and **no native dependencies**. This is
what makes Gabriel simulator- and component-agnostic (Manual §0.3).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from gabriel.types import Frame, Pose

__all__ = ["LocalOdometryProvider", "GlobalLocalizer", "OdometryReading"]


class OdometryReading:
    """One odometry step: a relative pose since the last frame and a lost flag."""

    def __init__(self, relative: Pose, lost: bool, covariance: float = 1e-3) -> None:
        self.relative = relative
        self.lost = lost
        self.covariance = covariance


@runtime_checkable
class LocalOdometryProvider(Protocol):
    """A frame-to-frame odometry source (e.g. ORB-SLAM3)."""

    def step(self, frame: Frame) -> OdometryReading:
        """Consume a frame, return the relative motion and whether tracking is lost."""
        ...


@runtime_checkable
class GlobalLocalizer(Protocol):
    """A single-shot absolute-pose source in the global scene frame (e.g. DFNet)."""

    def localize(self, frame: Frame) -> tuple[Pose, float] | None:
        """Return ``(global_pose, covariance)`` or ``None`` if it cannot localize."""
        ...
