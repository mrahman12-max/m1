"""Failure-envelope characterization: features, metrics, and the N-D envelope map."""

from __future__ import annotations

from gabriel.envelope.characterize import FailureEnvelope, characterize
from gabriel.envelope.metrics import (
    absolute_trajectory_error,
    envelope_volume,
    relative_pose_error,
    tracking_loss_rate,
)

__all__ = [
    "FailureEnvelope",
    "characterize",
    "absolute_trajectory_error",
    "relative_pose_error",
    "tracking_loss_rate",
    "envelope_volume",
]
