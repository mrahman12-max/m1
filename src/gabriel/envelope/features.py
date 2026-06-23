r"""Flight-state feature extraction for the failure envelope (Manual §11.1).

Features are kept in SI / appearance-invariant units so an envelope learned in one
simulator transfers to another (and toward real flight). Optical-flow / blur proxies
use kornia when available, else a cheap numpy gradient proxy.
"""

from __future__ import annotations

import numpy as np

from gabriel.types import FlightState, Frame

__all__ = ["DEFAULT_AXES", "extract_state", "blur_proxy"]

# The "all possible failure envelopes" axis set is reconfigurable; this is the default.
DEFAULT_AXES: tuple[str, ...] = ("pitch_rate", "velocity")


def blur_proxy(rgb: np.ndarray | None) -> float:
    r"""Cheap, appearance-invariant motion-blur proxy in ``[0, 1]``.

    Sharp images have high high-frequency energy; blur removes it. We use the
    normalized inverse of the gradient magnitude variance. Returns 0 when no image
    is available (mock mode). kornia provides a higher-fidelity version when present.
    """
    if rgb is None:
        return 0.0
    img = np.asarray(rgb, dtype=float)
    if img.ndim == 3:
        img = img.mean(axis=2)
    gy, gx = np.gradient(img)
    sharpness = float(np.var(np.sqrt(gx**2 + gy**2)))
    # Map sharpness -> blur in [0,1]; small constant avoids div-by-zero.
    return float(1.0 / (1.0 + sharpness))


def extract_state(frame: Frame, prev: Frame | None = None) -> FlightState:
    """Return the :class:`FlightState` for ``frame``.

    If the simulator already populated ``frame.state`` we trust it; otherwise we
    derive velocity / pitch-rate by finite-differencing ground-truth poses.
    """
    if frame.state is not None:
        st = frame.state
        if st.blur == 0.0 and frame.rgb is not None:
            st.blur = blur_proxy(frame.rgb)
        return st

    velocity = 0.0
    pitch_rate = 0.0
    pitch = 0.0
    if frame.gt_pose is not None and prev is not None and prev.gt_pose is not None:
        dt = max(frame.t - prev.t, 1e-6)
        dp = frame.gt_pose.translation - prev.gt_pose.translation
        velocity = float(np.linalg.norm(dp) / dt)
        # pitch from rotation (y-axis Euler); rate by finite difference.
        pitch = float(np.arcsin(np.clip(-frame.gt_pose.rotation[2, 0], -1.0, 1.0)))
        prev_pitch = float(np.arcsin(np.clip(-prev.gt_pose.rotation[2, 0], -1.0, 1.0)))
        pitch_rate = (pitch - prev_pitch) / dt

    return FlightState(
        t=frame.t,
        velocity=velocity,
        pitch=pitch,
        pitch_rate=pitch_rate,
        blur=blur_proxy(frame.rgb),
    )
