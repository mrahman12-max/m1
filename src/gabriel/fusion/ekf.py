r"""Error-state EKF on :math:`SE(3)` (Chapter 8 of the theory manual).

Fuses high-rate, drifting *relative* odometry (ORB-SLAM3) with low-rate, drift-free
*absolute* poses (the global localizer, e.g. DFNet). The result is a drift-corrected
global trajectory -- mode 3 ("loose fusion") of the integration.

State: nominal pose :math:`T\in SE(3)` and a :math:`6\times6` covariance ``P`` in the
right-tangent space (twist order ``(rho, phi)``). Updates use the right-invariant
error :math:`\delta = \log(T^{-1} T_\text{meas})` (Manual Eq. 8.5).
"""

from __future__ import annotations

import numpy as np

from gabriel.math.lie import exp_se3, log_se3
from gabriel.types import Pose

__all__ = ["PoseFuser"]


class PoseFuser:
    """Right-invariant error-state EKF fusing relative + absolute pose measurements."""

    def __init__(
        self,
        initial: Pose | None = None,
        init_cov: float = 1e-2,
        process_cov: float = 1e-3,
        anchor_cov: float = 1e-2,
    ) -> None:
        self.T = initial if initial is not None else Pose.identity()
        self.P = np.eye(6) * init_cov
        self.Q = np.eye(6) * process_cov          # per-step odometry noise
        self.R_anchor = np.eye(6) * anchor_cov    # absolute-pose measurement noise

    def predict(self, relative: Pose, q_scale: float = 1.0) -> None:
        r"""Propagate with a relative odometry increment ``relative`` (Manual Eq. 8.3).

        :math:`T \leftarrow T \cdot \Delta`, and the covariance grows by the (scaled)
        process noise -- drift accumulates with distance travelled.
        """
        self.T = self.T * relative
        self.P = self.P + q_scale * self.Q

    def update(self, absolute: Pose, cov: np.ndarray | float | None = None) -> None:
        r"""Correct using an absolute pose measurement (Manual Eq. 8.6-8.8).

        :math:`\nu=\log(T^{-1}T_\text{meas})`, :math:`K=P(P+R)^{-1}`,
        :math:`T\leftarrow T\exp((K\nu)^\wedge)`, :math:`P\leftarrow(I-K)P`.
        """
        if cov is None:
            R = self.R_anchor
        elif np.isscalar(cov):
            R = np.eye(6) * float(cov)
        else:
            R = np.asarray(cov, dtype=float).reshape(6, 6)

        nu = log_se3(self.T.inverse().matrix @ absolute.matrix)  # (6,)
        S = self.P + R
        K = self.P @ np.linalg.inv(S)
        delta = K @ nu
        self.T = self.T * Pose(exp_se3(delta))
        self.P = (np.eye(6) - K) @ self.P

    @property
    def pose(self) -> Pose:
        return self.T
