"""Pose fusion backends.

* :class:`~gabriel.fusion.ekf.PoseFuser` -- a dependency-free error-state EKF on
  :math:`SE(3)` (always available; the default).
* ``gtsam_backend`` / ``differentiable`` -- optional accurate / differentiable
  backends, import-guarded (see the integration thesis).
"""

from __future__ import annotations

from gabriel.fusion.ekf import PoseFuser

__all__ = ["PoseFuser"]
