"""Reference numerical implementations that mirror the Gabriel theory manual.

Every public function here cites the equation number it implements in
``docs/math``. Doctests assert that the code reproduces the mathematics
(e.g. ``umeyama_sim3`` recovers a known ``Sim(3)``), so "code == math" is
machine-checked in CI.
"""

from __future__ import annotations

from gabriel.math.camera import project, projection_jacobian
from gabriel.math.lie import (
    adjoint_se3,
    exp_se3,
    exp_so3,
    hat_so3,
    left_jacobian_so3,
    log_se3,
    log_so3,
    vee_so3,
)
from gabriel.math.umeyama import umeyama_sim3

__all__ = [
    "hat_so3",
    "vee_so3",
    "exp_so3",
    "log_so3",
    "exp_se3",
    "log_se3",
    "adjoint_se3",
    "left_jacobian_so3",
    "umeyama_sim3",
    "project",
    "projection_jacobian",
]
