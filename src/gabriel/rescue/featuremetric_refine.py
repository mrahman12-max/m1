r"""Feature-metric pose refinement (Chapter 7 of the theory manual) -- mode 2.

This is how DFNet's *dense feature maps* enter tracking: rather than replacing ORB
keypoints, we refine a coarse pose by minimizing a feature-metric residual

.. math::
    r(\xi) = F_\text{live}\big(\pi(T(\xi)\,X)\big) - F_\text{ref},

via Gauss-Newton on :math:`SE(3)`, with the Jacobian assembled by the chain rule
:math:`\nabla F \cdot \partial\pi/\partial X \cdot \partial(TX)/\partial\xi`
(Manual Eq. 7.3). The function below operates on a user-supplied residual+Jacobian
callable so it is testable without a real feature extractor; the kornia-backed sampler
is used in the full pipeline.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from gabriel.math.lie import exp_se3
from gabriel.types import Pose

__all__ = ["gauss_newton_se3", "refine_pose"]


def gauss_newton_se3(
    residual_and_jacobian: Callable[[Pose], tuple[np.ndarray, np.ndarray]],
    init: Pose,
    iterations: int = 10,
    damping: float = 1e-6,
    tol: float = 1e-9,
) -> Pose:
    r"""Minimize :math:`\frac12\lVert r(\xi)\rVert^2` over :math:`SE(3)` (Manual Eq. 7.4).

    ``residual_and_jacobian(T)`` must return ``(r, J)`` with ``r`` of shape ``(m,)`` and
    ``J`` of shape ``(m, 6)`` in the right-tangent twist basis. Update:
    :math:`\delta = -(J^\top J + \lambda I)^{-1} J^\top r`, :math:`T \leftarrow T\exp(\delta^\wedge)`.

    >>> import numpy as np
    >>> # toy problem: drive the translation twist to a target via a linear residual.
    >>> target = np.array([0.3, -0.2, 0.1, 0.0, 0.0, 0.0])
    >>> def raj(T):
    ...     r = T.log() - target
    ...     return r, np.eye(6)
    >>> T = gauss_newton_se3(raj, Pose.identity(), iterations=20)
    >>> bool(np.allclose(T.log(), target, atol=1e-6))
    True
    """
    T = init
    for _ in range(iterations):
        r, J = residual_and_jacobian(T)
        H = J.T @ J + damping * np.eye(6)
        g = J.T @ r
        delta = -np.linalg.solve(H, g)
        T = T * Pose(exp_se3(delta))
        if float(np.linalg.norm(delta)) < tol:
            break
    return T


def refine_pose(
    feature_residual: Callable[[Pose], tuple[np.ndarray, np.ndarray]],
    coarse: Pose,
    iterations: int = 10,
) -> Pose:
    """Convenience wrapper: refine ``coarse`` against a feature-metric residual."""
    return gauss_newton_se3(feature_residual, coarse, iterations=iterations)
