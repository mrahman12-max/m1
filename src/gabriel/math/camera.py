r"""Pinhole camera projection and its Jacobian (Chapter 3 of the theory manual).

Reference implementation used by the feature-metric refinement (Chapter 7).
"""

from __future__ import annotations

import numpy as np

__all__ = ["project", "projection_jacobian"]


def project(K: np.ndarray, X_cam: np.ndarray) -> np.ndarray:
    r"""Project a 3D point in the camera frame to pixels (Manual Eq. 3.1).

    :math:`\pi(X) = K \, (X/Z)` for :math:`X=(X,Y,Z)`, returning the first two
    (pixel) coordinates.

    >>> K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    >>> project(K, np.array([0.0, 0.0, 5.0]))
    array([320., 240.])
    """
    K = np.asarray(K, dtype=float)
    X_cam = np.asarray(X_cam, dtype=float).reshape(3)
    z = X_cam[2]
    if abs(z) < 1e-9:
        raise ValueError("point at/behind the camera plane (Z ~ 0)")
    uvw = K @ (X_cam / z)
    return uvw[:2]


def projection_jacobian(K: np.ndarray, X_cam: np.ndarray) -> np.ndarray:
    r"""Jacobian :math:`\partial \pi / \partial X \in \mathbb{R}^{2\times3}` (Manual Eq. 3.3).

    With :math:`f_x, f_y` the focal lengths and :math:`(X,Y,Z)` the camera-frame point:

    .. math::
        \frac{\partial \pi}{\partial X} =
        \begin{bmatrix} f_x/Z & 0 & -f_x X/Z^2 \\ 0 & f_y/Z & -f_y Y/Z^2 \end{bmatrix}

    >>> K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    >>> J = projection_jacobian(K, np.array([1.0, 2.0, 5.0]))
    >>> J.shape
    (2, 3)
    """
    K = np.asarray(K, dtype=float)
    X_cam = np.asarray(X_cam, dtype=float).reshape(3)
    fx, fy = K[0, 0], K[1, 1]
    X, Y, Z = X_cam
    return np.array(
        [
            [fx / Z, 0.0, -fx * X / (Z * Z)],
            [0.0, fy / Z, -fy * Y / (Z * Z)],
        ]
    )
