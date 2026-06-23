r"""Lie-group operations on :math:`SO(3)` and :math:`SE(3)` (numpy reference).

These are the *reference implementations* that mirror Chapter 1 ("Notation, frames,
Lie groups") of the Gabriel theory manual (``docs/math``). They are intentionally
written for clarity over speed; the production differentiable path uses PyPose.

Conventions
-----------
* A rigid pose is a :math:`4\times4` homogeneous matrix
  :math:`T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}`, with
  :math:`R \in SO(3)` and :math:`t \in \mathbb{R}^3`.
* A twist is :math:`\xi = (\rho, \phi) \in \mathbb{R}^6` with the *translation
  part first* (``rho``) and the *rotation part second* (``phi``).
* We use the **right** perturbation convention:
  :math:`T \leftarrow T \, \exp(\xi^\wedge)` (Manual, Eq. 1.7).

All angles are in radians.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "hat_so3",
    "vee_so3",
    "exp_so3",
    "log_so3",
    "exp_se3",
    "log_se3",
    "adjoint_se3",
    "left_jacobian_so3",
]

_EPS = 1e-10


def hat_so3(phi: np.ndarray) -> np.ndarray:
    r"""Map :math:`\phi \in \mathbb{R}^3` to the skew-symmetric matrix :math:`\phi^\wedge`.

    Manual Eq. 1.2.

    >>> hat_so3(np.array([1.0, 2.0, 3.0]))
    array([[ 0., -3.,  2.],
           [ 3.,  0., -1.],
           [-2.,  1.,  0.]])
    """
    phi = np.asarray(phi, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -phi[2], phi[1]],
            [phi[2], 0.0, -phi[0]],
            [-phi[1], phi[0], 0.0],
        ]
    )


def vee_so3(Phi: np.ndarray) -> np.ndarray:
    r"""Inverse of :func:`hat_so3`: extract :math:`\phi` from :math:`\phi^\wedge`.

    >>> vee_so3(hat_so3(np.array([0.3, -0.7, 1.1])))
    array([ 0.3, -0.7,  1.1])
    """
    Phi = np.asarray(Phi, dtype=float)
    return np.array([Phi[2, 1], Phi[0, 2], Phi[1, 0]])


def exp_so3(phi: np.ndarray) -> np.ndarray:
    r"""Exponential map :math:`\exp: \mathbb{R}^3 \to SO(3)` (Rodrigues' formula).

    Manual Eq. 1.4:
    :math:`R = I + \frac{\sin\theta}{\theta}\phi^\wedge
    + \frac{1-\cos\theta}{\theta^2}(\phi^\wedge)^2`, with :math:`\theta=\lVert\phi\rVert`.

    >>> R = exp_so3(np.array([0.0, 0.0, np.pi / 2]))
    >>> np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    True
    """
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = hat_so3(phi)
    if theta < _EPS:
        # Second-order Taylor; exact in the limit.
        return np.eye(3) + K + 0.5 * K @ K
    a = np.sin(theta) / theta
    b = (1.0 - np.cos(theta)) / (theta * theta)
    return np.eye(3) + a * K + b * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    r"""Logarithm map :math:`\log: SO(3) \to \mathbb{R}^3`.

    Manual Eq. 1.5. Returns the rotation vector :math:`\phi` with
    :math:`\exp(\phi^\wedge) = R`.

    >>> phi = np.array([0.2, -0.5, 0.9])
    >>> np.allclose(log_so3(exp_so3(phi)), phi)
    True
    """
    R = np.asarray(R, dtype=float)
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < _EPS:
        return vee_so3(R - R.T) * 0.5
    if np.pi - theta < 1e-6:
        # Near pi: use the most numerically stable column of (R + I).
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        # Fix signs using off-diagonal entries.
        k = int(np.argmax(axis))
        axis = axis / (np.linalg.norm(axis) + _EPS)
        if R[(k + 2) % 3, (k + 1) % 3] - R[(k + 1) % 3, (k + 2) % 3] < 0:
            axis = -axis
        return axis * theta
    return vee_so3(R - R.T) * (theta / (2.0 * np.sin(theta)))


def left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    r"""Left Jacobian :math:`J_l(\phi)` of :math:`SO(3)` (Manual Eq. 1.6).

    Used to build the :math:`SE(3)` exponential.
    """
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = hat_so3(phi)
    if theta < _EPS:
        return np.eye(3) + 0.5 * K
    a = (1.0 - np.cos(theta)) / (theta * theta)
    b = (theta - np.sin(theta)) / (theta**3)
    return np.eye(3) + a * K + b * (K @ K)


def exp_se3(xi: np.ndarray) -> np.ndarray:
    r"""Exponential map :math:`\exp: \mathbb{R}^6 \to SE(3)`.

    ``xi = (rho, phi)`` with translation first. Manual Eq. 1.8:
    :math:`t = J_l(\phi)\,\rho`, :math:`R = \exp(\phi^\wedge)`.

    >>> T = exp_se3(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]))
    >>> np.allclose(T[:3, 3], [1.0, 2.0, 3.0]) and np.allclose(T[:3, :3], np.eye(3))
    True
    """
    xi = np.asarray(xi, dtype=float).reshape(6)
    rho, phi = xi[:3], xi[3:]
    T = np.eye(4)
    T[:3, :3] = exp_so3(phi)
    T[:3, 3] = left_jacobian_so3(phi) @ rho
    return T


def log_se3(T: np.ndarray) -> np.ndarray:
    r"""Logarithm map :math:`\log: SE(3) \to \mathbb{R}^6` (Manual Eq. 1.9).

    >>> xi = np.array([0.1, -0.2, 0.3, 0.4, 0.05, -0.6])
    >>> np.allclose(log_se3(exp_se3(xi)), xi)
    True
    """
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    phi = log_so3(R)
    Jl_inv = np.linalg.inv(left_jacobian_so3(phi))
    rho = Jl_inv @ t
    return np.concatenate([rho, phi])


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    r"""Adjoint matrix :math:`\mathrm{Ad}_T \in \mathbb{R}^{6\times6}` (Manual Eq. 1.10).

    Satisfies :math:`\mathrm{Ad}_T \, \xi = (\log(T \exp(\xi^\wedge) T^{-1}))^\vee`.

    >>> T = exp_se3(np.array([0.5, -0.2, 0.1, 0.3, -0.1, 0.2]))
    >>> Ad = adjoint_se3(T)
    >>> Ad.shape
    (6, 6)
    """
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat_so3(t) @ R
    Ad[3:, 3:] = R
    return Ad
