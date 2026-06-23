r"""Similarity (:math:`Sim(3)`) alignment of two point/pose sets (Umeyama 1991).

Reference implementation for Chapter 6 of the Gabriel theory manual. This is the
*linchpin* that maps ORB-SLAM3's arbitrary-scale local frame onto the global,
metric scene frame of the learned localizer (DFNet), so that all rescue behaviours
share one coordinate system.

We estimate :math:`(s, R, t)` minimizing
:math:`\sum_i \lVert y_i - (s R x_i + t) \rVert^2` (Manual Eq. 6.1).
"""

from __future__ import annotations

import numpy as np

__all__ = ["umeyama_sim3"]


def umeyama_sim3(
    src: np.ndarray, dst: np.ndarray, with_scale: bool = True
) -> tuple[float, np.ndarray, np.ndarray]:
    r"""Estimate the optimal similarity transform mapping ``src`` onto ``dst``.

    Parameters
    ----------
    src, dst:
        ``(N, 3)`` arrays of corresponding points (e.g. trajectory positions).
    with_scale:
        If ``False``, scale is fixed to 1 (rigid :math:`SE(3)` alignment).

    Returns
    -------
    ``(s, R, t)`` with ``s`` float, ``R`` a ``(3, 3)`` rotation, ``t`` a ``(3,)``
    translation such that ``dst ~= s * (R @ src.T).T + t``.

    Notes
    -----
    Derivation (Manual §6): centre both clouds, form the cross-covariance
    :math:`\Sigma = \frac{1}{N}\sum (y_i-\bar y)(x_i-\bar x)^\top`, take its SVD
    :math:`\Sigma = U D V^\top`, then :math:`R = U S V^\top` with
    :math:`S=\mathrm{diag}(1,\dots,1,\det(UV^\top))` to forbid reflections, and
    :math:`s = \mathrm{tr}(D S)/\sigma_x^2`.

    Examples
    --------
    Recover a known transform exactly (Manual Eq. 6.7 sanity check):

    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(20, 3))
    >>> from gabriel.math.lie import exp_so3
    >>> R_true = exp_so3(np.array([0.3, -0.5, 0.8]))
    >>> s_true, t_true = 2.5, np.array([1.0, -2.0, 0.5])
    >>> Y = s_true * (R_true @ X.T).T + t_true
    >>> s, R, t = umeyama_sim3(X, Y)
    >>> bool(np.isclose(s, s_true) and np.allclose(R, R_true) and np.allclose(t, t_true))
    True
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must both be (N, 3) and identically shaped")
    n = src.shape[0]
    if n < 3:
        raise ValueError("need at least 3 correspondences for a Sim(3) fit")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    sigma = (dst_c.T @ src_c) / n  # 3x3 cross-covariance
    U, D, Vt = np.linalg.svd(sigma)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0  # forbid reflection

    R = U @ S @ Vt

    if with_scale:
        var_src = (src_c**2).sum() / n
        s = float(np.trace(np.diag(D) @ S) / var_src)
    else:
        s = 1.0

    t = mu_dst - s * (R @ mu_src)
    return s, R, t
