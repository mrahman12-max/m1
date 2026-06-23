r"""Trajectory and failure metrics (Chapter 15 of the theory manual).

The ATE/RPE definitions match ``evo`` (which we wrap when available); the
*failure-specific* metrics -- tracking-loss rate, envelope volume -- are Gabriel's
additions because standard trajectory metrics, after alignment, can *mask* the very
failures we study (Manual §15.2).
"""

from __future__ import annotations

import numpy as np

from gabriel.align.sim3 import align_trajectories
from gabriel.math.lie import log_so3
from gabriel.types import Trajectory

__all__ = [
    "absolute_trajectory_error",
    "relative_pose_error",
    "tracking_loss_rate",
    "envelope_volume",
]


def absolute_trajectory_error(
    est: Trajectory, gt: Trajectory, align: bool = True
) -> float:
    r"""Root-mean-square Absolute Trajectory Error (Manual Eq. 15.1).

    :math:`\mathrm{ATE} = \sqrt{\frac{1}{N}\sum_i \lVert p^{est}_i - p^{gt}_i\rVert^2}`,
    optionally after an :math:`Sim(3)` alignment of the estimate onto ground truth.

    >>> import numpy as np
    >>> from gabriel.types import Pose, Trajectory
    >>> gt = Trajectory(np.arange(3.0), [Pose.from_Rt(np.eye(3), [i, 0, 0]) for i in range(3)])
    >>> est = Trajectory(np.arange(3.0), [Pose.from_Rt(np.eye(3), [i, 0, 0]) for i in range(3)])
    >>> float(absolute_trajectory_error(est, gt))
    0.0
    """
    pe = est.positions()
    pg = gt.positions()
    if pe.shape != pg.shape or len(pe) == 0:
        raise ValueError("trajectories must be non-empty and equally sized")
    if align:
        sim3 = align_trajectories(pe, pg)
        pe = sim3.apply(pe)
    return float(np.sqrt(np.mean(np.sum((pe - pg) ** 2, axis=1))))


def relative_pose_error(est: Trajectory, gt: Trajectory, delta: int = 1) -> float:
    r"""RMS Relative Pose Error over a fixed frame gap ``delta`` (Manual Eq. 15.2).

    Measures local drift independent of global alignment.
    """
    if len(est) != len(gt) or len(est) <= delta:
        raise ValueError("trajectories must be equal length and longer than delta")
    errs = []
    for i in range(len(est) - delta):
        rel_est = est.poses[i].inverse() * est.poses[i + delta]
        rel_gt = gt.poses[i].inverse() * gt.poses[i + delta]
        diff = rel_gt.inverse() * rel_est
        trans = np.linalg.norm(diff.translation)
        rot = np.linalg.norm(log_so3(diff.rotation))
        errs.append(trans + rot)
    return float(np.sqrt(np.mean(np.square(errs))))


def tracking_loss_rate(lost_flags: np.ndarray | list[bool]) -> float:
    r"""Fraction of frames on which the local odometry reported lost tracking.

    Gabriel's primary failure signal (Manual §15.3).

    >>> tracking_loss_rate([False, False, True, True])
    0.5
    """
    flags = np.asarray(list(lost_flags), dtype=bool)
    if flags.size == 0:
        return 0.0
    return float(flags.mean())


def envelope_volume(occupied: np.ndarray, cell_volume: float = 1.0) -> float:
    r"""Volume of the failure region: number of failing cells times cell volume.

    ``occupied`` is a boolean N-D grid where ``True`` marks a flight-state cell whose
    failure probability exceeds the threshold (Manual Eq. 11.4). This is the scalar
    objective the self-aware controller is designed to *shrink*.

    >>> import numpy as np
    >>> envelope_volume(np.array([[True, False], [True, True]]), cell_volume=0.5)
    1.5
    """
    occ = np.asarray(occupied, dtype=bool)
    return float(occ.sum() * cell_volume)
