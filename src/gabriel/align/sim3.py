r"""Estimate the :math:`Sim(3)` between a local odometry frame and the global frame.

Thin wrapper over :func:`gabriel.math.umeyama.umeyama_sim3` operating on
:class:`~gabriel.types.Trajectory` / :class:`~gabriel.types.Pose` objects.
"""

from __future__ import annotations

import numpy as np

from gabriel.math.umeyama import umeyama_sim3
from gabriel.types import Pose, Sim3

__all__ = ["align_trajectories", "align_pose_pairs"]


def align_trajectories(local: np.ndarray, glob: np.ndarray, with_scale: bool = True) -> Sim3:
    """Align local positions onto global positions, returning a :class:`Sim3`.

    ``local`` and ``glob`` are ``(N, 3)`` position arrays of corresponding samples.
    """
    s, R, t = umeyama_sim3(local, glob, with_scale=with_scale)
    return Sim3(scale=s, rotation=R, translation=t)


def align_pose_pairs(
    local_poses: list[Pose], global_poses: list[Pose], with_scale: bool = True
) -> Sim3:
    """Align two equally-ordered lists of poses by their translations."""
    local = np.stack([p.translation for p in local_poses])
    glob = np.stack([p.translation for p in global_poses])
    return align_trajectories(local, glob, with_scale=with_scale)
