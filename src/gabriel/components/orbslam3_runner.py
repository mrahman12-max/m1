r"""Import-guarded wrapper around ORB-SLAM3 (the real local-odometry backend).

The heavy C++ build (Pangolin / OpenCV / Eigen / g2o / DBoW2) is documented in
``scripts/build_orbslam3.sh`` and **not** performed in this environment. This module
shows exactly how the built system plugs into Gabriel: it drives an ORB-SLAM3 example
binary (or pybind binding) and parses its timestamped ``SE(3)`` poses + tracking state
into :class:`~gabriel.core.interfaces.OdometryReading`, so it is a drop-in for
:class:`~gabriel.components.mock.MockOdometry`.
"""

from __future__ import annotations

from pathlib import Path

from gabriel.core.interfaces import OdometryReading
from gabriel.types import Frame, Pose

__all__ = ["ORBSLAM3Odometry"]


class ORBSLAM3Odometry:
    """Adapter satisfying :class:`gabriel.core.interfaces.LocalOdometryProvider`."""

    def __init__(self, vocab: str | Path, settings: str | Path, mode: str = "mono") -> None:
        self.vocab = Path(vocab)
        self.settings = Path(settings)
        self.mode = mode
        self._system = self._connect()
        self._prev: Pose | None = None

    def _connect(self):  # pragma: no cover - requires native build
        try:
            import orbslam3  # type: ignore  # provided by the pybind build
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "ORB-SLAM3 python bindings not found. Build them first with "
                "scripts/build_orbslam3.sh, or use MockOdometry for mock-mode runs."
            ) from exc
        return orbslam3.System(str(self.vocab), str(self.settings), self.mode)

    def step(self, frame: Frame) -> OdometryReading:  # pragma: no cover - native
        Tcw, tracking_ok = self._system.process_image(frame.rgb, frame.t)
        pose = Pose(Tcw)
        if self._prev is None:
            rel = Pose.identity()
        else:
            rel = self._prev.inverse() * pose
        self._prev = pose
        return OdometryReading(rel, lost=not tracking_ok)
