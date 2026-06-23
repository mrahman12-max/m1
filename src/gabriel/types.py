r"""Core data types shared across Gabriel: poses, similarity transforms, flight state.

These are deliberately lightweight (numpy-backed dataclasses). The differentiable
path (PyPose tensors) mirrors the same algebra; see ``gabriel.math.lie``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gabriel.math.lie import exp_se3, log_se3

__all__ = ["Pose", "Sim3", "FlightState", "Frame", "Trajectory"]


@dataclass
class Pose:
    r"""A rigid body pose :math:`T \in SE(3)` as a 4x4 homogeneous matrix.

    >>> p = Pose.identity()
    >>> p.translation.tolist()
    [0.0, 0.0, 0.0]
    """

    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        self.matrix = np.asarray(self.matrix, dtype=float).reshape(4, 4)

    @classmethod
    def identity(cls) -> "Pose":
        return cls(np.eye(4))

    @classmethod
    def from_Rt(cls, R: np.ndarray, t: np.ndarray) -> "Pose":
        T = np.eye(4)
        T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
        T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
        return cls(T)

    @classmethod
    def exp(cls, xi: np.ndarray) -> "Pose":
        """Build a pose from a twist ``xi=(rho, phi)`` (translation first)."""
        return cls(exp_se3(xi))

    @property
    def rotation(self) -> np.ndarray:
        return self.matrix[:3, :3]

    @property
    def translation(self) -> np.ndarray:
        return self.matrix[:3, 3]

    def log(self) -> np.ndarray:
        """Twist coordinates ``(rho, phi)`` of this pose."""
        return log_se3(self.matrix)

    def inverse(self) -> "Pose":
        Rt = self.rotation.T
        return Pose.from_Rt(Rt, -Rt @ self.translation)

    def __mul__(self, other: "Pose") -> "Pose":
        return Pose(self.matrix @ other.matrix)

    def __matmul__(self, other: "Pose") -> "Pose":
        return self.__mul__(other)


@dataclass
class Sim3:
    r"""A similarity transform :math:`(s, R, t)` mapping local -> global frame.

    Applies as :math:`y = s R x + t`. See :func:`gabriel.math.umeyama.umeyama_sim3`.

    >>> import numpy as np
    >>> S = Sim3(2.0, np.eye(3), np.array([1.0, 0.0, 0.0]))
    >>> S.apply(np.array([[1.0, 0.0, 0.0]])).tolist()
    [[3.0, 0.0, 0.0]]
    """

    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        self.rotation = np.asarray(self.rotation, dtype=float).reshape(3, 3)
        self.translation = np.asarray(self.translation, dtype=float).reshape(3)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Transform an ``(N, 3)`` array of points into the target frame."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self.scale * (self.rotation @ pts.T).T + self.translation

    def apply_pose(self, pose: Pose) -> Pose:
        """Transform a full pose (rotation composes, translation maps as a point)."""
        R = self.rotation @ pose.rotation
        t = self.scale * (self.rotation @ pose.translation) + self.translation
        return Pose.from_Rt(R, t)


@dataclass
class FlightState:
    r"""The drone's instantaneous flight state -- the axes of the failure envelope.

    All quantities in SI units so envelopes are comparable across simulators and
    real flight (Manual §11, "envelope in physics, not pixels").
    """

    t: float
    velocity: float = 0.0           # |linear velocity| [m/s]
    pitch: float = 0.0              # pitch attitude [rad]
    pitch_rate: float = 0.0         # pitch angular rate [rad/s]
    roll_rate: float = 0.0          # [rad/s]
    yaw_rate: float = 0.0           # [rad/s]
    blur: float = 0.0               # appearance-invariant motion-blur proxy [0..1]
    optical_flow: float = 0.0       # mean optical-flow magnitude [px/frame]

    def as_vector(self, axes: tuple[str, ...]) -> np.ndarray:
        """Return the chosen ``axes`` as a feature vector (order preserved)."""
        return np.array([getattr(self, a) for a in axes], dtype=float)


@dataclass
class Frame:
    """A single timestamped sensor sample with ground truth (sim) when available."""

    t: float
    rgb: np.ndarray | None = None
    imu: np.ndarray | None = None           # (6,) gyro+accel, body frame
    gt_pose: Pose | None = None             # ground-truth pose (simulation)
    state: FlightState | None = None


@dataclass
class Trajectory:
    """An ordered set of timestamped poses (estimated or ground truth)."""

    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    poses: list[Pose] = field(default_factory=list)

    def positions(self) -> np.ndarray:
        """``(N, 3)`` array of translations."""
        if not self.poses:
            return np.zeros((0, 3))
        return np.stack([p.translation for p in self.poses])

    def __len__(self) -> int:
        return len(self.poses)
