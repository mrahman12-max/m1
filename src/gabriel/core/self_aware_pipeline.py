r"""The self-aware estimation loop -- Gabriel's headline algorithm.

For every frame:

1. extract the live flight state (:mod:`gabriel.envelope.features`);
2. **predict** the failure risk (:class:`~gabriel.core.predictor.FailurePredictor`);
3. **select** an estimation mode with hysteresis
   (:class:`~gabriel.core.policy.SwitchingPolicy`) -- pre-empting failure;
4. step the local odometry and, when engaged, fold in the global localizer through
   the :math:`Sim(3)` alignment using the EKF (:class:`~gabriel.fusion.ekf.PoseFuser`).

The whole loop depends only on the Protocols in :mod:`gabriel.core.interfaces`, so it
runs identically with mock components or with ORB-SLAM3 + DFNet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gabriel.core.interfaces import GlobalLocalizer, LocalOdometryProvider
from gabriel.core.policy import Mode, SwitchingPolicy
from gabriel.core.predictor import FailurePredictor
from gabriel.envelope.features import extract_state
from gabriel.fusion.ekf import PoseFuser
from gabriel.types import Frame, Pose, Sim3, Trajectory

__all__ = ["SelfAwarePipeline", "PipelineResult"]


@dataclass
class PipelineResult:
    """Outputs of a pipeline run over a sequence of frames."""

    trajectory: Trajectory
    modes: list[Mode] = field(default_factory=list)
    risks: list[float] = field(default_factory=list)
    lost_flags: list[bool] = field(default_factory=list)
    anchored_steps: int = 0


class SelfAwarePipeline:
    def __init__(
        self,
        odometry: LocalOdometryProvider,
        predictor: FailurePredictor,
        policy: SwitchingPolicy | None = None,
        localizer: GlobalLocalizer | None = None,
        sim3: Sim3 | None = None,
        initial: Pose | None = None,
        enable_controller: bool = True,
    ) -> None:
        self.odometry = odometry
        self.predictor = predictor
        self.policy = policy or SwitchingPolicy()
        self.localizer = localizer
        self.sim3 = sim3 or Sim3()
        self.fuser = PoseFuser(initial=initial)
        self.enable_controller = enable_controller

    def run(self, frames: list[Frame]) -> PipelineResult:
        """Process ``frames`` and return the estimated trajectory + diagnostics."""
        traj = Trajectory(times=np.array([f.t for f in frames]), poses=[])
        result = PipelineResult(trajectory=traj)
        prev: Frame | None = None

        for frame in frames:
            state = extract_state(frame, prev)
            risk = self.predictor.predict_state(state) if self.enable_controller else 0.0

            reading = self.odometry.step(frame)
            self.fuser.predict(reading.relative, q_scale=1.0)

            mode = (
                self.policy.select(risk, reading.lost)
                if self.enable_controller
                else (Mode.RELOC if reading.lost else Mode.ODOM)
            )

            # Engage the global localizer when the controller asks for it (or on loss).
            if mode in (Mode.FUSE, Mode.RELOC) and self.localizer is not None:
                loc = self.localizer.localize(frame)
                if loc is not None:
                    global_pose, cov = loc
                    anchor = self.sim3.apply_pose(global_pose)
                    # On hard loss, snap; otherwise softly fuse.
                    self.fuser.update(anchor, cov=cov if mode == Mode.FUSE else cov * 0.1)
                    result.anchored_steps += 1

            traj.poses.append(Pose(self.fuser.pose.matrix.copy()))
            result.modes.append(mode)
            result.risks.append(risk)
            result.lost_flags.append(reading.lost)
            prev = frame

        return result
