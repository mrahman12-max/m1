r"""A dependency-free analytic simulator for development, CI and the in-environment study.

It flies a drone along a smooth trajectory parameterized by the commanded flight state
and emits ground-truth poses + flight states. It does *not* render photorealistic RGB
(that is what Cosys-AirSim / Isaac Sim are for); instead the mock components consume the
flight state directly, which is sufficient to exercise the entire failure-envelope study
and the self-aware controller end-to-end.
"""

from __future__ import annotations

import numpy as np

from gabriel.math.lie import exp_so3
from gabriel.types import FlightState, Frame, Pose

__all__ = ["MockSimulator"]


class MockSimulator:
    """Analytic UAV simulator. Satisfies :class:`gabriel.sim.interface.Simulator`."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def fly(self, condition: dict, duration: float = 4.0, dt: float = 0.05) -> list[Frame]:
        """Fly one condition; ``condition`` may set ``velocity``/``pitch_rate``/etc."""
        velocity = float(condition.get("velocity", 1.0))
        pitch_rate = float(condition.get("pitch_rate", 0.0))
        roll_rate = float(condition.get("roll_rate", 0.0))
        yaw_rate = float(condition.get("yaw_rate", 0.0))

        n = max(2, int(duration / dt))
        frames: list[Frame] = []
        pos = np.zeros(3)
        heading = 0.0
        pitch = 0.0
        for i in range(n):
            t = i * dt
            heading += yaw_rate * dt
            pitch += pitch_rate * dt
            # advance along heading on the ground plane, climb with pitch.
            direction = np.array([np.cos(heading), np.sin(heading), np.sin(pitch)])
            pos = pos + velocity * dt * direction
            R = exp_so3(np.array([roll_rate * t, pitch, heading]))
            gt = Pose.from_Rt(R, pos.copy())
            state = FlightState(
                t=t,
                velocity=velocity,
                pitch=pitch,
                pitch_rate=pitch_rate,
                roll_rate=roll_rate,
                yaw_rate=yaw_rate,
                # blur grows with angular rate and speed (appearance-invariant proxy).
                blur=float(np.tanh(0.1 * (abs(pitch_rate) * velocity))),
            )
            frames.append(Frame(t=t, gt_pose=gt, state=state))
        return frames
