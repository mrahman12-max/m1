"""Gabriel -- a self-aware UAV SLAM stack that predicts and eliminates its own failure envelope.

Gabriel watches the drone's live flight state, *predicts* when the visual-SLAM front end
(e.g. ORB-SLAM3) is about to fail, and pre-emptively switches/blends to a learned global
localizer (e.g. DFNet) **before** tracking is lost. DFNet, ORB-SLAM3 and the simulators are
interchangeable backends behind clean Protocols; the failure-envelope methodology and the
predict-then-pre-empt controller are the transferable contribution.

The full study and controller run with only the core dependencies (numpy/scipy/pyyaml/
pandas) in "mock mode"; native backends are import-guarded.
"""

from __future__ import annotations

__version__ = "0.1.0"

from gabriel.core.policy import Mode, SwitchingPolicy
from gabriel.core.predictor import FailurePredictor
from gabriel.core.self_aware_pipeline import PipelineResult, SelfAwarePipeline
from gabriel.fusion.ekf import PoseFuser
from gabriel.types import FlightState, Frame, Pose, Sim3, Trajectory

__all__ = [
    "__version__",
    "Pose",
    "Sim3",
    "FlightState",
    "Frame",
    "Trajectory",
    "FailurePredictor",
    "SwitchingPolicy",
    "Mode",
    "SelfAwarePipeline",
    "PipelineResult",
    "PoseFuser",
]
