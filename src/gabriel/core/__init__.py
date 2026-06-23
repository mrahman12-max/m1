"""The self-aware estimation core -- Gabriel's headline contribution.

* :mod:`~gabriel.core.interfaces` -- Protocols making components interchangeable.
* :class:`~gabriel.core.predictor.FailurePredictor` -- predicts envelope entry.
* :class:`~gabriel.core.policy.SwitchingPolicy` -- hysteresis switch/blend.
* :class:`~gabriel.core.self_aware_pipeline.SelfAwarePipeline` -- the closed loop.
"""

from __future__ import annotations

from gabriel.core.policy import Mode, SwitchingPolicy
from gabriel.core.predictor import FailurePredictor
from gabriel.core.self_aware_pipeline import PipelineResult, SelfAwarePipeline

__all__ = [
    "Mode",
    "SwitchingPolicy",
    "FailurePredictor",
    "SelfAwarePipeline",
    "PipelineResult",
]
