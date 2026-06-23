"""The study -> algorithm loop: map the envelope, then prove the controller shrinks it."""

from __future__ import annotations

from gabriel.study.run_sweep import SweepOutcome, run_sweep
from gabriel.study.run_with_controller import compare_shrinkage

__all__ = ["run_sweep", "SweepOutcome", "compare_shrinkage"]
