r"""Prove envelope shrinkage: re-fly the sweep with the self-aware controller and measure.

This realizes the "algorithm" half: the envelope from :mod:`run_sweep` trains a
:class:`~gabriel.core.predictor.FailurePredictor`; we then run the full
:class:`~gabriel.core.self_aware_pipeline.SelfAwarePipeline` on identical flights and
compare the trajectory error (ATE) and the residual failure region against the
odometry-only baseline (Manual §6, P6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gabriel.align.sim3 import align_trajectories
from gabriel.components.mock import MockGlobalLocalizer, MockOdometry
from gabriel.core.predictor import FailurePredictor
from gabriel.core.self_aware_pipeline import SelfAwarePipeline
from gabriel.envelope.metrics import absolute_trajectory_error
from gabriel.sim.interface import SweepSpec
from gabriel.sim.mock_backend import MockSimulator
from gabriel.study.run_sweep import run_sweep
from gabriel.types import Sim3, Trajectory

__all__ = ["compare_shrinkage", "ShrinkageReport"]


@dataclass
class ShrinkageReport:
    ate_baseline: float
    ate_controller: float
    anchored_fraction: float

    @property
    def ate_reduction(self) -> float:
        """Relative ATE reduction achieved by the controller (1.0 = perfect)."""
        if self.ate_baseline == 0:
            return 0.0
        return float(1.0 - self.ate_controller / self.ate_baseline)


def _gt_trajectory(frames) -> Trajectory:
    return Trajectory(
        times=np.array([f.t for f in frames]),
        poses=[f.gt_pose for f in frames],
    )


def compare_shrinkage(spec: SweepSpec, seed: int = 0) -> ShrinkageReport:
    """Train on a baseline sweep, then compare controller-on vs odometry-only ATE."""
    # 1) Study: measure the envelope and fit the predictor.
    outcome = run_sweep(spec, simulator=MockSimulator(seed=seed))
    predictor = FailurePredictor(axes=spec.axes).fit(outcome.states, outcome.failed)

    sim = MockSimulator(seed=seed + 100)
    ate_base, ate_ctrl, anchored, total = [], [], 0, 0

    for condition in spec.conditions():
        frames = sim.fly(condition, duration=spec.duration, dt=spec.dt)
        gt = _gt_trajectory(frames)

        # Baseline: odometry only, no controller.
        base = SelfAwarePipeline(
            odometry=MockOdometry(seed=seed),
            predictor=predictor,
            enable_controller=False,
        ).run(frames)

        # Controller: predict-then-pre-empt with the global localizer.
        ctrl = SelfAwarePipeline(
            odometry=MockOdometry(seed=seed),
            predictor=predictor,
            localizer=MockGlobalLocalizer(seed=seed + 1),
            sim3=Sim3(),  # mock components already share the global frame
            enable_controller=True,
        ).run(frames)

        # Unaligned global error: fusion with absolute anchors corrects *drift*, which a
        # Sim(3)-aligned ATE would partially mask (Manual §15.2). Both estimates already
        # share ground truth's origin, so this is a fair, drift-revealing comparison.
        ate_base.append(absolute_trajectory_error(base.trajectory, gt, align=False))
        ate_ctrl.append(absolute_trajectory_error(ctrl.trajectory, gt, align=False))
        anchored += ctrl.anchored_steps
        total += len(frames)

    return ShrinkageReport(
        ate_baseline=float(np.mean(ate_base)),
        ate_controller=float(np.mean(ate_ctrl)),
        anchored_fraction=anchored / max(total, 1),
    )
