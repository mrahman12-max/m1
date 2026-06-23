"""EKF fusion pulls drifting odometry back toward ground truth (Manual Ch. 8)."""

import numpy as np

from gabriel.fusion.ekf import PoseFuser
from gabriel.types import Pose


def test_anchor_corrects_drift():
    rng = np.random.default_rng(0)
    gt = Pose.identity()
    odom_only = Pose.identity()
    fuser = PoseFuser(anchor_cov=1e-3, process_cov=1e-2)

    drift_err = []
    fused_err = []
    for step in range(60):
        true_rel = Pose.from_Rt(np.eye(3), [0.1, 0.0, 0.0])
        gt = gt * true_rel
        # odometry sees the motion with a biased drift.
        noisy_rel = true_rel * Pose.from_Rt(np.eye(3), rng.normal(scale=0.02, size=3) + 0.01)
        odom_only = odom_only * noisy_rel
        fuser.predict(noisy_rel)
        # a drift-free absolute anchor every 10 steps.
        if step % 10 == 9:
            fuser.update(Pose(gt.matrix.copy()))
        drift_err.append(np.linalg.norm(odom_only.translation - gt.translation))
        fused_err.append(np.linalg.norm(fuser.pose.translation - gt.translation))

    # Fusion must end much closer to ground truth than odometry-only.
    assert np.mean(fused_err[-10:]) < 0.5 * np.mean(drift_err[-10:])


def test_perfect_anchor_snaps():
    fuser = PoseFuser(anchor_cov=1e-9)
    fuser.predict(Pose.from_Rt(np.eye(3), [5.0, 0.0, 0.0]))
    target = Pose.from_Rt(np.eye(3), [0.0, 0.0, 0.0])
    fuser.update(target, cov=1e-12)
    assert np.allclose(fuser.pose.translation, target.translation, atol=1e-4)
