# Glossary

- **SLAM** — Simultaneous Localization and Mapping: building a map while figuring out where
  you are inside it.
- **Visual odometry** — estimating motion frame-to-frame from a camera; accurate short-term
  but accumulates **drift**.
- **ORB-SLAM3** — a widely used visual(-inertial) SLAM system; Gabriel's default *local
  odometry* backend.
- **DFNet** — a neural network that regresses an **absolute** camera pose from a single image;
  Gabriel's default *global localizer* backend.
- **Failure envelope** — the region of flight states (tilt, speed, …) where the SLAM front end
  loses tracking. Gabriel measures it and shrinks it.
- **Flight state** — the drone's instantaneous motion descriptors (velocity, pitch, pitch
  rate, …) in SI units; the axes of the envelope.
- **Relocalization** — recovering pose after tracking is lost.
- **Drift** — slow accumulation of position error in odometry.
- **ATE / RPE** — Absolute Trajectory Error / Relative Pose Error: standard accuracy metrics.
- **SE(3) / SO(3) / Sim(3)** — the mathematical groups of rigid motions / rotations / rigid
  motions-with-scale.
- **EKF** — Extended Kalman Filter: the fusion that blends odometry with anchors.
- **Hysteresis** — using two thresholds (and a dwell time) so a switch doesn't flip-flop.
- **Pre-emption** — switching to the backup *before* failure, driven by the prediction.
- **Domain randomization** — randomizing a simulator's appearance so learned models transfer
  to reality.
- **Mock mode** — running the whole pipeline with lightweight stand-ins for the heavy
  backends, so it works on any machine with just numpy/scipy.
