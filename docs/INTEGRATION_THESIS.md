# The integration thesis: every library cancels another's weakness

Gabriel's design principle is that **no single library is strong enough alone** for agile-UAV
SLAM. Each has a weakness *for our purpose*; we compose them so that one component's strength
covers another's gap, and the whole stack is fine-tunable end-to-end. Components plug in
behind the Protocols in `gabriel.core.interfaces` and `gabriel.sim.interface`, so any one can
be swapped without touching the study or the controller.

| Component | Weakness for our purpose | How the composition cancels it |
|---|---|---|
| **ORB-SLAM3** | Loses tracking under agile motion (blur, fast viewpoint, low texture); drifts; needs revisits to close loops | The controller **predicts** its failure and hands off to the global localizer *before* loss; the anchor reseeds tracking; the EKF absorbs drift |
| **DFNet** | Per-scene trained; noisy single-shot pose; no temporal smoothness; heavy | Used as an **intermittent global anchor** smoothed by fusion; behind a swappable `GlobalLocalizer` so it can be retrained/replaced per scene |
| **Cosys-AirSim / Colosseum** | Original AirSim archived; heavy Unreal; sim-to-real gap | Photorealism for **validation only**; abstraction hides the backend; domain randomization |
| **Flightmare** | Lower fidelity in fast mode | **Fast, wide** envelope coverage; a subset re-validated on a photoreal sim |
| **gym-pybullet-drones** | Almost no visual realism | Dynamics / **coverage planning** only, never camera-based scoring |
| **NVIDIA Isaac Sim** | Heavy GPU/Omniverse footprint | RTX-photoreal + **Replicator** domain randomization + GPU-parallel sweeps + ROS2; first-class backend |
| **PyPose** | Young; fewer robust kernels; slower than C++ | Provides **differentiable** SE(3)/Sim(3) so the controller trains end-to-end; heavy batch work offloaded to GTSAM and cross-checked |
| **Theseus** | GPU/memory heavy; steep learning curve | **Training-time only** differentiable optimizer for the learned handoff |
| **GTSAM** | C++ build; **not differentiable**; static graphs | Accurate runtime **MAP backend** (IMU preintegration, pose graph); a "teacher" PyPose distills against |
| **kornia** | Dense ops slow; not a SLAM | Targeted: feature-metric residual + **blur/optical-flow** envelope features, on downsampled images |
| **scikit-learn / LightGBM** | i.i.d.; can't see failure *approaching* | Temporal-window features; upgrade to a **GRU/TCN** for sequence dynamics |
| **gymnasium / SB3** | RL sample-inefficient; sim-only | **Imitation** from the envelope first; RL is a stretch refinement |
| **evo** | Global metrics; alignment can **mask** drift | Wrapped + **augmented** with failure metrics (loss-rate, time-to-failure, recovery) |
| **Hydra / OmegaConf** | Config overhead | Confined to **sweep multirun** ("all possible envelopes") |
| **pandas / pyarrow** | Memory on huge sweeps | Parquet chunking/streaming |
| **Rerun / W&B / MLflow** | Young / external / overhead | Optional, import-guarded; visualization + experiment tracking only |

## How to read this as a claim

The contribution is not "we used these libraries." It is that the **specific composition** —
predictor + hysteresis policy + Sim(3) alignment + EKF/MAP/differentiable fusion, fed by a
measured failure envelope — is arranged so the failure modes are mutually covered, and the
whole is trainable end-to-end. The per-library **ablation** in the study (disable one piece,
watch the envelope grow again) is how we test the claim rather than merely assert it.
