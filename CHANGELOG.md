# Changelog

All notable changes to Gabriel are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-06-23

Initial release of the Gabriel library.

### Added
- **Self-aware estimation core** (`gabriel.core`): failure predictor, hysteresis
  switching/blending policy, and the closed-loop self-aware pipeline.
- **Failure-envelope study** (`gabriel.envelope`, `gabriel.study`): reconfigurable
  multi-axis sweeps, failure-field characterization, envelope volume, and the
  study→controller shrinkage comparison.
- **Fusion / alignment / rescue**: error-state EKF on SE(3), Umeyama Sim(3) alignment,
  feature-metric Gauss–Newton refinement.
- **Interchangeable backends** behind Protocols: mock simulator + mock components (run
  everywhere), and import-guarded ORB-SLAM3 / DFNet / Isaac-Sim / Flightmare adapters.
- **Math reference** (`gabriel.math`) with doctests asserting code == manual equations.
- **`gabriel` CLI** (`info`, `sweep`, `study`).
- **Documentation**: two-tier Sphinx site + a LaTeX theory manual deriving every algorithm.
- **70+ tests** runnable with core dependencies only.
