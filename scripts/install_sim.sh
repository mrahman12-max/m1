#!/usr/bin/env bash
# Install a photorealistic / fast UAV simulator backend.
#
# Gabriel is sim-agnostic: any backend that yields synchronized RGB + IMU + ground-truth
# pose satisfies gabriel.sim.interface.Simulator. Choose one:
#
#   * Cosys-AirSim / Colosseum  - maintained AirSim fork, RTX-ish Unreal, IMU + GT, ROS2.
#   * Flightmare                - fast (Unity render ~230 Hz, physics ~200 kHz) dense sweeps.
#   * NVIDIA Isaac Sim          - Omniverse RTX + Replicator domain randomization + GPU-parallel.
#   * gym-pybullet-drones       - lightweight dynamics only (no photoreal camera).
set -euo pipefail

cat <<'EOF'
[gabriel] Simulator install pointers:
  Cosys-AirSim : https://github.com/Cosys-Lab/Cosys-AirSim
  Colosseum    : https://github.com/CodexLabsLLC/Colosseum
  Flightmare   : https://github.com/uzh-rpg/flightmare
  Isaac Sim    : https://developer.nvidia.com/isaac/sim   (Omniverse launcher / container)
  pybullet     : pip install gym-pybullet-drones

After install, implement/enable the matching backend in src/gabriel/sim/ and select it
via SweepSpec / config. The mock backend (always available) needs none of these.
EOF
