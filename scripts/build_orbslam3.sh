#!/usr/bin/env bash
# Build ORB-SLAM3 and its Python bindings (the real local-odometry backend).
#
# This is a HEAVY native build and is intentionally NOT run in mock-mode environments.
# It is documented here so the interchangeable `gabriel.components.orbslam3_runner`
# backend can be enabled on a workstation.
set -euo pipefail

echo "[gabriel] ORB-SLAM3 dependencies: C++17 toolchain, CMake, Eigen3, OpenCV,"
echo "          Pangolin, plus the bundled DBoW2 and g2o."

ORB_DIR="${ORB_DIR:-third_party/ORB_SLAM3}"
if [[ ! -d "$ORB_DIR" ]]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$ORB_DIR"
fi

cd "$ORB_DIR"
chmod +x build.sh
./build.sh
echo "[gabriel] Build the python bindings (e.g. ORB_SLAM3-PythonBindings) and ensure"
echo "          'import orbslam3' works, then use gabriel.components.ORBSLAM3Odometry."
