#!/usr/bin/env bash
# Fetch DFNet pretrained weights (the real global-localizer backend).
# DFNet is per-scene trained; pick the checkpoint matching your operating scene.
set -euo pipefail

DFNET_DIR="${DFNET_DIR:-third_party/DFNet}"
if [[ ! -d "$DFNET_DIR" ]]; then
  git clone https://github.com/ActiveVisionLab/DFNet.git "$DFNET_DIR"
fi

echo "[gabriel] Follow $DFNET_DIR/README to download pretrained DFNet/DFNetdm models"
echo "          (7-Scenes / Cambridge). Then point gabriel.components.DFNetLocalizer"
echo "          at the checkpoint path."
