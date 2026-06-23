r"""Import-guarded wrapper around DFNet (the real global-localizer backend).

DFNet is an Absolute Pose Regression network (ECCV 2022): RGB -> global 6-DoF pose +
dense feature map, trained per-scene. ``torch`` is imported lazily so the rest of
Gabriel runs without it. This adapter satisfies
:class:`~gabriel.core.interfaces.GlobalLocalizer`, making it a drop-in for
:class:`~gabriel.components.mock.MockGlobalLocalizer`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gabriel.types import Frame, Pose

__all__ = ["DFNetLocalizer"]


class DFNetLocalizer:
    """Adapter satisfying :class:`gabriel.core.interfaces.GlobalLocalizer`."""

    def __init__(self, checkpoint: str | Path, device: str = "cuda", cov: float = 0.04) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.cov = cov
        self._model = self._load()

    def _load(self):  # pragma: no cover - requires torch + weights
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "PyTorch not found. Install the [opt] extras and download DFNet weights "
                "(scripts/download_weights.sh), or use MockGlobalLocalizer."
            ) from exc
        import torch

        model = torch.load(self.checkpoint, map_location=self.device)
        model.eval()
        return model

    def localize(self, frame: Frame) -> tuple[Pose, float] | None:  # pragma: no cover
        if frame.rgb is None:
            return None
        import torch

        with torch.no_grad():
            x = torch.from_numpy(np.asarray(frame.rgb)).to(self.device).float()
            x = x.permute(2, 0, 1).unsqueeze(0) / 255.0
            pose_vec = self._model(x).cpu().numpy().reshape(-1)
        # pose_vec = [tx, ty, tz, qx, qy, qz, qw] in the scene frame.
        from scipy.spatial.transform import Rotation

        t = pose_vec[:3]
        R = Rotation.from_quat(pose_vec[3:7]).as_matrix()
        return Pose.from_Rt(R, t), self.cov
