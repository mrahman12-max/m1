"""Rescue behaviours invoked by the controller.

* :func:`~gabriel.rescue.featuremetric_refine.refine_pose` -- mode 2, feature-metric
  pose refinement (Chapter 7). Uses kornia for real feature maps when available; the
  numpy reference here implements the Gauss-Newton update on :math:`SE(3)`.
"""

from __future__ import annotations

from gabriel.rescue.featuremetric_refine import refine_pose

__all__ = ["refine_pose"]
