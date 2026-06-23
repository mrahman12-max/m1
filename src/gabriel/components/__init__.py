"""Interchangeable SLAM components.

* :mod:`~gabriel.components.mock` -- analytic odometry + global localizer used by the
  study and tests (no native deps). The mock odometry *deliberately* fails inside a
  configurable flight-state envelope so the controller has something real to defeat.
* ``orbslam3_runner`` / ``dfnet_runner`` -- import-guarded wrappers around the real C++/
  PyTorch systems (documented; not built in this environment).
"""

from __future__ import annotations

from gabriel.components.mock import MockGlobalLocalizer, MockOdometry

__all__ = ["MockOdometry", "MockGlobalLocalizer"]
