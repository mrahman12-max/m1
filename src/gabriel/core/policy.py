r"""Switching/blending policy with hysteresis (Chapter 13 of the theory manual).

Given a predicted failure risk and the live tracking health, decide how to estimate
pose: trust odometry, refine it, relocalize, or fuse with the global anchor. Two
thresholds (:math:`\tau_\text{on} > \tau_\text{off}`) plus a dwell time form a
**hysteresis automaton** that prevents chattering between modes (Manual Eq. 13.1).

Crucially the switch to the global localizer is driven by *predicted* risk, so the
handoff happens **before** tracking is actually lost -- the predict-then-pre-empt idea.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["Mode", "SwitchingPolicy"]


class Mode(str, Enum):
    """Estimation modes the controller can select."""

    ODOM = "odom"        # trust local odometry
    REFINE = "refine"    # feature-metric refinement of odometry
    FUSE = "fuse"        # blend odometry with the global anchor (EKF)
    RELOC = "reloc"      # tracking lost: relocalize from the global localizer


class SwitchingPolicy:
    r"""Risk-driven, hysteresis-guarded mode selector.

    Parameters
    ----------
    tau_on:
        Risk at/above which we engage the global anchor (enter FUSE).
    tau_off:
        Risk below which we relax back toward ODOM (must be < ``tau_on``).
    dwell:
        Minimum number of steps to remain in an engaged mode before relaxing.
    """

    def __init__(self, tau_on: float = 0.6, tau_off: float = 0.3, dwell: int = 5) -> None:
        if tau_off >= tau_on:
            raise ValueError("tau_off must be strictly less than tau_on (hysteresis)")
        self.tau_on = tau_on
        self.tau_off = tau_off
        self.dwell = dwell
        self.mode = Mode.ODOM
        self._since_engage = 0

    def select(self, risk: float, lost: bool) -> Mode:
        r"""Return the mode for this step given predicted ``risk`` and ``lost`` flag.

        Hard override: if tracking is reported lost we relocalize immediately. Else the
        hysteresis automaton governs the engage/relax transition.

        >>> pol = SwitchingPolicy(tau_on=0.6, tau_off=0.3, dwell=2)
        >>> pol.select(0.1, lost=False)   # calm flight
        <Mode.ODOM: 'odom'>
        >>> pol.select(0.7, lost=False)   # risk crosses tau_on -> pre-empt
        <Mode.FUSE: 'fuse'>
        >>> pol.select(0.5, lost=False)   # between thresholds -> stay engaged (hysteresis)
        <Mode.FUSE: 'fuse'>
        >>> pol.select(0.0, lost=True)    # actual loss -> relocalize
        <Mode.RELOC: 'reloc'>
        """
        if lost:
            self.mode = Mode.RELOC
            self._since_engage = 0
            return self.mode

        engaged = self.mode in (Mode.FUSE, Mode.RELOC, Mode.REFINE)

        if not engaged:
            if risk >= self.tau_on:
                self.mode = Mode.FUSE
                self._since_engage = 0
            elif risk >= self.tau_off:
                self.mode = Mode.REFINE
            else:
                self.mode = Mode.ODOM
        else:
            self._since_engage += 1
            if risk < self.tau_off and self._since_engage >= self.dwell:
                self.mode = Mode.ODOM
                self._since_engage = 0
            elif risk >= self.tau_on:
                self.mode = Mode.FUSE
        return self.mode

    @staticmethod
    def blend_weight(risk: float, anchor_cov: float, odom_cov: float) -> float:
        r"""Covariance-weighted blend weight on the anchor (Manual Eq. 13.4).

        Inverse-variance fusion scaled by predicted risk:
        :math:`\alpha = \text{risk}\cdot\frac{1/\sigma_a^2}{1/\sigma_a^2+1/\sigma_o^2}`.

        >>> round(SwitchingPolicy.blend_weight(1.0, anchor_cov=1.0, odom_cov=1.0), 3)
        0.5
        """
        ia = 1.0 / max(anchor_cov, 1e-9)
        io = 1.0 / max(odom_cov, 1e-9)
        return float(risk * ia / (ia + io))
