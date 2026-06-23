r"""Render envelope / shrinkage results to text or (optionally) matplotlib figures."""

from __future__ import annotations

from gabriel.envelope.characterize import FailureEnvelope
from gabriel.study.run_with_controller import ShrinkageReport

__all__ = ["envelope_summary", "shrinkage_summary", "ascii_heatmap"]


def envelope_summary(env: FailureEnvelope) -> str:
    occ = env.occupied
    return (
        f"Failure envelope over axes {env.axes}:\n"
        f"  cells: {occ.size}, failing (p>={env.threshold}): {int(occ.sum())}\n"
        f"  envelope volume: {env.volume():.4f} (axis units)\n"
        f"  max p_fail: {float(env.p_fail.max()):.3f}"
    )


def shrinkage_summary(rep: ShrinkageReport) -> str:
    return (
        "Envelope-shrinkage result (controller vs odometry-only):\n"
        f"  ATE baseline   : {rep.ate_baseline:.4f} m\n"
        f"  ATE controller : {rep.ate_controller:.4f} m\n"
        f"  ATE reduction  : {100 * rep.ate_reduction:.1f}%\n"
        f"  anchored frames: {100 * rep.anchored_fraction:.1f}%"
    )


def ascii_heatmap(env: FailureEnvelope) -> str:
    """A tiny 2-D ASCII heat map of the failure field (first two axes)."""
    if env.p_fail.ndim != 2:
        return "(ascii_heatmap requires a 2-D envelope)"
    glyphs = " .:-=+*#%@"
    rows = []
    for r in env.p_fail[::-1]:  # high axis-1 at top
        rows.append("".join(glyphs[min(int(p * (len(glyphs) - 1)), len(glyphs) - 1)] for p in r))
    return "\n".join(rows)
