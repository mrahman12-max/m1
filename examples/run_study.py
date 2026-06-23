"""Minimal end-to-end example: map the failure envelope and prove the controller shrinks it.

Run with only the core dependencies installed:

    python examples/run_study.py
"""

from __future__ import annotations

import numpy as np

from gabriel.sim.interface import SweepSpec
from gabriel.study.report import ascii_heatmap, envelope_summary, shrinkage_summary
from gabriel.study.run_sweep import run_sweep
from gabriel.study.run_with_controller import compare_shrinkage


def main() -> None:
    spec = SweepSpec(
        axes=("pitch_rate", "velocity"),
        grid=[np.linspace(0.0, 3.0, 12), np.linspace(0.5, 6.0, 12)],
        duration=3.0,
        dt=0.05,
    )

    print("== Step 1: measure the failure envelope (study) ==")
    outcome = run_sweep(spec)
    print(envelope_summary(outcome.envelope))
    print("\nfailure field (pitch_rate ^ vs velocity >):")
    print(ascii_heatmap(outcome.envelope))

    print("\n== Step 2: train the controller and prove envelope shrinkage (algorithm) ==")
    report = compare_shrinkage(spec)
    print(shrinkage_summary(report))


if __name__ == "__main__":
    main()
