r"""``gabriel`` command-line entry point.

Subcommands:
  * ``sweep``  -- map the failure envelope in the mock simulator and print it.
  * ``study``  -- run the full study->controller loop and report envelope shrinkage.
  * ``info``   -- show the library version and which optional backends are available.
"""

from __future__ import annotations

import argparse

import numpy as np

from gabriel import __version__
from gabriel.sim.interface import SweepSpec
from gabriel.study.report import ascii_heatmap, envelope_summary, shrinkage_summary
from gabriel.study.run_sweep import run_sweep
from gabriel.study.run_with_controller import compare_shrinkage


def _default_spec() -> SweepSpec:
    return SweepSpec(
        axes=("pitch_rate", "velocity"),
        grid=[np.linspace(0.0, 3.0, 12), np.linspace(0.5, 6.0, 12)],
        duration=3.0,
        dt=0.05,
    )


def _cmd_sweep(args: argparse.Namespace) -> int:
    outcome = run_sweep(_default_spec())
    print(envelope_summary(outcome.envelope))
    print("\nfailure field (pitch_rate ^ vs velocity >):")
    print(ascii_heatmap(outcome.envelope))
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    rep = compare_shrinkage(_default_spec())
    print(shrinkage_summary(rep))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    print(f"gabriel {__version__}")
    for name in ("torch", "gtsam", "pypose", "kornia", "sklearn", "airsim"):
        try:
            __import__(name)
            status = "available"
        except ImportError:
            status = "not installed"
        print(f"  {name:10s}: {status}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gabriel", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gabriel {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sweep", help="map the failure envelope (mock sim)").set_defaults(func=_cmd_sweep)
    sub.add_parser("study", help="run the study->controller loop").set_defaults(func=_cmd_study)
    sub.add_parser("info", help="show version and available backends").set_defaults(func=_cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
