r"""Build the N-D failure envelope from labelled flight states (Manual §11).

We estimate the failure field :math:`p_\text{fail}(s)=P(\text{fail}\mid s)` by binning
samples over a chosen set of flight-state axes, then threshold it to obtain the
*envelope* as a superlevel set :math:`\{s: p_\text{fail}(s)\ge\tau\}`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gabriel.envelope.metrics import envelope_volume

__all__ = ["FailureEnvelope", "characterize"]


@dataclass
class FailureEnvelope:
    """A binned estimate of the failure field over chosen axes."""

    axes: tuple[str, ...]
    edges: list[np.ndarray]          # bin edges per axis
    p_fail: np.ndarray               # N-D grid of failure probabilities
    counts: np.ndarray               # samples per cell (for confidence)
    threshold: float = 0.5

    @property
    def occupied(self) -> np.ndarray:
        """Boolean grid: cells whose failure probability exceeds the threshold."""
        return self.p_fail >= self.threshold

    def volume(self) -> float:
        """Failure-region volume in axis units (Manual Eq. 11.4)."""
        cell = 1.0
        for e in self.edges:
            cell *= float(np.mean(np.diff(e))) if len(e) > 1 else 1.0
        return envelope_volume(self.occupied, cell_volume=cell)


def characterize(
    states: np.ndarray,
    failed: np.ndarray,
    axes: tuple[str, ...],
    bins: int | list[int] = 10,
    threshold: float = 0.5,
    ranges: list[tuple[float, float]] | None = None,
) -> FailureEnvelope:
    r"""Estimate the failure envelope by histogram binning.

    Parameters
    ----------
    states:
        ``(N, d)`` array of flight-state feature vectors (columns match ``axes``).
    failed:
        ``(N,)`` boolean/0-1 array: did the SLAM system fail at that sample.
    axes:
        Names of the ``d`` axes (for labelling / transfer across simulators).
    bins:
        Bins per axis (int for uniform, or a per-axis list).
    threshold:
        :math:`\tau` defining the envelope superlevel set.

    Examples
    --------
    A synthetic field that fails above a velocity threshold is recovered:

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> v = rng.uniform(0, 10, size=2000)
    >>> states = v.reshape(-1, 1)
    >>> failed = v > 6.0
    >>> env = characterize(states, failed, axes=("velocity",), bins=10, ranges=[(0, 10)])
    >>> # high-velocity cells are in the envelope, low-velocity ones are not
    >>> bool(env.occupied[-1] and not env.occupied[0])
    True
    """
    states = np.asarray(states, dtype=float)
    failed = np.asarray(failed, dtype=float)
    if states.ndim != 2 or states.shape[1] != len(axes):
        raise ValueError("states must be (N, len(axes))")
    d = states.shape[1]
    if isinstance(bins, int):
        bins = [bins] * d

    if ranges is None:
        ranges = [(float(states[:, i].min()), float(states[:, i].max())) for i in range(d)]

    edges = [np.linspace(r[0], r[1], b + 1) for r, b in zip(ranges, bins)]

    total, _ = np.histogramdd(states, bins=edges)
    fails, _ = np.histogramdd(states, bins=edges, weights=failed)

    with np.errstate(invalid="ignore", divide="ignore"):
        p_fail = np.where(total > 0, fails / total, 0.0)

    return FailureEnvelope(
        axes=axes,
        edges=edges,
        p_fail=p_fail,
        counts=total,
        threshold=threshold,
    )
