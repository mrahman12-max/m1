r"""Failure predictor: estimate :math:`p_\text{fail}(s)` from live flight state.

Chapter 12 of the theory manual. The default is a dependency-free logistic-regression
model trained by gradient descent on the envelope study's labelled samples; when
scikit-learn / LightGBM are installed they can be dropped in behind the same API, and a
temporal GRU/TCN is the documented upgrade for modelling the *approach* to failure.

A predictor can also be built *directly from a* :class:`~gabriel.envelope.characterize.FailureEnvelope`
(a calibrated lookup), so the "study informs the algorithm" loop needs no extra training.
"""

from __future__ import annotations

import numpy as np

from gabriel.envelope.characterize import FailureEnvelope
from gabriel.types import FlightState

__all__ = ["FailurePredictor"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class FailurePredictor:
    r"""Predict probability of imminent SLAM failure from flight state.

    Parameters
    ----------
    axes:
        Flight-state axes the predictor consumes (must match training).
    """

    def __init__(self, axes: tuple[str, ...]) -> None:
        self.axes = axes
        self.w = np.zeros(len(axes))
        self.b = 0.0
        self._mu = np.zeros(len(axes))
        self._sd = np.ones(len(axes))
        self._envelope: FailureEnvelope | None = None

    # ------------------------------------------------------------------ training
    def fit(
        self,
        states: np.ndarray,
        failed: np.ndarray,
        epochs: int = 300,
        lr: float = 0.5,
    ) -> "FailurePredictor":
        r"""Fit logistic regression by gradient descent (Manual Eq. 12.2-12.4).

        Minimizes the average binary cross-entropy
        :math:`-\frac1N\sum_i [y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)]`.
        """
        X = np.asarray(states, dtype=float).reshape(-1, len(self.axes))
        y = np.asarray(failed, dtype=float).reshape(-1)
        self._mu = X.mean(axis=0)
        self._sd = X.std(axis=0) + 1e-9
        Xn = (X - self._mu) / self._sd
        n = len(y)
        for _ in range(epochs):
            p = _sigmoid(Xn @ self.w + self.b)
            grad_w = Xn.T @ (p - y) / n
            grad_b = float(np.mean(p - y))
            self.w -= lr * grad_w
            self.b -= lr * grad_b
        return self

    @classmethod
    def from_envelope(cls, env: FailureEnvelope) -> "FailurePredictor":
        """Build a calibrated lookup predictor straight from a binned envelope."""
        pred = cls(axes=env.axes)
        pred._envelope = env
        return pred

    # ---------------------------------------------------------------- inference
    def predict_state(self, state: FlightState) -> float:
        """Probability of failure for a single :class:`FlightState`."""
        x = state.as_vector(self.axes)
        if self._envelope is not None:
            return self._lookup(x)
        xn = (x - self._mu) / self._sd
        return float(_sigmoid(xn @ self.w + self.b))

    def _lookup(self, x: np.ndarray) -> float:
        env = self._envelope
        assert env is not None
        idx = []
        for i, e in enumerate(env.edges):
            j = int(np.clip(np.digitize(x[i], e) - 1, 0, len(e) - 2))
            idx.append(j)
        return float(env.p_fail[tuple(idx)])
