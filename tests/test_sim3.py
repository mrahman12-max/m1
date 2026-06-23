"""Sim(3) Umeyama alignment recovers a known transform (Manual Ch. 6)."""

import numpy as np

from gabriel.align.sim3 import align_trajectories
from gabriel.math.lie import exp_so3
from gabriel.math.umeyama import umeyama_sim3


def test_recovers_known_sim3():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 3))
    R_true = exp_so3(np.array([0.4, -0.6, 0.2]))
    s_true, t_true = 1.8, np.array([2.0, -1.0, 0.5])
    Y = s_true * (R_true @ X.T).T + t_true

    s, R, t = umeyama_sim3(X, Y)
    assert np.isclose(s, s_true, atol=1e-9)
    assert np.allclose(R, R_true, atol=1e-9)
    assert np.allclose(t, t_true, atol=1e-9)


def test_align_trajectories_wrapper():
    rng = np.random.default_rng(4)
    local = rng.normal(size=(20, 3))
    glob = 2.0 * local + np.array([1.0, 2.0, 3.0])
    sim3 = align_trajectories(local, glob)
    assert np.allclose(sim3.apply(local), glob, atol=1e-9)


def test_no_reflection():
    # A mirrored target must still yield a proper rotation (det = +1).
    rng = np.random.default_rng(5)
    X = rng.normal(size=(10, 3))
    Y = X.copy()
    Y[:, 0] *= -1
    _, R, _ = umeyama_sim3(X, Y)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
