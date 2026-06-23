"""SE(3)/SO(3) Lie-group round-trip tests (Manual Ch. 1)."""

import numpy as np

from gabriel.math.lie import adjoint_se3, exp_se3, exp_so3, log_se3, log_so3


def _random_rotation_vector(rng, max_angle=0.95 * np.pi):
    """Sample a rotation vector with angle in (0, max_angle) -- where log(exp(.)) is injective."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.0, max_angle)
    return axis * angle


def test_so3_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        phi = _random_rotation_vector(rng)
        R = exp_so3(phi)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
        assert np.allclose(log_so3(R), phi, atol=1e-7)


def test_se3_exp_log_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        xi = np.concatenate([rng.normal(scale=1.5, size=3), _random_rotation_vector(rng)])
        assert np.allclose(log_se3(exp_se3(xi)), xi, atol=1e-7)


def test_adjoint_definition():
    # Ad_T xi == log(T exp(xi) T^-1)
    rng = np.random.default_rng(2)
    T = exp_se3(rng.normal(size=6))
    xi = rng.normal(scale=1e-3, size=6)
    lhs = adjoint_se3(T) @ xi
    rhs = log_se3(T @ exp_se3(xi) @ np.linalg.inv(T))
    assert np.allclose(lhs, rhs, atol=1e-6)
