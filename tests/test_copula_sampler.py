"""
Tests for src.copula_sampler:
  - Gaussian copula: uniform marginals, empirical correlation, edge rho values
  - Mirrored Clayton copula: uniform marginals, positive tail dependence
  - sample_copula dispatch
  - Edge cases: rho boundaries, extreme theta
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from scipy.stats import kendalltau, kstest, uniform

from src.copula_sampler import (
    sample_copula,
    sample_gaussian_copula,
    sample_mirrored_clayton_copula,
)


N = 10_000  # sample size for statistical tests


# ---------------------------------------------------------------------------
# Gaussian copula
# ---------------------------------------------------------------------------

class TestGaussianCopula:

    def test_output_shape(self):
        rng = np.random.default_rng(0)
        u = sample_gaussian_copula(N, rho=0.5, rng=rng)
        assert u.shape == (N, 2)

    def test_output_in_unit_square(self):
        rng = np.random.default_rng(1)
        u = sample_gaussian_copula(N, rho=0.3, rng=rng)
        assert u.min() >= 0.0
        assert u.max() <= 1.0

    def test_marginals_uniform(self):
        rng = np.random.default_rng(2)
        u = sample_gaussian_copula(N, rho=0.6, rng=rng)
        for col in range(2):
            stat, p = kstest(u[:, col], "uniform")
            assert p > 0.01, f"Marginal {col} not uniform: KS p={p:.4f}"

    def test_zero_rho_approximately_independent(self):
        rng = np.random.default_rng(3)
        u = sample_gaussian_copula(N, rho=0.0, rng=rng)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        assert abs(tau) < 0.04  # should be near zero

    def test_positive_rho_positive_kendall_tau(self):
        rng = np.random.default_rng(4)
        u = sample_gaussian_copula(N, rho=0.7, rng=rng)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        assert tau > 0.3  # should be meaningfully positive

    def test_negative_rho_negative_kendall_tau(self):
        rng = np.random.default_rng(5)
        u = sample_gaussian_copula(N, rho=-0.7, rng=rng)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        assert tau < -0.3

    def test_invalid_rho_raises(self):
        rng = np.random.default_rng(6)
        with pytest.raises(ValueError):
            sample_gaussian_copula(10, rho=1.0, rng=rng)
        with pytest.raises(ValueError):
            sample_gaussian_copula(10, rho=-1.0, rng=rng)

    def test_dtype_float64(self):
        rng = np.random.default_rng(7)
        u = sample_gaussian_copula(100, rho=0.5, rng=rng)
        assert u.dtype == np.float64

    def test_reproducible_with_same_seed(self):
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        u1 = sample_gaussian_copula(100, rho=0.4, rng=rng1)
        u2 = sample_gaussian_copula(100, rho=0.4, rng=rng2)
        np.testing.assert_array_equal(u1, u2)


# ---------------------------------------------------------------------------
# Mirrored Clayton copula
# ---------------------------------------------------------------------------

class TestMirroredClaytonCopula:

    def test_output_shape(self):
        rng = np.random.default_rng(10)
        u = sample_mirrored_clayton_copula(N, theta=1.0, rng=rng)
        assert u.shape == (N, 2)

    def test_output_in_unit_square(self):
        rng = np.random.default_rng(11)
        u = sample_mirrored_clayton_copula(N, theta=1.0, rng=rng)
        assert u.min() >= 0.0
        assert u.max() <= 1.0

    def test_marginals_uniform(self):
        rng = np.random.default_rng(12)
        u = sample_mirrored_clayton_copula(N, theta=1.0, rng=rng)
        for col in range(2):
            stat, p = kstest(u[:, col], "uniform")
            assert p > 0.01, f"Marginal {col} not uniform: KS p={p:.4f}"

    def test_positive_kendall_tau(self):
        rng = np.random.default_rng(13)
        u = sample_mirrored_clayton_copula(N, theta=2.0, rng=rng)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        # theta=2 -> tau = theta/(theta+2) = 0.5
        assert tau > 0.3, f"Expected tau > 0.3 for theta=2.0, got {tau:.4f}"

    def test_higher_theta_higher_tau(self):
        rng1 = np.random.default_rng(14)
        rng2 = np.random.default_rng(15)
        u1 = sample_mirrored_clayton_copula(N, theta=0.5, rng=rng1)
        u2 = sample_mirrored_clayton_copula(N, theta=3.0, rng=rng2)
        tau1, _ = kendalltau(u1[:, 0], u1[:, 1])
        tau2, _ = kendalltau(u2[:, 0], u2[:, 1])
        assert tau2 > tau1, f"Higher theta should give higher tau: {tau2:.4f} vs {tau1:.4f}"

    def test_invalid_theta_raises(self):
        rng = np.random.default_rng(16)
        with pytest.raises(ValueError):
            sample_mirrored_clayton_copula(10, theta=0.0, rng=rng)
        with pytest.raises(ValueError):
            sample_mirrored_clayton_copula(10, theta=-1.0, rng=rng)

    def test_upper_tail_dependence_evidence(self):
        """Mirrored Clayton should have more mass in the upper-right corner
        than in the lower-left corner (upper tail dependence property)."""
        rng = np.random.default_rng(17)
        u = sample_mirrored_clayton_copula(50_000, theta=2.0, rng=rng)
        upper_right = ((u[:, 0] > 0.9) & (u[:, 1] > 0.9)).mean()
        lower_left = ((u[:, 0] < 0.1) & (u[:, 1] < 0.1)).mean()
        assert upper_right > lower_left, (
            f"Mirrored Clayton should have upper tail dependence: "
            f"UR={upper_right:.4f} vs LL={lower_left:.4f}"
        )

    def test_dtype_float64(self):
        rng = np.random.default_rng(18)
        u = sample_mirrored_clayton_copula(100, theta=1.0, rng=rng)
        assert u.dtype == np.float64


# ---------------------------------------------------------------------------
# sample_copula dispatcher
# ---------------------------------------------------------------------------

class TestSampleCopulaDispatcher:

    def test_dispatch_gaussian(self):
        rng = np.random.default_rng(20)
        u = sample_copula(100, "gaussian", 0.5, rng)
        assert u.shape == (100, 2)
        assert u.min() >= 0.0 and u.max() <= 1.0

    def test_dispatch_mirrored_clayton(self):
        rng = np.random.default_rng(21)
        u = sample_copula(100, "mirrored_clayton", 1.0, rng)
        assert u.shape == (100, 2)
        assert u.min() >= 0.0 and u.max() <= 1.0

    def test_unknown_family_raises(self):
        rng = np.random.default_rng(22)
        with pytest.raises(ValueError, match="Unknown copula family"):
            sample_copula(100, "unknown_family", 0.5, rng)
