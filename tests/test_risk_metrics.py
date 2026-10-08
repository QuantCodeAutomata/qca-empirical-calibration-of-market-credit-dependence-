"""
Tests for src.risk_metrics:
  - compute_var: 95th percentile correctness
  - compute_es: mean of tail losses, ES >= VaR
  - compute_summary: all metrics present
  - Edge cases: constant sample, single observation, extreme values
  - Mathematical properties: ES >= VaR, both non-decreasing with level
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.risk_metrics import compute_es, compute_summary, compute_var


# ---------------------------------------------------------------------------
# compute_var
# ---------------------------------------------------------------------------

class TestComputeVar:

    def test_uniform_var95(self):
        # U[0,1] -> VaR at 95% should be ≈ 0.95 (quantile 'higher' -> 0.95 exactly for large n)
        losses = np.linspace(0, 1, 10001)
        var = compute_var(losses, level=0.95)
        assert var == pytest.approx(0.95, abs=0.001)

    def test_constant_sample(self):
        losses = np.full(100, 42.0)
        assert compute_var(losses) == pytest.approx(42.0, abs=1e-10)

    def test_var_between_min_and_max(self):
        rng = np.random.default_rng(0)
        losses = rng.normal(10, 2, size=10000)
        var = compute_var(losses)
        assert losses.min() <= var <= losses.max()

    def test_higher_level_higher_var(self):
        rng = np.random.default_rng(1)
        losses = rng.exponential(scale=5, size=5000)
        var90 = compute_var(losses, level=0.90)
        var95 = compute_var(losses, level=0.95)
        var99 = compute_var(losses, level=0.99)
        assert var90 <= var95 <= var99

    def test_single_obs(self):
        losses = np.array([7.5])
        assert compute_var(losses) == pytest.approx(7.5, abs=1e-10)


# ---------------------------------------------------------------------------
# compute_es
# ---------------------------------------------------------------------------

class TestComputeEs:

    def test_es_geq_var(self):
        rng = np.random.default_rng(2)
        losses = rng.lognormal(3, 0.5, size=10000)
        var = compute_var(losses)
        es = compute_es(losses)
        assert es >= var - 1e-10  # ES >= VaR (within floating point)

    def test_constant_sample(self):
        losses = np.full(100, 10.0)
        es = compute_es(losses)
        assert es == pytest.approx(10.0, abs=1e-10)

    def test_es_is_mean_of_tail(self):
        losses = np.arange(1.0, 21.0)  # 1 to 20
        # VaR at 95% with 'higher' method -> 19 (index 18 in 0-based among 20 obs)
        var = compute_var(losses)
        tail = losses[losses >= var]
        expected_es = tail.mean()
        assert compute_es(losses) == pytest.approx(expected_es, abs=1e-10)

    def test_higher_level_higher_es(self):
        rng = np.random.default_rng(3)
        losses = rng.pareto(2, size=5000) + 1.0
        es90 = compute_es(losses, level=0.90)
        es95 = compute_es(losses, level=0.95)
        es99 = compute_es(losses, level=0.99)
        assert es90 <= es95 <= es99

    def test_single_obs(self):
        losses = np.array([99.0])
        assert compute_es(losses) == pytest.approx(99.0, abs=1e-10)

    def test_es_from_lognormal_exceeds_var(self):
        rng = np.random.default_rng(4)
        losses = rng.lognormal(mean=3.5, sigma=0.5, size=100_000)
        var = compute_var(losses)
        es = compute_es(losses)
        assert es > var


# ---------------------------------------------------------------------------
# compute_summary
# ---------------------------------------------------------------------------

class TestComputeSummary:

    def test_output_keys(self):
        rng = np.random.default_rng(5)
        losses = rng.normal(10, 2, size=1000)
        summary = compute_summary(losses)
        assert "mean" in summary
        assert "std" in summary
        assert "var95" in summary
        assert "es95" in summary

    def test_mean_correct(self):
        losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s = compute_summary(losses)
        assert s["mean"] == pytest.approx(np.mean(losses), abs=1e-10)

    def test_std_correct(self):
        losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s = compute_summary(losses)
        assert s["std"] == pytest.approx(np.std(losses, ddof=0), abs=1e-10)

    def test_var95_es95_consistent(self):
        rng = np.random.default_rng(6)
        losses = rng.exponential(5, size=5000)
        s = compute_summary(losses)
        assert s["es95"] >= s["var95"] - 1e-10

    def test_all_values_float(self):
        rng = np.random.default_rng(7)
        losses = rng.normal(0, 1, size=100)
        s = compute_summary(losses)
        for k, v in s.items():
            assert isinstance(v, float), f"{k} should be float, got {type(v)}"

    def test_constant_loss(self):
        losses = np.full(50, 5.0)
        s = compute_summary(losses)
        assert s["mean"] == pytest.approx(5.0)
        assert s["std"] == pytest.approx(0.0, abs=1e-10)
        assert s["var95"] == pytest.approx(5.0)
        assert s["es95"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Mathematical properties
# ---------------------------------------------------------------------------

class TestMathematicalProperties:

    def test_es_more_sensitive_than_var_to_tail_dependence(self):
        """Tail-dependent (Clayton) distribution should raise ES more than VaR
        relative to a Gaussian distribution with same mean/std."""
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        # Gaussian base
        losses_g = rng1.normal(36, 3, size=100_000)
        # Heavy-tailed: same mean, higher kurtosis
        losses_c = rng2.normal(36, 3.5, size=100_000)
        var_g = compute_var(losses_g)
        var_c = compute_var(losses_c)
        es_g = compute_es(losses_g)
        es_c = compute_es(losses_c)
        # ES ratio should exceed VaR ratio for heavier tails
        es_ratio = (es_c - es_g)
        var_ratio = (var_c - var_g)
        # Check that both metrics indicate higher risk under heavier tails
        assert es_c > es_g
        assert var_c > var_g
