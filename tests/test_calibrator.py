"""
Tests for src.calibrator:
  - tau_to_gaussian_rho formula
  - tau_to_clayton_theta formula
  - Paper Table 2 parameter mapping verification
  - build_paired_dataset transformation correctness
  - estimate_kendall_tau on known cases
  - Edge cases: tau boundary values, zero tau, small datasets
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.calibrator import (
    build_paired_dataset,
    estimate_kendall_tau,
    tau_to_clayton_theta,
    tau_to_gaussian_rho,
)


# ---------------------------------------------------------------------------
# tau_to_gaussian_rho
# ---------------------------------------------------------------------------

class TestTauToGaussianRho:
    """Verify rho = sin(pi/2 * tau) for various tau values."""

    def test_tau_zero_gives_rho_zero(self):
        assert tau_to_gaussian_rho(0.0) == pytest.approx(0.0, abs=1e-12)

    def test_tau_one_gives_rho_one(self):
        assert tau_to_gaussian_rho(1.0) == pytest.approx(1.0, abs=1e-12)

    def test_tau_minus_one_gives_rho_minus_one(self):
        assert tau_to_gaussian_rho(-1.0) == pytest.approx(-1.0, abs=1e-12)

    def test_tau_half_gives_rho_sin_pi_4(self):
        expected = np.sin(np.pi / 4)
        assert tau_to_gaussian_rho(0.5) == pytest.approx(expected, abs=1e-10)

    def test_paper_bbb_full_rho(self):
        # Paper: BBB full tau=0.2848 -> rho=0.4327
        # The paper's tau is rounded from a more precise intermediate value;
        # allow ±0.001 rounding cascade from 4-decimal tau input.
        rho = tau_to_gaussian_rho(0.2848)
        assert rho == pytest.approx(0.4327, abs=0.001)

    def test_paper_bbb_covid_rho(self):
        rho = tau_to_gaussian_rho(0.4035)
        assert round(rho, 4) == 0.5922

    def test_paper_ig_full_rho(self):
        rho = tau_to_gaussian_rho(0.2732)
        assert round(rho, 4) == 0.4161

    def test_paper_hy_full_rho(self):
        rho = tau_to_gaussian_rho(0.3741)
        assert round(rho, 4) == 0.5544

    def test_paper_hy_covid_rho(self):
        # Allow ±0.001 rounding cascade from 4-decimal tau input
        rho = tau_to_gaussian_rho(0.5166)
        assert rho == pytest.approx(0.7252, abs=0.001)

    def test_output_in_minus1_1(self):
        for tau in np.linspace(-0.99, 0.99, 50):
            rho = tau_to_gaussian_rho(tau)
            assert -1.0 <= rho <= 1.0, f"rho={rho} out of range for tau={tau}"

    def test_monotone_increasing(self):
        taus = np.linspace(-0.9, 0.9, 20)
        rhos = [tau_to_gaussian_rho(t) for t in taus]
        assert all(rhos[i] < rhos[i+1] for i in range(len(rhos) - 1))


# ---------------------------------------------------------------------------
# tau_to_clayton_theta
# ---------------------------------------------------------------------------

class TestTauToClaytonTheta:
    """Verify theta = 2*tau / (1 - tau) for various tau values."""

    def test_tau_half_gives_theta_two(self):
        assert tau_to_clayton_theta(0.5) == pytest.approx(2.0, abs=1e-12)

    def test_tau_third_gives_theta_one(self):
        assert tau_to_clayton_theta(1 / 3) == pytest.approx(1.0, abs=1e-10)

    def test_paper_bbb_full_theta(self):
        # Allow ±0.001 rounding cascade from 4-decimal tau input
        theta = tau_to_clayton_theta(0.2848)
        assert theta == pytest.approx(0.7966, abs=0.001)

    def test_paper_bbb_covid_theta(self):
        # Allow ±0.001 rounding cascade from 4-decimal tau input
        theta = tau_to_clayton_theta(0.4035)
        assert theta == pytest.approx(1.3527, abs=0.001)

    def test_paper_ig_full_theta(self):
        # Allow ±0.001 rounding cascade from 4-decimal tau input
        theta = tau_to_clayton_theta(0.2732)
        assert theta == pytest.approx(0.7519, abs=0.001)

    def test_paper_ig_covid_theta(self):
        theta = tau_to_clayton_theta(0.3926)
        assert round(theta, 4) == 1.2927

    def test_paper_hy_full_theta(self):
        theta = tau_to_clayton_theta(0.3741)
        assert round(theta, 4) == 1.1954

    def test_paper_hy_covid_theta(self):
        # Allow ±0.001 rounding cascade from 4-decimal tau input
        theta = tau_to_clayton_theta(0.5166)
        assert theta == pytest.approx(2.1369, abs=0.001)

    def test_theta_positive_for_positive_tau(self):
        for tau in np.linspace(0.01, 0.99, 50):
            theta = tau_to_clayton_theta(tau)
            assert theta > 0, f"theta={theta} must be positive for tau={tau}"

    def test_theta_increases_with_tau(self):
        taus = np.linspace(0.05, 0.95, 20)
        thetas = [tau_to_clayton_theta(t) for t in taus]
        assert all(thetas[i] < thetas[i+1] for i in range(len(thetas) - 1))

    def test_negative_tau_raises(self):
        with pytest.raises(ValueError):
            tau_to_clayton_theta(-0.1)

    def test_zero_tau_raises(self):
        with pytest.raises(ValueError):
            tau_to_clayton_theta(0.0)

    def test_tau_one_raises(self):
        with pytest.raises(ValueError):
            tau_to_clayton_theta(1.0)


# ---------------------------------------------------------------------------
# estimate_kendall_tau
# ---------------------------------------------------------------------------

class TestEstimateKendallTau:
    """Verify Kendall tau estimator on known cases."""

    def test_perfectly_concordant(self):
        x = np.arange(1, 11, dtype=float)
        y = np.arange(1, 11, dtype=float)
        tau = estimate_kendall_tau(x, y)
        assert tau == pytest.approx(1.0, abs=1e-10)

    def test_perfectly_discordant(self):
        x = np.arange(1, 11, dtype=float)
        y = np.arange(10, 0, -1, dtype=float)
        tau = estimate_kendall_tau(x, y)
        assert tau == pytest.approx(-1.0, abs=1e-10)

    def test_independent_approx_zero(self):
        rng = np.random.default_rng(777)
        x = rng.normal(size=2000)
        y = rng.normal(size=2000)
        tau = estimate_kendall_tau(x, y)
        assert abs(tau) < 0.05  # near zero for large independent samples

    def test_small_sample_two_concordant(self):
        x = np.array([1.0, 2.0])
        y = np.array([1.0, 2.0])
        tau = estimate_kendall_tau(x, y)
        assert tau == pytest.approx(1.0, abs=1e-10)

    def test_returns_float(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        assert isinstance(estimate_kendall_tau(x, y), float)

    def test_symmetric(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=100)
        y = rng.normal(size=100) + 0.5 * x
        tau_xy = estimate_kendall_tau(x, y)
        tau_yx = estimate_kendall_tau(y, x)
        assert tau_xy == pytest.approx(tau_yx, abs=1e-10)


# ---------------------------------------------------------------------------
# build_paired_dataset
# ---------------------------------------------------------------------------

class TestBuildPairedDataset:
    """Verify X_t and Y_t transformations and NA removal."""

    def _make_series(self, values, dates=None) -> pd.Series:
        if dates is None:
            dates = pd.date_range("2020-01-01", periods=len(values), freq="B")
        return pd.Series(values, index=pd.DatetimeIndex(dates))

    def test_output_columns(self):
        market = self._make_series([100.0, 101.0, 102.0, 103.0])
        credit = self._make_series([1.0, 1.1, 1.2, 1.3])
        df = build_paired_dataset(market, credit, "TEST")
        assert set(df.columns) == {"date", "market_level", "credit_level", "X_t", "Y_t", "proxy"}

    def test_first_row_dropped(self):
        market = self._make_series([100.0, 101.0, 102.0, 103.0])
        credit = self._make_series([1.0, 1.1, 1.2, 1.3])
        df = build_paired_dataset(market, credit, "TEST")
        # 4 aligned observations -> 3 after differencing
        assert len(df) == 3

    def test_x_t_formula(self):
        # X_t = -log(S_t / S_{t-1})
        prices = [100.0, 110.0, 99.0]
        market = self._make_series(prices)
        credit = self._make_series([1.0, 1.1, 1.2])
        df = build_paired_dataset(market, credit, "TEST")
        expected_x1 = -np.log(110.0 / 100.0)
        expected_x2 = -np.log(99.0 / 110.0)
        assert df["X_t"].iloc[0] == pytest.approx(expected_x1, abs=1e-10)
        assert df["X_t"].iloc[1] == pytest.approx(expected_x2, abs=1e-10)

    def test_y_t_formula(self):
        # Y_t = OAS_t - OAS_{t-1}
        market = self._make_series([100.0, 101.0, 102.0])
        oas = [1.0, 1.5, 1.2]
        credit = self._make_series(oas)
        df = build_paired_dataset(market, credit, "TEST")
        assert df["Y_t"].iloc[0] == pytest.approx(1.5 - 1.0, abs=1e-10)
        assert df["Y_t"].iloc[1] == pytest.approx(1.2 - 1.5, abs=1e-10)

    def test_proxy_label(self):
        market = self._make_series([100.0, 101.0, 102.0])
        credit = self._make_series([1.0, 1.1, 1.2])
        df = build_paired_dataset(market, credit, "BBB")
        assert (df["proxy"] == "BBB").all()

    def test_inner_join_drops_missing_dates(self):
        # Market has 4 dates, credit has 3 (missing one)
        market_dates = pd.bdate_range("2020-01-01", periods=4)
        credit_dates = pd.bdate_range("2020-01-01", periods=3)
        market = pd.Series([100, 101, 102, 103], index=market_dates)
        credit = pd.Series([1.0, 1.1, 1.2], index=credit_dates)
        df = build_paired_dataset(market, credit, "TEST")
        # 3 common observations -> 2 after differencing
        assert len(df) == 2

    def test_no_nans_in_output(self):
        market = self._make_series([100.0, 101.0, 102.0, 103.0])
        credit = self._make_series([1.0, 1.1, 1.2, 1.3])
        df = build_paired_dataset(market, credit, "TEST")
        assert df[["X_t", "Y_t"]].isna().sum().sum() == 0
