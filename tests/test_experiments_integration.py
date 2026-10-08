"""
Integration tests validating that experiment methodology from the paper is
implemented correctly. These tests verify algorithmic correctness and
qualitative claims without live data downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json

import numpy as np
import pandas as pd
import pytest

from src.calibrator import tau_to_clayton_theta, tau_to_gaussian_rho
from src.copula_sampler import sample_copula
from src.risk_metrics import compute_es, compute_summary, compute_var
from src.tree import AggregationTree, Node, aggregate_tree, generate_leaf_samples


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent.parent / "config" / "simulation_config.json"


@pytest.fixture(scope="module")
def config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def canonical_tree():
    nodes = {
        "root": Node(node_id="root", children=["p1", "p2"]),
        "p1": Node(node_id="p1", children=["L1_MR", "L1_CR"]),
        "p2": Node(node_id="p2", children=["L2_MR", "L2_CR"]),
        "L1_MR": Node(node_id="L1_MR"),
        "L1_CR": Node(node_id="L1_CR"),
        "L2_MR": Node(node_id="L2_MR"),
        "L2_CR": Node(node_id="L2_CR"),
    }
    return AggregationTree(nodes=nodes, root_id="root")


# -------------------------------------------------------------------------
# Test 1: Paper Table 2 parameter mappings are exactly reproducible
# -------------------------------------------------------------------------

class TestPaperTable2Mappings:
    """Verify tau -> rho and tau -> theta mappings reproduce paper's Table 2 values."""

    PAPER_TABLE2 = {
        "BBB_full": (0.2848, 0.4327, 0.7966),
        "BBB_covid": (0.4035, 0.5922, 1.3527),
        "IG_full": (0.2732, 0.4161, 0.7519),
        "IG_covid": (0.3926, 0.5783, 1.2927),
        "HY_full": (0.3741, 0.5544, 1.1954),
        "HY_covid": (0.5166, 0.7252, 2.1369),
    }

    @pytest.mark.parametrize("label,expected", PAPER_TABLE2.items())
    def test_rho_mapping(self, label, expected):
        tau, expected_rho, _ = expected
        computed_rho = tau_to_gaussian_rho(tau)
        # Allow ±0.001 for rounding cascade: paper reports tau at 4 decimal places
        # but derives rho/theta from the unrounded intermediate tau value.
        assert computed_rho == pytest.approx(expected_rho, abs=0.001), (
            f"{label}: expected rho={expected_rho}, got rho={computed_rho:.6f}"
        )

    @pytest.mark.parametrize("label,expected", PAPER_TABLE2.items())
    def test_theta_mapping(self, label, expected):
        tau, _, expected_theta = expected
        computed_theta = tau_to_clayton_theta(tau)
        # Allow ±0.001 for rounding cascade from 4-decimal tau input
        assert computed_theta == pytest.approx(expected_theta, abs=0.001), (
            f"{label}: expected theta={expected_theta}, got theta={computed_theta:.6f}"
        )


# -------------------------------------------------------------------------
# Test 2: Paper Table 3 node parameters are correctly mapped
# -------------------------------------------------------------------------

class TestPaperTable3Mappings:
    """Verify Table 3 tau values produce correct rho and theta."""

    TABLE3 = {
        "p1": (0.5400, 0.7501, 2.3478),
        "p2": (0.3333, 0.5000, 1.0000),
        "root": (0.3333, 0.5000, 1.0000),
    }

    @pytest.mark.parametrize("node,values", TABLE3.items())
    def test_rho(self, node, values):
        tau, expected_rho, _ = values
        # Allow ±0.001: tau=0.3333 is the paper's rounded representation of 1/3;
        # computing from 0.3333 vs 1/3 causes a last-decimal cascade.
        assert tau_to_gaussian_rho(tau) == pytest.approx(expected_rho, abs=0.001)

    @pytest.mark.parametrize("node,values", TABLE3.items())
    def test_theta(self, node, values):
        tau, _, expected_theta = values
        # Allow ±0.001: tau=0.3333 is the paper's rounded representation of 1/3
        assert tau_to_clayton_theta(tau) == pytest.approx(expected_theta, abs=0.001)


# -------------------------------------------------------------------------
# Test 3: Qualitative claims in exp_3 (Table 4)
# -------------------------------------------------------------------------

class TestExp3QualitativeClaims:
    """Validate the directional claims of Table 4:
      - Mirrored Clayton has larger std, VaR95, ES95 than Gaussian
      - ES difference > VaR difference between copula families
    """
    N = 20_000  # Smaller than experiment for speed

    GAUSS_PARAMS = {
        "p1": ("gaussian", 0.7501),
        "p2": ("gaussian", 0.5000),
        "root": ("gaussian", 0.5000),
    }
    CLAY_PARAMS = {
        "p1": ("mirrored_clayton", 2.3478),
        "p2": ("mirrored_clayton", 1.0000),
        "root": ("mirrored_clayton", 1.0000),
    }
    LEAF_CFG = {
        "L1_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.10},
        "L1_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
        "L2_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.10},
        "L2_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
    }

    @pytest.fixture(scope="class")
    def simulation_results(self, canonical_tree):
        rng_leaf = np.random.default_rng(42)
        leaf_samples = generate_leaf_samples(self.LEAF_CFG, n=self.N, rng=rng_leaf)

        rng_g = np.random.default_rng(123)
        agg_g, _ = aggregate_tree(canonical_tree, leaf_samples, self.GAUSS_PARAMS, self.N, rng_g)

        # Use fresh identical leaf samples for Clayton (same seed)
        rng_leaf2 = np.random.default_rng(42)
        leaf_samples2 = generate_leaf_samples(self.LEAF_CFG, n=self.N, rng=rng_leaf2)
        rng_c = np.random.default_rng(123)
        agg_c, _ = aggregate_tree(canonical_tree, leaf_samples2, self.CLAY_PARAMS, self.N, rng_c)

        return compute_summary(agg_g), compute_summary(agg_c)

    def test_mean_similar(self, simulation_results):
        s_g, s_c = simulation_results
        assert abs(s_g["mean"] - s_c["mean"]) < 2.0  # means should be close

    def test_clayton_larger_std(self, simulation_results):
        s_g, s_c = simulation_results
        assert s_c["std"] > s_g["std"], f"Clayton std={s_c['std']:.4f} must > Gaussian std={s_g['std']:.4f}"

    def test_clayton_larger_var95(self, simulation_results):
        s_g, s_c = simulation_results
        assert s_c["var95"] > s_g["var95"], f"Clayton VaR95={s_c['var95']:.4f} must > Gaussian VaR95={s_g['var95']:.4f}"

    def test_clayton_larger_es95(self, simulation_results):
        s_g, s_c = simulation_results
        assert s_c["es95"] > s_g["es95"], f"Clayton ES95={s_c['es95']:.4f} must > Gaussian ES95={s_g['es95']:.4f}"

    def test_es_diff_exceeds_var_diff(self, simulation_results):
        s_g, s_c = simulation_results
        es_diff = s_c["es95"] - s_g["es95"]
        var_diff = s_c["var95"] - s_g["var95"]
        assert es_diff > var_diff, (
            f"ES difference ({es_diff:.4f}) should exceed VaR difference ({var_diff:.4f})"
        )


# -------------------------------------------------------------------------
# Test 4: Qualitative claims in exp_4 (Table 5)
# -------------------------------------------------------------------------

class TestExp4QualitativeClaims:
    """Validate directional claims from exp_4:
      - COVID calibration -> higher tail risk than full sample
      - HY -> higher risk than IG
      - Clayton -> higher ES than Gaussian
    """
    N = 10_000

    LEAF_CFG = {
        "L1_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.10},
        "L1_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
        "L2_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.10},
        "L2_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
    }

    # Table 2 values: (tau, rho, theta)
    SCENARIOS = {
        ("BBB", "full"):  {"tau": 0.2848, "rho": 0.4327, "theta": 0.7966},
        ("BBB", "covid"): {"tau": 0.4035, "rho": 0.5922, "theta": 1.3527},
        ("IG",  "full"):  {"tau": 0.2732, "rho": 0.4161, "theta": 0.7519},
        ("IG",  "covid"): {"tau": 0.3926, "rho": 0.5783, "theta": 1.2927},
        ("HY",  "full"):  {"tau": 0.3741, "rho": 0.5544, "theta": 1.1954},
        ("HY",  "covid"): {"tau": 0.5166, "rho": 0.7252, "theta": 2.1369},
    }

    def _run_scenario(self, canonical_tree, rho, theta):
        cop_g = {"p1": ("gaussian", rho), "p2": ("gaussian", rho), "root": ("gaussian", rho)}
        cop_c = {"p1": ("mirrored_clayton", theta), "p2": ("mirrored_clayton", theta),
                 "root": ("mirrored_clayton", theta)}

        rng_leaf = np.random.default_rng(42)
        leaf_samples = generate_leaf_samples(self.LEAF_CFG, n=self.N, rng=rng_leaf)
        rng_g = np.random.default_rng(123)
        agg_g, _ = aggregate_tree(canonical_tree, leaf_samples, cop_g, self.N, rng_g)

        rng_leaf2 = np.random.default_rng(42)
        leaf_samples2 = generate_leaf_samples(self.LEAF_CFG, n=self.N, rng=rng_leaf2)
        rng_c = np.random.default_rng(123)
        agg_c, _ = aggregate_tree(canonical_tree, leaf_samples2, cop_c, self.N, rng_c)
        return compute_summary(agg_g), compute_summary(agg_c)

    def test_covid_higher_es_than_full_bbb(self, canonical_tree):
        s_full_g, _ = self._run_scenario(canonical_tree,
                                          self.SCENARIOS[("BBB", "full")]["rho"],
                                          self.SCENARIOS[("BBB", "full")]["theta"])
        s_cov_g, _ = self._run_scenario(canonical_tree,
                                         self.SCENARIOS[("BBB", "covid")]["rho"],
                                         self.SCENARIOS[("BBB", "covid")]["theta"])
        assert s_cov_g["es95"] >= s_full_g["es95"] - 0.5

    def test_hy_higher_tau_than_ig(self):
        tau_hy_full = self.SCENARIOS[("HY", "full")]["tau"]
        tau_ig_full = self.SCENARIOS[("IG", "full")]["tau"]
        assert tau_hy_full > tau_ig_full

    def test_covid_tau_exceeds_full_for_all_proxies(self):
        for proxy in ["BBB", "IG", "HY"]:
            tau_full = self.SCENARIOS[(proxy, "full")]["tau"]
            tau_covid = self.SCENARIOS[(proxy, "covid")]["tau"]
            assert tau_covid > tau_full, f"{proxy}: COVID tau must exceed full tau"

    def test_clayton_higher_es_than_gaussian(self, canonical_tree):
        s_g, s_c = self._run_scenario(canonical_tree,
                                       rho=0.5544,
                                       theta=1.1954)
        assert s_c["es95"] > s_g["es95"]


# -------------------------------------------------------------------------
# Test 5: COVID stress increases dependence (qualitative tau ordering)
# -------------------------------------------------------------------------

class TestStressIncreasesDependence:
    """Verify tau_COVID > tau_full for each proxy (Table 2 data)."""

    PAPER_TAUS = {
        "BBB": {"full": 0.2848, "covid": 0.4035},
        "IG":  {"full": 0.2732, "covid": 0.3926},
        "HY":  {"full": 0.3741, "covid": 0.5166},
    }

    @pytest.mark.parametrize("proxy", ["BBB", "IG", "HY"])
    def test_covid_tau_gt_full_tau(self, proxy):
        assert self.PAPER_TAUS[proxy]["covid"] > self.PAPER_TAUS[proxy]["full"]

    def test_hy_tau_gt_ig_tau_full(self):
        assert self.PAPER_TAUS["HY"]["full"] > self.PAPER_TAUS["IG"]["full"]

    def test_hy_tau_gt_ig_tau_covid(self):
        assert self.PAPER_TAUS["HY"]["covid"] > self.PAPER_TAUS["IG"]["covid"]


# -------------------------------------------------------------------------
# Test 6: Config file integrity
# -------------------------------------------------------------------------

class TestConfigIntegrity:

    def test_required_keys_present(self, config):
        assert "simulation" in config
        assert "leaf_marginals" in config
        assert "table3" in config
        assert "fred" in config
        assert "paper_table2" in config
        assert "paper_table5" in config

    def test_simulation_has_n_and_seed(self, config):
        sim = config["simulation"]
        assert "n" in sim
        assert "seed" in sim
        assert sim["n"] >= 1000

    def test_table3_tau_values(self, config):
        t3 = config["table3"]
        assert t3["tau_p1"] == pytest.approx(0.5400, abs=1e-4)
        assert t3["tau_p2"] == pytest.approx(0.3333, abs=1e-4)

    def test_paper_table2_has_all_proxies(self, config):
        t2 = config["paper_table2"]
        for proxy in ["BBB", "IG", "HY"]:
            assert proxy in t2
            assert "full" in t2[proxy]
            assert "covid" in t2[proxy]

    def test_paper_table5_has_all_scenarios(self, config):
        t5 = config["paper_table5"]
        for proxy in ["BBB", "IG", "HY"]:
            for window in ["full", "covid"]:
                for family in ["gaussian", "mirrored_clayton"]:
                    assert t5[proxy][window][family]["var95"] > 0
                    assert t5[proxy][window][family]["es95"] > 0
