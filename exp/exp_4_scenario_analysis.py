"""
Experiment 4: Risk-Measure Comparison Under Empirically Calibrated Hierarchical Copulas

Uses empirically calibrated dependence parameters from FRED data (exp_1) to drive
the hierarchical two-level simulation model (exp_2/3) and compare aggregate tail
risk measures across copula families, calibration windows, and credit proxies.

Paper Table 5 targets (VaR95 / ES95):
  BBB Gaussian Full:    41.0407 / 44.1091
  BBB Gaussian COVID:   41.3350 / 44.6173
  BBB Clayton Full:     41.6532 / 46.0990
  BBB Clayton COVID:    42.1060 / 46.6626
  IG  Gaussian Full:    40.9427 / 44.3582
  IG  Gaussian COVID:   41.4503 / 44.7726
  IG  Clayton Full:     41.2999 / 45.4799
  IG  Clayton COVID:    41.9913 / 46.5444
  HY  Gaussian Full:    41.3466 / 44.5190
  HY  Gaussian COVID:   41.7954 / 45.2575
  HY  Clayton Full:     41.8431 / 45.5463
  HY  Clayton COVID:    42.3191 / 47.1069

Qualitative success criteria (if exact match not achievable due to undisclosed marginals):
  - COVID > Full dependence for each proxy and copula family
  - HY > IG > BBB risk ordering
  - Mirrored Clayton > Gaussian in ES95 for all scenarios
  - ES95 difference (Clayton-Gaussian) > VaR95 difference
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.tree import AggregationTree, Node, aggregate_tree, generate_leaf_samples
from src.risk_metrics import compute_risk_metrics
from src.calibrator import tau_to_gaussian_rho, tau_to_clayton_theta
from src.reporting import (
    plot_loss_distributions,
    plot_scenario_heatmap,
    plot_es_vs_var_lift,
    save_table_csv,
    RESULTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "simulation_config.json"


def build_canonical_tree() -> AggregationTree:
    """Build the two-level aggregation tree (identical to exp_2 and exp_3)."""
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


def run_scenario(
    proxy: str,
    window: str,
    tau: float,
    copula_family: str,
    leaf_configs: dict,
    n: int,
    seed: int,
    tree: AggregationTree,
) -> dict:
    """Run one calibration scenario and return risk metrics.

    The same tau-derived parameter is applied to all three internal nodes
    (p1, p2, root) within a run, consistent with the paper's most faithful
    text-based interpretation: apply scenario-specific dependence strength
    consistently across all nodes.

    Parameters
    ----------
    proxy : str
        Credit proxy label ('BBB', 'IG', 'HY').
    window : str
        Calibration window ('full' or 'covid').
    tau : float
        Kendall's tau for this scenario.
    copula_family : str
        'gaussian' or 'mirrored_clayton'.
    leaf_configs : dict
        Leaf marginal specifications.
    n : int
        Simulation size.
    seed : int
        Random seed.
    tree : AggregationTree
        Aggregation tree.

    Returns
    -------
    dict
        Scenario metadata and risk metrics.
    """
    # Map tau to copula parameter
    if copula_family == "gaussian":
        param = tau_to_gaussian_rho(tau)
    elif copula_family == "mirrored_clayton":
        param = tau_to_clayton_theta(tau)
    else:
        raise ValueError(f"Unknown family: {copula_family}")

    # Apply same parameter to all three internal nodes
    copula_params = {
        "p1": (copula_family, param),
        "p2": (copula_family, param),
        "root": (copula_family, param),
    }

    # Generate leaves with fixed seed across all scenarios to isolate dependence
    rng_leaf = np.random.default_rng(seed)
    leaf_samples = generate_leaf_samples(leaf_configs, n=n, rng=rng_leaf)

    rng_cop = np.random.default_rng(seed + 1)
    agg_losses, _ = aggregate_tree(tree, leaf_samples, copula_params, n, rng_cop)

    metrics = compute_risk_metrics(agg_losses)

    return {
        "proxy": proxy,
        "window": window,
        "copula_family": copula_family,
        "tau": round(tau, 4),
        "param": round(param, 4),
        "mean": round(metrics["mean"], 4),
        "std": round(metrics["std"], 4),
        "var95": round(metrics["var95"], 4),
        "es95": round(metrics["es95"], 4),
        "_losses": agg_losses,
    }


def main() -> pd.DataFrame:
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    sim_cfg = config["simulation"]
    n = sim_cfg["n"]
    seed = sim_cfg["seed"]
    leaf_configs = config["leaf_marginals"]
    paper_table2 = config["paper_table2"]
    paper_table5 = config["paper_table5"]

    # Load calibrated tau values from exp_1 output if available; otherwise use paper targets
    calib_csv = RESULTS_DIR / "calibration_table.csv"
    if calib_csv.exists():
        calib_df = pd.read_csv(calib_csv)
        logger.info("Loaded calibration results from %s", calib_csv)
        tau_map = {}
        for _, row in calib_df.iterrows():
            tau_map[(row["proxy"], row["window"])] = row["tau"]
    else:
        logger.warning("Calibration results not found; using paper Table 2 tau targets.")
        tau_map = {}
        for proxy, windows in paper_table2.items():
            for window, vals in windows.items():
                tau_map[(proxy, window)] = vals["tau"]

    tree = build_canonical_tree()
    copula_families = ["gaussian", "mirrored_clayton"]

    all_rows = []
    loss_store = {}

    for proxy in ["BBB", "IG", "HY"]:
        for window in ["full", "covid"]:
            tau = tau_map.get((proxy, window))
            if tau is None:
                logger.warning("No tau found for (%s, %s), skipping.", proxy, window)
                continue

            for copula_family in copula_families:
                logger.info(
                    "Scenario: proxy=%s, window=%s, family=%s, tau=%.4f",
                    proxy, window, copula_family, tau,
                )
                result = run_scenario(
                    proxy, window, tau, copula_family, leaf_configs, n, seed, tree
                )
                losses = result.pop("_losses")
                loss_store[(proxy, window, copula_family)] = losses
                all_rows.append(result)

    scenario_df = pd.DataFrame(all_rows)

    # --- Comparison to paper Table 5 ---
    logger.info("\n=== Comparison to Paper Table 5 ===")
    comp_rows = []
    for _, row in scenario_df.iterrows():
        proxy = row["proxy"]
        window = row["window"]
        family = row["copula_family"]
        target = paper_table5.get(proxy, {}).get(window, {}).get(family, {})
        comp_rows.append({
            **row.to_dict(),
            "target_var95": target.get("var95", np.nan),
            "target_es95": target.get("es95", np.nan),
            "diff_var95": round(row["var95"] - target.get("var95", np.nan), 4),
            "diff_es95": round(row["es95"] - target.get("es95", np.nan), 4),
        })
    comp_df = pd.DataFrame(comp_rows)

    display_cols = ["proxy", "window", "copula_family", "var95", "es95",
                    "target_var95", "target_es95", "diff_var95", "diff_es95"]
    logger.info("\n%s", comp_df[display_cols].to_string(index=False))

    # --- Qualitative checks ---
    logger.info("\n=== Qualitative Ordering Checks ===")

    # 1. COVID > Full for each proxy and copula family
    for proxy in ["BBB", "IG", "HY"]:
        for family in copula_families:
            sub = scenario_df[(scenario_df.proxy == proxy) & (scenario_df.copula_family == family)]
            es_full = sub[sub.window == "full"]["es95"].values
            es_covid = sub[sub.window == "covid"]["es95"].values
            if len(es_full) > 0 and len(es_covid) > 0:
                check = es_covid[0] > es_full[0]
                logger.info(
                    "  %s %s: ES_covid=%.4f > ES_full=%.4f  %s",
                    proxy, family, es_covid[0], es_full[0], "✓" if check else "✗",
                )

    # 2. HY > IG in ES95 (full sample, each copula family)
    for family in copula_families:
        sub = scenario_df[(scenario_df.window == "full") & (scenario_df.copula_family == family)]
        es_hy = sub[sub.proxy == "HY"]["es95"].values
        es_ig = sub[sub.proxy == "IG"]["es95"].values
        if len(es_hy) > 0 and len(es_ig) > 0:
            check = es_hy[0] >= es_ig[0]
            logger.info(
                "  HY ES (%.4f) >= IG ES (%.4f) full/%s  %s",
                es_hy[0], es_ig[0], family, "✓" if check else "✗",
            )

    # 3. Mirrored Clayton > Gaussian in ES95 for all scenarios
    for proxy in ["BBB", "IG", "HY"]:
        for window in ["full", "covid"]:
            sub = scenario_df[(scenario_df.proxy == proxy) & (scenario_df.window == window)]
            es_g = sub[sub.copula_family == "gaussian"]["es95"].values
            es_c = sub[sub.copula_family == "mirrored_clayton"]["es95"].values
            if len(es_g) > 0 and len(es_c) > 0:
                check = es_c[0] > es_g[0]
                logger.info(
                    "  %s/%s: ES_Clayton=%.4f > ES_Gaussian=%.4f  %s",
                    proxy, window, es_c[0], es_g[0], "✓" if check else "✗",
                )

    # 4. ES difference > VaR difference (Clayton-Gaussian) per scenario
    logger.info("\n  ES lift vs VaR lift (Clayton minus Gaussian):")
    for proxy in ["BBB", "IG", "HY"]:
        for window in ["full", "covid"]:
            sub = scenario_df[(scenario_df.proxy == proxy) & (scenario_df.window == window)]
            row_g = sub[sub.copula_family == "gaussian"]
            row_c = sub[sub.copula_family == "mirrored_clayton"]
            if len(row_g) > 0 and len(row_c) > 0:
                es_lift = row_c["es95"].values[0] - row_g["es95"].values[0]
                var_lift = row_c["var95"].values[0] - row_g["var95"].values[0]
                check = es_lift > var_lift
                logger.info(
                    "  %s/%s: ES_lift=%.4f, VaR_lift=%.4f  %s",
                    proxy, window, es_lift, var_lift, "✓" if check else "✗",
                )

    # --- Save outputs ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_table_csv(scenario_df, "exp4_scenario_results.csv")
    save_table_csv(comp_df, "exp4_comparison_table5.csv")

    # --- Plots ---
    # Sample plot: BBB full — Gaussian vs Clayton loss distributions
    for proxy in ["BBB", "HY"]:
        losses_g = loss_store.get((proxy, "full", "gaussian"))
        losses_c = loss_store.get((proxy, "full", "mirrored_clayton"))
        if losses_g is not None and losses_c is not None:
            plot_loss_distributions(
                losses_g, losses_c,
                label=f"Exp4 {proxy} Full",
                filename=f"exp4_loss_dist_{proxy}_full.png",
            )

    # Heatmap of ES95
    plot_scenario_heatmap(scenario_df, metric="es95", filename="exp4_es95_heatmap.png")
    plot_scenario_heatmap(scenario_df, metric="var95", filename="exp4_var95_heatmap.png")

    # ES vs VaR lift scatter
    plot_es_vs_var_lift(scenario_df, filename="exp4_es_vs_var_lift.png")

    logger.info("\nExp4 scenario table saved to results/exp4_scenario_results.csv")
    return scenario_df


if __name__ == "__main__":
    main()
