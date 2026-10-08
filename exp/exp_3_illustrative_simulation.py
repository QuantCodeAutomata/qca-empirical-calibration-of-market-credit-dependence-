"""
Experiment 3: Illustrative Two-Level Simulation Comparing Gaussian and Mirrored Clayton

Uses fixed Table 3 dependence inputs (tau_p1=0.54, tau_p2=0.3333, tau_root=0.3333)
to compare aggregate loss statistics under Gaussian vs mirrored Clayton hierarchical
copulas on the canonical two-level tree.

Paper Table 4 targets:
  Gaussian:        mean=36.2453, std=2.9314, VaR95=41.3056, ES95=44.2413
  Mirrored Clayton: mean=36.2525, std=3.2129, VaR95=42.0276, ES95=45.9763

Note: Exact replication requires the paper's undisclosed marginal parameters and
random seed. This experiment uses documented proxy parameters and checks qualitative
ordering: Clayton > Gaussian in std, VaR95, ES95, with ES difference > VaR difference.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.tree import (
    AggregationTree,
    Node,
    aggregate_tree,
    generate_leaf_samples,
    validate_leaf_preservation,
)
from src.risk_metrics import compute_risk_metrics
from src.calibrator import tau_to_gaussian_rho, tau_to_clayton_theta
from src.reporting import plot_loss_distributions, save_table_csv, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "simulation_config.json"


def build_canonical_tree() -> AggregationTree:
    """Build the paper's two-level aggregation tree (same as exp_2)."""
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


def run_simulation(
    copula_family: str,
    copula_params_dict: dict,
    leaf_configs: dict,
    n: int,
    seed: int,
    tree: AggregationTree,
) -> dict:
    """Run one simulation configuration and return risk metrics.

    Parameters
    ----------
    copula_family : str
        'gaussian' or 'mirrored_clayton'.
    copula_params_dict : dict
        Mapping node_id -> copula parameter (rho or theta).
    leaf_configs : dict
        Leaf marginal specifications.
    n : int
        Simulation size.
    seed : int
        Random seed for leaf generation.
    tree : AggregationTree
        Aggregation tree.

    Returns
    -------
    dict
        Risk metrics and replication metadata.
    """
    rng_leaf = np.random.default_rng(seed)
    leaf_samples = generate_leaf_samples(leaf_configs, n=n, rng=rng_leaf)

    copula_params = {
        nid: (copula_family, param)
        for nid, param in copula_params_dict.items()
    }

    rng_cop = np.random.default_rng(seed + 1)
    agg_losses, reordered = aggregate_tree(
        tree, leaf_samples, copula_params, n, rng_cop
    )

    # Validate marginal preservation
    pres = validate_leaf_preservation(leaf_samples, reordered)
    assert pres, f"{copula_family}: leaf marginals not preserved!"

    metrics = compute_risk_metrics(agg_losses)
    return {
        "copula_family": copula_family,
        "n": n,
        "seed": seed,
        **{k: round(v, 4) for k, v in metrics.items()},
        "marginals_preserved": pres,
        "_losses": agg_losses,
    }


def main() -> pd.DataFrame:
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    sim_cfg = config["simulation"]
    n = sim_cfg["n"]
    seed = sim_cfg["seed"]
    leaf_configs = config["leaf_marginals"]
    table3 = config["table3"]
    paper_table4 = config["paper_table4"]

    # --- Verify Table 3 parameter mappings (paper methodology step 2-4) ---
    logger.info("=== Table 3 Copula Parameter Verification ===")
    tau_values = {
        "p1": table3["tau_p1"],
        "p2": table3["tau_p2"],
        "root": table3["tau_root"],
    }

    gaussian_params = {}
    clayton_params = {}
    for node_id, tau in tau_values.items():
        rho = tau_to_gaussian_rho(tau)
        theta = tau_to_clayton_theta(tau)
        gaussian_params[node_id] = rho
        clayton_params[node_id] = theta
        logger.info(
            "  %s: tau=%.4f -> rho_Gaussian=%.4f, theta_Clayton=%.4f",
            node_id, tau, rho, theta,
        )

    # Paper target checks (Table 3)
    assert abs(gaussian_params["p1"] - table3["rho_p1"]) < 5e-4, \
        f"rho_p1 mismatch: {gaussian_params['p1']:.4f} vs {table3['rho_p1']:.4f}"
    assert abs(gaussian_params["p2"] - table3["rho_p2"]) < 5e-4, \
        f"rho_p2 mismatch: {gaussian_params['p2']:.4f} vs {table3['rho_p2']:.4f}"
    assert abs(clayton_params["p1"] - table3["theta_p1"]) < 5e-3, \
        f"theta_p1 mismatch: {clayton_params['p1']:.4f} vs {table3['theta_p1']:.4f}"
    logger.info("✓ All Table 3 parameter mappings verified")

    tree = build_canonical_tree()

    # --- Run Gaussian simulation ---
    logger.info("\n=== Running Gaussian copula simulation (n=%d, seed=%d) ===", n, seed)
    result_g = run_simulation(
        "gaussian", gaussian_params, leaf_configs, n, seed, tree
    )
    losses_g = result_g.pop("_losses")
    logger.info("Gaussian results: %s", {k: v for k, v in result_g.items() if k != "marginals_preserved"})

    # --- Run mirrored Clayton simulation ---
    logger.info("\n=== Running mirrored Clayton simulation (n=%d, seed=%d) ===", n, seed)
    result_c = run_simulation(
        "mirrored_clayton", clayton_params, leaf_configs, n, seed, tree
    )
    losses_c = result_c.pop("_losses")
    logger.info("Mirrored Clayton results: %s", {k: v for k, v in result_c.items() if k != "marginals_preserved"})

    # --- Compare to paper Table 4 ---
    logger.info("\n=== Comparison to Paper Table 4 ===")
    paper_g = paper_table4["gaussian"]
    paper_c = paper_table4["mirrored_clayton"]

    for metric in ["mean", "std", "var95", "es95"]:
        paper_key = metric.replace("var95", "var95").replace("es95", "es95")
        g_est = result_g[metric]
        g_tgt = paper_g[metric]
        c_est = result_c[metric]
        c_tgt = paper_c[metric]
        logger.info(
            "  %s | Gaussian: est=%.4f, paper=%.4f (diff=%.4f) | Clayton: est=%.4f, paper=%.4f (diff=%.4f)",
            metric, g_est, g_tgt, g_est - g_tgt, c_est, c_tgt, c_est - c_tgt,
        )

    # --- Qualitative validation assertions ---
    assert result_c["std"] > result_g["std"], \
        "Clayton should have larger std than Gaussian"
    assert result_c["var95"] > result_g["var95"], \
        "Clayton should have larger VaR95 than Gaussian"
    assert result_c["es95"] > result_g["es95"], \
        "Clayton should have larger ES95 than Gaussian"
    es_diff = result_c["es95"] - result_g["es95"]
    var_diff = result_c["var95"] - result_g["var95"]
    assert es_diff > var_diff, \
        f"ES95 difference ({es_diff:.4f}) should exceed VaR95 difference ({var_diff:.4f})"
    logger.info("✓ Mirrored Clayton > Gaussian in std, VaR95, ES95")
    logger.info("✓ ES95 difference (%.4f) > VaR95 difference (%.4f)", es_diff, var_diff)

    # --- Build summary table ---
    rows = []
    for result, copula in [(result_g, "gaussian"), (result_c, "mirrored_clayton")]:
        rows.append({
            "copula_family": copula,
            "mean": result["mean"],
            "std": result["std"],
            "var95": result["var95"],
            "es95": result["es95"],
        })
    summary_df = pd.DataFrame(rows)
    logger.info("\n=== Exp 3 Summary Table ===")
    logger.info("\n%s", summary_df.to_string(index=False))

    # --- Save results ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_table_csv(summary_df, "exp3_simulation_stats.csv")

    plot_loss_distributions(
        losses_g, losses_c,
        label="Exp3 (Table 3 Inputs)",
        filename="exp3_loss_distributions.png",
    )

    results_out = {
        "n": n,
        "seed": seed,
        "gaussian": {k: v for k, v in result_g.items() if k != "marginals_preserved"},
        "mirrored_clayton": {k: v for k, v in result_c.items() if k != "marginals_preserved"},
        "qualitative_checks": {
            "clayton_std_gt_gaussian": bool(result_c["std"] > result_g["std"]),
            "clayton_var95_gt_gaussian": bool(result_c["var95"] > result_g["var95"]),
            "clayton_es95_gt_gaussian": bool(result_c["es95"] > result_g["es95"]),
            "es_diff_gt_var_diff": bool(es_diff > var_diff),
        },
    }

    out_path = RESULTS_DIR / "exp3_results.json"
    with open(out_path, "w") as f:
        json.dump(results_out, f, indent=2)
    logger.info("Saved exp3 results to %s", out_path)

    return summary_df


if __name__ == "__main__":
    main()
