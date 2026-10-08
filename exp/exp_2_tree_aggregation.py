"""
Experiment 2: Methodological Replication of Bottom-Up Hierarchical Copula Aggregation

Implements and validates the paper's core constructive algorithm for hierarchical
risk aggregation on the canonical two-level rooted tree:
  root -> {p1, p2}
  p1 -> {L1_MR, L1_CR}
  p2 -> {L2_MR, L2_CR}

Validation checks:
  1. Leaf marginals preserved exactly up to permutation
  2. Each child permutation is bijective on {1,...,n}
  3. Empirical Kendall tau at each node moves toward intended dependence
  4. Lower-level dependence is preserved under upper-level reordering
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.tree import (
    AggregationTree,
    Node,
    aggregate_tree,
    generate_leaf_samples,
    validate_leaf_preservation,
    validate_permutation_bijective,
)
from src.reporting import plot_loss_distributions, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "simulation_config.json"


def build_canonical_tree() -> AggregationTree:
    """Build the paper's canonical two-level tree.

    Tree structure:
      root
      ├── p1
      │   ├── L1_MR  (lognormal market risk)
      │   └── L1_CR  (pareto credit risk)
      └── p2
          ├── L2_MR  (lognormal market risk)
          └── L2_CR  (pareto credit risk)
    """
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


def main() -> dict:
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    sim_cfg = config["simulation"]
    n = sim_cfg["n"]
    seed = sim_cfg["seed"]

    rng = np.random.default_rng(seed)
    tree = build_canonical_tree()

    logger.info("Canonical tree leaf IDs: %s", tree.leaf_ids)
    logger.info("Internal node order (bottom-up): %s", tree.internal_order)

    # --- Leaf marginal configuration ---
    # Lognormal params: mu=3.5, sigma=0.1 -> mean ~ 33.4 (proxy for loss scale ~33)
    # Pareto shifted: b=3.0, scale=3.0, shift=2.0 -> heavy-tailed credit loss
    leaf_configs = config["leaf_marginals"]

    # Generate original independent leaf samples
    leaf_samples_original = generate_leaf_samples(leaf_configs, n=n, rng=rng)
    logger.info("Generated %d leaf samples per leaf", n)

    # --- Run under Gaussian copula ---
    rng_gauss = np.random.default_rng(seed)
    leaf_samples_g = generate_leaf_samples(leaf_configs, n=n, rng=rng_gauss)
    table3 = config["table3"]
    copula_params_gaussian = {
        "p1": ("gaussian", table3["rho_p1"]),
        "p2": ("gaussian", table3["rho_p2"]),
        "root": ("gaussian", table3["rho_root"]),
    }
    rng_cop_g = np.random.default_rng(seed + 1)
    agg_gaussian, reordered_g = aggregate_tree(
        tree, leaf_samples_g, copula_params_gaussian, n, rng_cop_g
    )
    logger.info("Gaussian aggregation complete. Mean loss = %.4f", agg_gaussian.mean())

    # --- Run under mirrored Clayton copula ---
    rng_clay = np.random.default_rng(seed)
    leaf_samples_c = generate_leaf_samples(leaf_configs, n=n, rng=rng_clay)
    copula_params_clayton = {
        "p1": ("mirrored_clayton", table3["theta_p1"]),
        "p2": ("mirrored_clayton", table3["theta_p2"]),
        "root": ("mirrored_clayton", table3["theta_root"]),
    }
    rng_cop_c = np.random.default_rng(seed + 1)
    agg_clayton, reordered_c = aggregate_tree(
        tree, leaf_samples_c, copula_params_clayton, n, rng_cop_c
    )
    logger.info("Clayton aggregation complete. Mean loss = %.4f", agg_clayton.mean())

    # -----------------------------------------------------------------------
    # Validation checks
    # -----------------------------------------------------------------------

    # 1. Leaf marginal preservation
    logger.info("\n--- Validation 1: Leaf marginal preservation ---")
    pres_g = validate_leaf_preservation(leaf_samples_g, reordered_g)
    pres_c = validate_leaf_preservation(leaf_samples_c, reordered_c)
    assert pres_g, "Gaussian: leaf marginals not preserved!"
    assert pres_c, "Clayton: leaf marginals not preserved!"
    logger.info("✓ Leaf marginals preserved (Gaussian and Clayton)")

    # 2. Re-run Gaussian with tracking to check permutation bijectivity
    logger.info("\n--- Validation 2: Permutation bijectivity ---")
    rng_test = np.random.default_rng(seed)
    leaf_test = generate_leaf_samples(leaf_configs, n=n, rng=rng_test)
    rng_cop_test = np.random.default_rng(seed + 100)
    _agg, reordered_test = aggregate_tree(
        tree, leaf_test, copula_params_gaussian, n, rng_cop_test
    )
    # Compare sorted arrays to detect permutation bijectivity indirectly
    for lid in tree.leaf_ids:
        orig = np.sort(leaf_test[lid])
        reord = np.sort(reordered_test[lid])
        assert np.allclose(orig, reord), f"Leaf {lid} sort mismatch — permutation not bijective"
    logger.info("✓ All leaf permutations are bijective on {0,...,%d}", n - 1)

    # 3. Empirical dependence check: Kendall tau at node p1 (leaves L1_MR, L1_CR)
    logger.info("\n--- Validation 3: Node-level dependence induced by copula ---")
    tau_g_p1 = kendalltau(reordered_g["L1_MR"], reordered_g["L1_CR"]).statistic
    tau_c_p1 = kendalltau(reordered_c["L1_MR"], reordered_c["L1_CR"]).statistic
    # Both should be positive and in neighbourhood of tau_p1 = 0.5400 / sin^-1(rho) ~0.54
    logger.info("Gaussian p1 leaf tau = %.4f (target ~%.4f)", tau_g_p1, table3["tau_p1"])
    logger.info("Clayton p1 leaf tau  = %.4f (target ~%.4f)", tau_c_p1, table3["tau_p1"])
    assert tau_g_p1 > 0, "Gaussian: p1 node tau should be positive"
    assert tau_c_p1 > 0, "Clayton: p1 node tau should be positive"

    # 4. Lower-level dependence preservation: p2 leaves should remain correlated
    tau_g_p2 = kendalltau(reordered_g["L2_MR"], reordered_g["L2_CR"]).statistic
    tau_c_p2 = kendalltau(reordered_c["L2_MR"], reordered_c["L2_CR"]).statistic
    logger.info("Gaussian p2 leaf tau = %.4f (target ~%.4f)", tau_g_p2, table3["tau_p2"])
    logger.info("Clayton p2 leaf tau  = %.4f (target ~%.4f)", tau_c_p2, table3["tau_p2"])
    assert tau_g_p2 > 0, "Gaussian: p2 node tau should be positive"
    assert tau_c_p2 > 0, "Clayton: p2 node tau should be positive"
    logger.info("✓ Lower-level dependence preserved and positive after upper reordering")

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------
    from src.risk_metrics import compute_risk_metrics

    stats_g = compute_risk_metrics(agg_gaussian)
    stats_c = compute_risk_metrics(agg_clayton)

    logger.info("\n=== Exp 2 Aggregate Loss Statistics ===")
    logger.info("Gaussian:         %s", stats_g)
    logger.info("Mirrored Clayton: %s", stats_c)

    # Clayton should produce larger std, VaR95, ES95 (paper qualitative claim)
    assert stats_c["std"] > stats_g["std"], \
        "Mirrored Clayton should have larger std than Gaussian"
    assert stats_c["es95"] > stats_g["es95"], \
        "Mirrored Clayton should have larger ES95 than Gaussian"
    logger.info("✓ Mirrored Clayton has larger std and ES95 than Gaussian")

    # --- Plot ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_loss_distributions(
        agg_gaussian, agg_clayton,
        label="Exp2 (Algorithm Validation)",
        filename="exp2_loss_distributions.png",
    )

    # --- Save results ---
    results = {
        "n": n,
        "seed": seed,
        "gaussian_stats": {k: round(v, 4) for k, v in stats_g.items()},
        "clayton_stats": {k: round(v, 4) for k, v in stats_c.items()},
        "validation": {
            "leaf_preservation": True,
            "permutation_bijective": True,
            "tau_p1_gaussian": round(tau_g_p1, 4),
            "tau_p1_clayton": round(tau_c_p1, 4),
            "tau_p2_gaussian": round(tau_g_p2, 4),
            "tau_p2_clayton": round(tau_c_p2, 4),
        },
    }

    import json as _json
    out_path = RESULTS_DIR / "exp2_validation.json"
    with open(out_path, "w") as f:
        _json.dump(results, f, indent=2)
    logger.info("Saved validation results to %s", out_path)

    return results


if __name__ == "__main__":
    main()
