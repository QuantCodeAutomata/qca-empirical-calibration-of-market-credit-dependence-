"""
Tests for src.tree:
  - Leaf marginal preservation (reordered = permutation of original)
  - Permutation bijectivity
  - Subtree-consistent reordering (all leaves in child get same permutation)
  - Aggregate = sum of all leaf values
  - Algorithm handles both Gaussian and mirrored Clayton
  - Edge cases: single leaf, two leaves, minimum n
  - Rank boundary conditions (U=0 and U=1 guard)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from scipy.stats import kendalltau

from src.tree import (
    AggregationTree,
    Node,
    _rank_from_uniform,
    aggregate_tree,
    generate_leaf_samples,
    validate_leaf_preservation,
    validate_permutation_bijective,
)


# ---------------------------------------------------------------------------
# Helper: build canonical two-level tree
# ---------------------------------------------------------------------------

def make_canonical_tree() -> AggregationTree:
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


LEAF_CONFIGS = {
    "L1_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.1},
    "L1_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
    "L2_MR": {"family": "lognormal", "mu": 3.5, "sigma": 0.1},
    "L2_CR": {"family": "pareto_shifted", "b": 3.0, "scale": 3.0, "shift": 2.0},
}

COPULA_PARAMS_GAUSS = {
    "p1": ("gaussian", 0.75),
    "p2": ("gaussian", 0.50),
    "root": ("gaussian", 0.50),
}

COPULA_PARAMS_CLAY = {
    "p1": ("mirrored_clayton", 2.0),
    "p2": ("mirrored_clayton", 1.0),
    "root": ("mirrored_clayton", 1.0),
}


# ---------------------------------------------------------------------------
# _rank_from_uniform
# ---------------------------------------------------------------------------

class TestRankFromUniform:

    def test_zero_u_gives_index_zero(self):
        u = np.array([0.0])
        idx = _rank_from_uniform(u, 10)
        assert idx[0] == 0  # ceil(10*0) = 0, clipped to 1, then 0-based = 0

    def test_one_u_gives_last_index(self):
        u = np.array([1.0])
        idx = _rank_from_uniform(u, 10)
        assert idx[0] == 9  # clipped to n=10, 0-based = 9

    def test_small_u_gives_index_zero(self):
        u = np.array([0.05])
        idx = _rank_from_uniform(u, 10)
        assert idx[0] == 0  # ceil(0.5) = 1, 0-based = 0

    def test_output_range(self):
        rng = np.random.default_rng(0)
        u = rng.uniform(0, 1, size=1000)
        idx = _rank_from_uniform(u, 100)
        assert idx.min() == 0
        assert idx.max() == 99

    def test_output_dtype_int(self):
        u = np.array([0.3, 0.7])
        idx = _rank_from_uniform(u, 10)
        assert idx.dtype == np.int64


# ---------------------------------------------------------------------------
# validate_leaf_preservation
# ---------------------------------------------------------------------------

class TestValidateLeafPreservation:

    def test_permuted_is_preserved(self):
        rng = np.random.default_rng(0)
        orig = {"L": rng.normal(size=100)}
        perm = np.random.permutation(100)
        reord = {"L": orig["L"][perm]}
        assert validate_leaf_preservation(orig, reord) is True

    def test_different_array_fails(self):
        orig = {"L": np.array([1.0, 2.0, 3.0])}
        reord = {"L": np.array([1.0, 2.0, 4.0])}
        assert validate_leaf_preservation(orig, reord) is False


# ---------------------------------------------------------------------------
# validate_permutation_bijective
# ---------------------------------------------------------------------------

class TestValidatePermutationBijective:

    def test_valid_permutation(self):
        perm = np.array([2, 0, 1, 3])
        assert validate_permutation_bijective(perm, 4) is True

    def test_identity_permutation(self):
        perm = np.arange(5)
        assert validate_permutation_bijective(perm, 5) is True

    def test_repeated_index_fails(self):
        perm = np.array([0, 0, 2, 3])
        assert validate_permutation_bijective(perm, 4) is False

    def test_wrong_length_fails(self):
        perm = np.array([0, 1, 2])
        assert validate_permutation_bijective(perm, 4) is False


# ---------------------------------------------------------------------------
# generate_leaf_samples
# ---------------------------------------------------------------------------

class TestGenerateLeafSamples:

    def test_output_shapes(self):
        rng = np.random.default_rng(0)
        samples = generate_leaf_samples(LEAF_CONFIGS, n=500, rng=rng)
        assert all(v.shape == (500,) for v in samples.values())
        assert set(samples.keys()) == set(LEAF_CONFIGS.keys())

    def test_lognormal_positive(self):
        rng = np.random.default_rng(1)
        samples = generate_leaf_samples({"L": {"family": "lognormal", "mu": 0.0, "sigma": 1.0}}, n=1000, rng=rng)
        assert (samples["L"] > 0).all()

    def test_pareto_above_shift(self):
        rng = np.random.default_rng(2)
        cfg = {"L": {"family": "pareto_shifted", "b": 3.0, "scale": 1.0, "shift": 5.0}}
        samples = generate_leaf_samples(cfg, n=1000, rng=rng)
        assert (samples["L"] >= 5.0).all()

    def test_unknown_family_raises(self):
        rng = np.random.default_rng(3)
        cfg = {"L": {"family": "uniform"}}
        with pytest.raises(ValueError):
            generate_leaf_samples(cfg, n=10, rng=rng)

    def test_dtype_float64(self):
        rng = np.random.default_rng(4)
        samples = generate_leaf_samples(LEAF_CONFIGS, n=100, rng=rng)
        for v in samples.values():
            assert v.dtype == np.float64


# ---------------------------------------------------------------------------
# aggregate_tree: core algorithm
# ---------------------------------------------------------------------------

class TestAggregateTree:
    N = 5_000  # Use smaller n for speed in unit tests

    def _run_gaussian(self, seed=42):
        tree = make_canonical_tree()
        rng_leaf = np.random.default_rng(seed)
        leaf_samples = generate_leaf_samples(LEAF_CONFIGS, n=self.N, rng=rng_leaf)
        rng_cop = np.random.default_rng(seed + 1)
        agg, reordered = aggregate_tree(tree, leaf_samples, COPULA_PARAMS_GAUSS, self.N, rng_cop)
        return agg, leaf_samples, reordered

    def _run_clayton(self, seed=42):
        tree = make_canonical_tree()
        rng_leaf = np.random.default_rng(seed)
        leaf_samples = generate_leaf_samples(LEAF_CONFIGS, n=self.N, rng=rng_leaf)
        rng_cop = np.random.default_rng(seed + 1)
        agg, reordered = aggregate_tree(tree, leaf_samples, COPULA_PARAMS_CLAY, self.N, rng_cop)
        return agg, leaf_samples, reordered

    def test_leaf_marginals_preserved_gaussian(self):
        _, orig, reordered = self._run_gaussian()
        assert validate_leaf_preservation(orig, reordered)

    def test_leaf_marginals_preserved_clayton(self):
        _, orig, reordered = self._run_clayton()
        assert validate_leaf_preservation(orig, reordered)

    def test_aggregate_equals_sum_of_reordered_leaves(self):
        tree = make_canonical_tree()
        rng = np.random.default_rng(99)
        leaf_samples = generate_leaf_samples(LEAF_CONFIGS, n=self.N, rng=rng)
        rng_cop = np.random.default_rng(100)
        agg, reordered = aggregate_tree(tree, leaf_samples, COPULA_PARAMS_GAUSS, self.N, rng_cop)
        manual_sum = sum(reordered[lid] for lid in tree.leaf_ids)
        np.testing.assert_allclose(agg, manual_sum, rtol=1e-12)

    def test_aggregate_shape(self):
        agg, _, _ = self._run_gaussian()
        assert agg.shape == (self.N,)

    def test_aggregate_dtype_float64(self):
        agg, _, _ = self._run_gaussian()
        assert agg.dtype == np.float64

    def test_subtree_consistent_reordering(self):
        """Leaves in the same subtree at a node should receive the same permutation.

        After bottom-up aggregation, for node p1 (leaves L1_MR, L1_CR):
          rank_sum(sorted(L1_MR + L1_CR)) should match the copula-induced order.
        Verify by checking both leaves in p1 still sum to the same ordering
        as the child aggregate at p1 level.

        As a proxy test: the pair (L1_MR, L1_CR) should be correlated,
        and the pair (L1_MR, L2_MR) should reflect only the root-level copula.
        """
        _, _, reordered = self._run_gaussian(seed=77)
        tau_within_p1 = kendalltau(reordered["L1_MR"], reordered["L1_CR"]).statistic
        tau_across = kendalltau(reordered["L1_MR"], reordered["L2_MR"]).statistic
        # Both should be positive (from Gaussian copula at respective nodes)
        assert tau_within_p1 > 0.0, f"Within-p1 tau should be positive, got {tau_within_p1:.4f}"
        assert tau_across > 0.0, f"Across-subtree tau should be positive, got {tau_across:.4f}"

    def test_reproducibility_with_fixed_seed(self):
        agg1, _, _ = self._run_gaussian(seed=7)
        agg2, _, _ = self._run_gaussian(seed=7)
        np.testing.assert_array_equal(agg1, agg2)

    def test_mirrored_clayton_larger_es_than_gaussian(self):
        from src.risk_metrics import compute_es
        agg_g, _, _ = self._run_gaussian(seed=55)
        agg_c, _, _ = self._run_clayton(seed=55)
        es_g = compute_es(agg_g)
        es_c = compute_es(agg_c)
        assert es_c > es_g, f"Clayton ES ({es_c:.4f}) should exceed Gaussian ES ({es_g:.4f})"

    def test_n1_edge_case(self):
        """With n=1, aggregate is deterministic (single scenario)."""
        tree = make_canonical_tree()
        rng = np.random.default_rng(0)
        leaf_samples = generate_leaf_samples(LEAF_CONFIGS, n=1, rng=rng)
        rng_cop = np.random.default_rng(1)
        agg, reordered, = aggregate_tree(tree, leaf_samples, COPULA_PARAMS_GAUSS, 1, rng_cop)
        assert agg.shape == (1,)
        assert validate_leaf_preservation(leaf_samples, reordered)

    def test_aggregate_is_always_positive(self):
        """All loss distributions are positive-supported, so aggregate must be positive."""
        agg, _, _ = self._run_gaussian()
        assert (agg > 0).all()


# ---------------------------------------------------------------------------
# AggregationTree structure
# ---------------------------------------------------------------------------

class TestAggregationTree:

    def test_leaf_ids(self):
        tree = make_canonical_tree()
        assert set(tree.leaf_ids) == {"L1_MR", "L1_CR", "L2_MR", "L2_CR"}

    def test_internal_order_children_before_parent(self):
        tree = make_canonical_tree()
        order = tree.internal_order
        idx = {nid: i for i, nid in enumerate(order)}
        # p1 and p2 must appear before root
        assert idx["p1"] < idx["root"]
        assert idx["p2"] < idx["root"]

    def test_descendant_leaves_root_has_all(self):
        tree = make_canonical_tree()
        assert set(tree.descendant_leaves("root")) == {"L1_MR", "L1_CR", "L2_MR", "L2_CR"}

    def test_descendant_leaves_p1(self):
        tree = make_canonical_tree()
        assert set(tree.descendant_leaves("p1")) == {"L1_MR", "L1_CR"}

    def test_leaf_is_leaf(self):
        tree = make_canonical_tree()
        assert tree.nodes["L1_MR"].is_leaf is True
        assert tree.nodes["p1"].is_leaf is False
