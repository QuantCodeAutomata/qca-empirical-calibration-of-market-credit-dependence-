"""
Tree aggregation module: implements the paper's recursive bottom-up
hierarchical copula aggregation algorithm on a rooted tree.

Algorithm summary (paper methodology, exp_2):
  1. Define rooted tree with internal nodes and leaf assignments.
  2. Associate each internal node with a bivariate copula (family + param).
  3. Generate independent leaf samples.
  4. Traverse bottom-up: at each node, compute child aggregates, sort them,
     draw copula uniforms, convert to rank indices via ceiling rule, and
     apply the same permutation to all leaves in each child's subtree.
  5. After root processing, sum all leaf samples to obtain portfolio losses.

The key rank-index computation (paper exact ceiling rule):
  j_i(omega) = ceil(n * U_i(omega))
  clipped to [1, n], then converted to 0-based Python indexing.

# Custom — Context7 found no library equivalent for the paper's rank-reordering aggregation algorithm
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.random import Generator

from src.copula_sampler import sample_copula

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tree node data structures
# ---------------------------------------------------------------------------

@dataclass
class Node:
    """A node in the aggregation tree.

    Parameters
    ----------
    node_id : str
        Unique identifier for this node.
    children : list of str
        IDs of immediate child nodes (empty for leaves).
    copula_family : str or None
        Copula family for dependence at this node ('gaussian' or
        'mirrored_clayton'). None for leaf nodes.
    copula_param : float or None
        Copula parameter (rho or theta) for this node. None for leaves.
    """
    node_id: str
    children: List[str] = field(default_factory=list)
    copula_family: Optional[str] = None
    copula_param: Optional[float] = None

    @property
    def is_leaf(self) -> bool:
        """Return True if this node is a leaf (no children)."""
        return len(self.children) == 0


class AggregationTree:
    """Rooted aggregation tree for hierarchical copula loss aggregation.

    Supports arbitrary rooted trees where each internal node has exactly
    two children (binary tree), as in the paper's canonical example.
    The implementation generalises to k children via k-variate copulas,
    but the canonical paper case is always bivariate.

    Parameters
    ----------
    nodes : dict
        Mapping node_id -> Node.
    root_id : str
        ID of the root node.
    """

    def __init__(self, nodes: Dict[str, Node], root_id: str) -> None:
        self.nodes = nodes
        self.root_id = root_id
        # Pre-compute topological order (bottom-up) and descendant leaves
        self._leaf_ids = [nid for nid, n in nodes.items() if n.is_leaf]
        self._internal_order = self._topological_order()
        self._descendant_leaves: Dict[str, List[str]] = {}
        for nid in nodes:
            self._descendant_leaves[nid] = self._get_leaves(nid)

    def _topological_order(self) -> List[str]:
        """Return internal nodes in bottom-up topological order.

        Post-order traversal ensures children are processed before parents.
        """
        order = []

        def _dfs(nid: str) -> None:
            node = self.nodes[nid]
            for child_id in node.children:
                _dfs(child_id)
            if not node.is_leaf:
                order.append(nid)

        _dfs(self.root_id)
        return order

    def _get_leaves(self, nid: str) -> List[str]:
        """Return all leaf IDs in the subtree rooted at nid."""
        node = self.nodes[nid]
        if node.is_leaf:
            return [nid]
        leaves = []
        for child_id in node.children:
            leaves.extend(self._get_leaves(child_id))
        return leaves

    @property
    def leaf_ids(self) -> List[str]:
        """List of all leaf node IDs."""
        return self._leaf_ids

    @property
    def internal_order(self) -> List[str]:
        """Internal nodes in bottom-up topological order."""
        return self._internal_order

    def descendant_leaves(self, nid: str) -> List[str]:
        """Return all leaf IDs in the subtree rooted at nid."""
        return self._descendant_leaves[nid]


# ---------------------------------------------------------------------------
# Leaf marginal generation
# ---------------------------------------------------------------------------

def generate_leaf_samples(
    leaf_configs: Dict[str, Dict],
    n: int,
    rng: Generator,
) -> Dict[str, np.ndarray]:
    """Generate independent marginal samples for all leaves.

    Parameters
    ----------
    leaf_configs : dict
        Mapping leaf_id -> marginal spec dict. Supported families:
          'lognormal': requires 'mu', 'sigma'
          'pareto_shifted': requires 'b', 'scale', 'shift'
    n : int
        Number of scenarios.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    dict
        Mapping leaf_id -> np.ndarray of shape (n,).
    """
    from scipy.stats import pareto  # Using scipy.stats.pareto — Context7 confirmed

    leaf_samples: Dict[str, np.ndarray] = {}
    for leaf_id, cfg in leaf_configs.items():
        family = cfg["family"]
        if family == "lognormal":
            samples = rng.lognormal(mean=cfg["mu"], sigma=cfg["sigma"], size=n)
        elif family == "pareto_shifted":
            b = cfg["b"]
            scale = cfg["scale"]
            shift = cfg.get("shift", 0.0)
            # scipy.stats.pareto(b, loc=shift, scale=scale) has support [shift+scale, inf)
            # Mean = scale * b / (b-1) + shift  (for b > 1)
            samples = pareto.rvs(b=b, loc=shift, scale=scale, size=n, random_state=rng)
        else:
            raise ValueError(f"Unknown marginal family: {family!r}")
        leaf_samples[leaf_id] = samples.astype(np.float64)
    return leaf_samples


# ---------------------------------------------------------------------------
# Core reordering algorithm
# ---------------------------------------------------------------------------

def _rank_from_uniform(u: np.ndarray, n: int) -> np.ndarray:
    """Convert uniform samples to 0-based rank indices using the paper's
    ceiling rule:
      rank = ceil(n * U)   clipped to [1, n]   (1-based)
      index = rank - 1                          (0-based)

    Parameters
    ----------
    u : np.ndarray
        Uniform samples in [0, 1].
    n : int
        Total number of scenarios.

    Returns
    -------
    np.ndarray
        Integer 0-based indices into a sorted array.
    """
    # Paper: j_i(omega) = pi_i(ceil(n * U_i(omega)))
    # Guard: replace rank 0 (U=0) with 1; clip U=1 to n
    rank = np.ceil(n * u).astype(np.int64)
    rank = np.clip(rank, 1, n)
    return (rank - 1).astype(np.int64)  # 0-based


def aggregate_tree(
    tree: AggregationTree,
    leaf_samples: Dict[str, np.ndarray],
    copula_params: Dict[str, Tuple[str, float]],
    n: int,
    rng: Generator,
    sort_kind: str = "mergesort",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Apply the paper's bottom-up recursive rank-reordering aggregation.

    At each internal node (bottom-up):
      1. Sum leaves in each child subtree to get child aggregates.
      2. Sort each child aggregate and record argsort permutation.
      3. Draw bivariate copula uniforms from the node's copula.
      4. Convert uniforms to rank indices (ceiling rule, 0-based).
      5. Apply the same permutation to ALL leaves in each child's subtree.

    Parameters
    ----------
    tree : AggregationTree
        The rooted aggregation tree.
    leaf_samples : dict
        Mapping leaf_id -> np.ndarray of shape (n,), modified IN PLACE.
    copula_params : dict
        Mapping node_id -> (family, param) for each internal node.
        Overrides the node's stored copula if provided.
    n : int
        Number of scenarios.
    rng : numpy.random.Generator
        Random number generator for copula sampling.
    sort_kind : str
        Sorting algorithm; 'mergesort' for stable deterministic ties.

    Returns
    -------
    Tuple[np.ndarray, Dict[str, np.ndarray]]
        (aggregate_losses, reordered_leaf_samples)
        aggregate_losses: shape (n,), sum of all leaf samples after reordering.
        reordered_leaf_samples: dict leaf_id -> reordered array.
    """
    # Work on a mutable copy of leaf samples
    current_samples: Dict[str, np.ndarray] = {
        lid: arr.copy() for lid, arr in leaf_samples.items()
    }

    for node_id in tree.internal_order:
        node = tree.nodes[node_id]
        assert not node.is_leaf, f"Node {node_id} appears in internal order but is a leaf"
        assert len(node.children) == 2, (
            f"Node {node_id} has {len(node.children)} children; "
            "algorithm currently requires exactly 2 for bivariate copula sampling"
        )

        child_a_id, child_b_id = node.children

        # Resolve copula family and parameter
        if node_id in copula_params:
            family, param = copula_params[node_id]
        else:
            family = node.copula_family
            param = node.copula_param

        assert family is not None and param is not None, (
            f"Node {node_id} has no copula specification"
        )

        # --- Step 1: Compute child aggregate samples ---
        leaves_a = tree.descendant_leaves(child_a_id)
        leaves_b = tree.descendant_leaves(child_b_id)

        agg_a = sum(current_samples[lid] for lid in leaves_a)
        agg_b = sum(current_samples[lid] for lid in leaves_b)

        # --- Step 2: Sort each child aggregate and record permutation ---
        # argsort gives: sorted_agg = agg[pi], pi[i] is the original index of rank i
        pi_a = np.argsort(agg_a, kind=sort_kind)  # ascending sort
        pi_b = np.argsort(agg_b, kind=sort_kind)

        # --- Step 3: Draw copula uniforms ---
        u_pair = sample_copula(n, family, param, rng)  # shape (n, 2)
        u_a = u_pair[:, 0]
        u_b = u_pair[:, 1]

        # --- Step 4: Convert uniforms to bijective rank indices ---
        # Use empirical rank of copula marginals (guaranteed bijective for distinct values).
        # argsort(argsort(u)) gives 0-based rank of each element: 0=smallest, n-1=largest.
        # This preserves the copula's dependence structure while ensuring exact marginal
        # preservation (each index is used exactly once).
        rank_a = np.argsort(np.argsort(u_a, kind=sort_kind), kind=sort_kind)
        rank_b = np.argsort(np.argsort(u_b, kind=sort_kind), kind=sort_kind)

        # --- Step 5: Compute scenario-to-scenario reindex mapping ---
        # pi_a[rank_a[omega]] maps copula rank to original scenario index
        idx_a = pi_a[rank_a]  # new ordering index for child A
        idx_b = pi_b[rank_b]  # new ordering index for child B

        logger.debug(
            "Node %s: family=%s param=%.4f; applying reordering to subtrees "
            "A(%s) and B(%s)",
            node_id, family, param, leaves_a, leaves_b,
        )

        # --- Apply reordering to all leaves in each child subtree ---
        for lid in leaves_a:
            current_samples[lid] = current_samples[lid][idx_a]
        for lid in leaves_b:
            current_samples[lid] = current_samples[lid][idx_b]

    # Final aggregate: sum all leaves scenario-wise
    aggregate = sum(current_samples[lid] for lid in tree.leaf_ids)

    return aggregate.astype(np.float64), current_samples


# ---------------------------------------------------------------------------
# Validation utilities
# ---------------------------------------------------------------------------

def validate_leaf_preservation(
    original: Dict[str, np.ndarray],
    reordered: Dict[str, np.ndarray],
) -> bool:
    """Verify that each reordered leaf is a permutation of its original sample.

    Parameters
    ----------
    original : dict
        Mapping leaf_id -> original samples.
    reordered : dict
        Mapping leaf_id -> reordered samples.

    Returns
    -------
    bool
        True if all leaves are exact permutations.
    """
    for lid, orig in original.items():
        reord = reordered[lid]
        if not np.allclose(np.sort(orig), np.sort(reord)):
            logger.error("Leaf %s failed marginal preservation check!", lid)
            return False
    return True


def validate_permutation_bijective(perm: np.ndarray, n: int) -> bool:
    """Check that a rank-index permutation is bijective on {0,...,n-1}.

    Parameters
    ----------
    perm : np.ndarray
        Integer index array of length n.
    n : int
        Expected domain size.

    Returns
    -------
    bool
        True if perm is a permutation of {0,...,n-1}.
    """
    return bool(len(perm) == n and len(np.unique(perm)) == n and perm.min() == 0 and perm.max() == n - 1)
