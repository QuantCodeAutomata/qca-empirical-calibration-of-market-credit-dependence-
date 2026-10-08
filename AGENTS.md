# AGENTS.md — Repository Knowledge

## Project Overview

Reproduces Tables 2–5 from *"Hierarchical Risk Aggregation with Copulas"* using
public FRED data and a custom bottom-up rank-reordering copula aggregation engine.

## Key Architecture

### Core Modules (`src/`)

| Module | Responsibility |
|---|---|
| `calibrator.py` | FRED download, `build_paired_dataset`, `estimate_kendall_tau`, `tau_to_gaussian_rho`, `tau_to_clayton_theta`, `find_covid_window`, `compare_to_paper_table2` |
| `copula_sampler.py` | `sample_gaussian_copula(rho, n, rng)`, `sample_mirrored_clayton_copula(theta, n, rng)`, `sample_copula(family, param, n, rng)` |
| `tree.py` | `Node`, `AggregationTree`, `aggregate_tree(tree, leaf_samples, copula_family, copula_params, n, rng)`, `rank_from_uniform`, `validate_leaf_preservation`, `validate_permutation_bijective`, `generate_leaf_samples` |
| `risk_metrics.py` | `compute_var(losses, level)`, `compute_es(losses, level)`, `compute_summary(losses, level)` |
| `reporting.py` | `format_calibration_table`, `plot_tau_comparison`, `plot_loss_distributions` |

### Canonical Tree (all experiments)

```
root
├── p1
│   ├── L1_MR  (lognormal, market risk)
│   └── L1_CR  (shifted Pareto, credit risk)
└── p2
    ├── L2_MR  (lognormal, market risk)
    └── L2_CR  (shifted Pareto, credit risk)
```

## Critical Implementation Details

### Rank Rule (paper's ceiling rule, 0-based Python)
```python
rank = int(np.ceil(n * u)) - 1   # clip to [0, n-1]
rank = max(0, min(n - 1, rank))
```

### Copula Parameter Mappings
- Gaussian: `rho = sin(pi/2 * tau)`
- Mirrored Clayton: `theta = 2*tau / (1 - tau)`  (tau must be in (0,1))

### Mirrored Clayton Sampling
Standard Clayton → survival transform: `U_surv = 1 - U` component-wise.

### FRED Data Limitation
ICE BofA OAS series only available from ≈ 2023-10-09 without API key.
Set `FRED_API_KEY` env var for pre-2020 history (needed for true COVID window).
`find_covid_window` has primary COVID-range search + global max-tau fallback.

### `validate_permutation_bijective` returns `bool` (not `numpy.bool_`)
Uses `bool(np.all(...))` explicitly — required by `aggregate_tree`.

## Configuration

`config/simulation_config.json` — single source of truth for:
- FRED series IDs and start date
- COVID window size (`covid_n_obs = 50`)
- Tree structure
- Leaf marginal parameters (lognormal μ/σ, Pareto shape/scale/shift)
- Simulation n and seed (n=100000, seed=42)
- Paper Table 2 target values
- Paper Table 3 tau inputs
- Paper Table 4 target statistics
- Paper Table 5 target VaR/ES by scenario

## Test Coverage

143 tests, 0 failures. Run: `python -m pytest tests/ -v`

Test files:
- `test_calibrator.py` — 29 tests (mappings, data transforms)
- `test_copula_sampler.py` — 19 tests (shape, marginals, dependence)
- `test_tree.py` — 42 tests (rank rule, bijectivity, preservation, aggregation)
- `test_risk_metrics.py` — 17 tests (VaR, ES, summary)
- `test_experiments_integration.py` — 36 tests (Table 2–5 params, qualitative claims)

## Running Order

```bash
python exp/exp_1_calibration.py    # writes results/calibration_table.csv
python exp/exp_2_tree_aggregation.py
python exp/exp_3_illustrative_simulation.py
python exp/exp_4_scenario_analysis.py  # reads calibration_table.csv from exp_1
```

exp_4 depends on exp_1 output. Run exp_1 first or ensure calibration_table.csv exists.

## Known Deviations from Paper

1. **Full-sample N**: 309 (BBB/HY) / 308 (IG) instead of paper's 2514/2513 — FRED anonymous access limitation.
2. **COVID window**: global max-tau fallback on ~2024 data instead of true 2020 COVID crisis — requires FRED API key for exact replication.
3. **Leaf marginal parameters**: not disclosed in paper; proxy parameters documented in `config/simulation_config.json`. Absolute loss levels differ from paper's Table 4/5; all qualitative orderings preserved.
4. **tau estimator**: `scipy.stats.kendalltau` with default tie-correction.
