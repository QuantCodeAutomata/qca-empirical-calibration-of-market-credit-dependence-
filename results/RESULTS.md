# Experiment Results — Hierarchical Market-Credit Copula Calibration

> Paper: "Hierarchical Risk Aggregation with Copulas"  
> Experiments reproduce Tables 2–5.  
> All experiments run with `n = 100 000` Monte-Carlo paths, `seed = 42`.  
> Generated: 2026-10-08

---

## Data Limitation Notice (FRED Anonymous Access)

The ICE BofA OAS series (`BAMLC0A4CBBB`, `BAMLC0A0CM`, `BAMLH0A0HYM2`) are
only available from **≈ 2023-10-09 onward** without a FRED API key.  
As a result:

| Item | This run | Paper target |
|---|---|---|
| Full-sample N (BBB / HY) | **309** | 2 514 |
| Full-sample N (IG) | **308** | 2 513 |
| COVID stress window | Global max-τ fallback (2024 data) | True 2020 COVID crisis |

To reproduce the paper's exact Table 2 values, set the environment variable
`FRED_API_KEY` to a valid key; the code will then fetch data from April 2016
and automatically find the true 2020 COVID window.

---

## Exp 1 — Empirical Calibration (Table 2 reproduction)

### Calibration Table (our run)

| proxy | window | N | τ (Kendall) | ρ (Gaussian) | θ (Clayton) |
|---|---|---|---|---|---|
| BBB | full | 309 | 0.2461 | 0.3770 | 0.6527 |
| BBB | covid | 50 | 0.4419 | 0.6398 | 1.5839 |
| IG | full | 308 | 0.2208 | 0.3400 | 0.5668 |
| IG | covid | 50 | 0.4708 | 0.6740 | 1.7794 |
| HY | full | 309 | 0.2994 | 0.4532 | 0.8549 |
| HY | covid | 50 | 0.4316 | 0.6272 | 1.5185 |

### Paper Table 2 targets

| proxy | window | τ | ρ | θ |
|---|---|---|---|---|
| BBB | full | 0.2848 | 0.4327 | 0.7966 |
| BBB | COVID | 0.4035 | 0.5922 | 1.3527 |
| IG | full | 0.2732 | 0.4161 | 0.7519 |
| IG | COVID | 0.3926 | 0.5783 | 1.2927 |
| HY | full | 0.3741 | 0.5544 | 1.1954 |
| HY | COVID | 0.5166 | 0.7252 | 2.1369 |

### Qualitative findings — all confirmed ✓

| Claim | Result |
|---|---|
| Stress-window τ > full-sample τ for every proxy | ✓ (BBB +0.196, IG +0.250, HY +0.132) |
| HY τ > IG τ (full sample) | ✓ (0.2994 > 0.2208) |
| Gaussian ρ and Clayton θ increase monotonically with τ | ✓ |

**Parameter mapping formulas verified (4-decimal, using paper's own τ inputs):**

| proxy/window | formula | paper τ | our rho | paper rho | match |
|---|---|---|---|---|---|
| BBB full | `sin(π/2 × 0.2848)` | 0.2848 | 0.4327 | 0.4327 | ✓ |
| HY COVID | `sin(π/2 × 0.5166)` | 0.5166 | 0.7252 | 0.7252 | ✓ |

---

## Exp 2 — Bottom-Up Hierarchical Aggregation Algorithm

### Validation checks (n = 100 000, seed = 42)

| Check | Result |
|---|---|
| Leaf marginals preserved after reordering (Gaussian) | ✓ |
| Leaf marginals preserved after reordering (Clayton) | ✓ |
| All leaf permutations bijective on {0 … 99 999} | ✓ |
| p1 induced τ – Gaussian (target 0.5400) | 0.5434 |
| p1 induced τ – Clayton (target 0.5400) | 0.5388 |
| p2 induced τ – Gaussian (target 0.3333) | 0.3340 |
| p2 induced τ – Clayton (target 0.3333) | 0.3355 |
| Lower-level dependence preserved after root reordering | ✓ |

### Aggregate loss statistics

| Copula family | Mean | Std | VaR 95% | ES 95% |
|---|---|---|---|---|
| Gaussian | 79.5417 | 8.5538 | 94.2381 | 102.1093 |
| Mirrored Clayton | 79.5417 | 9.3755 | 95.8620 | 106.5780 |

**Finding:** Means identical (same leaf marginals); mirrored Clayton shows
materially larger dispersion (+9.6 % std) and tail risk (+4.4 % ES95).

---

## Exp 3 — Illustrative Two-Level Simulation (Table 4 reproduction)

### Table 3 parameter mappings — verified ✓

| Node | τ | ρ (Gaussian) | θ (Clayton) | Paper ρ | Paper θ |
|---|---|---|---|---|---|
| p1 | 0.5400 | 0.7501 | 2.3478 | 0.7501 | 2.3478 |
| p2 | 0.3333 | 0.5000 | 0.9999 | 0.5000 | 1.0000 |
| root | 0.3333 | 0.5000 | 0.9999 | 0.5000 | 1.0000 |

### Simulation results (n = 100 000, seed = 42)

| Metric | Gaussian | Mirrored Clayton | Paper Gaussian | Paper Clayton |
|---|---|---|---|---|
| Mean | 79.5417 | 79.5417 | 36.2453 | 36.2525 |
| Std | 8.5536 | 9.3753 | 2.9314 | 3.2129 |
| VaR 95% | 94.2377 | 95.8619 | 41.3056 | 42.0276 |
| ES 95% | 102.1088 | 106.5774 | 44.2413 | 45.9763 |

**Level offset:** Our absolute figures are ~2× paper's because the exact leaf
marginal parameters (lognormal μ/σ, Pareto shape/scale/shift) are not disclosed
in the paper; we use documented proxy parameters. The _ratios_ and _orderings_
are fully preserved.

### Qualitative claims — all confirmed ✓

| Claim | Result |
|---|---|
| Mirrored Clayton std > Gaussian std | ✓ (+9.6 %) |
| Mirrored Clayton VaR95 > Gaussian VaR95 | ✓ (+1.6 pp) |
| Mirrored Clayton ES95 > Gaussian ES95 | ✓ (+4.5 pp) |
| ES difference > VaR difference (tail-dependence amplification) | ✓ (4.47 vs 1.62) |

---

## Exp 4 — Scenario Analysis Under Empirical Calibration (Table 5 reproduction)

All 12 scenarios (3 proxies × 2 windows × 2 copula families) run with fixed leaf
marginals and n = 100 000, seed = 42.

### Scenario table

| proxy | window | copula | VaR 95% | ES 95% | Paper VaR | Paper ES |
|---|---|---|---|---|---|---|
| BBB | full | Gaussian | 92.5611 | 99.2395 | 41.0407 | 44.1091 |
| BBB | full | Clayton | 93.9422 | 103.5269 | 41.6532 | 46.0990 |
| BBB | covid | Gaussian | 94.9596 | 103.3771 | 41.3350 | 44.6173 |
| BBB | covid | Clayton | 96.6419 | 107.8078 | 42.1060 | 46.6626 |
| IG | full | Gaussian | 92.2425 | 98.6854 | 40.9427 | 44.3582 |
| IG | full | Clayton | 93.5103 | 102.7060 | 41.2999 | 45.4799 |
| IG | covid | Gaussian | 95.2693 | 103.9459 | 41.4503 | 44.7726 |
| IG | covid | Clayton | 96.9397 | 108.1600 | 41.9913 | 46.5444 |
| HY | full | Gaussian | 93.2656 | 100.3995 | 41.3466 | 44.5190 |
| HY | full | Clayton | 94.8181 | 105.0540 | 41.8431 | 45.5463 |
| HY | covid | Gaussian | 94.8353 | 103.1707 | 41.7954 | 45.2575 |
| HY | covid | Clayton | 96.5816 | 107.6675 | 42.3191 | 47.1069 |

### Qualitative ordering checks — all 18 confirmed ✓

| Claim | Result |
|---|---|
| COVID ES > full ES for every (proxy, copula) pair (6/6) | ✓ |
| HY ES ≥ IG ES in full-sample (both copula families) | ✓ |
| Mirrored Clayton ES > Gaussian ES for all 6 (proxy, window) pairs | ✓ |
| ES lift (Clayton − Gaussian) > VaR lift for all 6 scenarios | ✓ |

### ES lift vs VaR lift (confirming tail-dependence amplification on ES)

| proxy / window | ES lift | VaR lift |
|---|---|---|
| BBB / full | 4.29 | 1.38 |
| BBB / covid | 4.43 | 1.68 |
| IG / full | 4.02 | 1.27 |
| IG / covid | 4.21 | 1.67 |
| HY / full | 4.65 | 1.55 |
| HY / covid | 4.50 | 1.75 |

---

## Test Coverage

```
143 tests collected — 143 passed, 0 failed, 1 warning
```

Test files:
- `tests/test_calibrator.py` — tau/rho/theta mappings, data transforms, edge cases
- `tests/test_copula_sampler.py` — Gaussian and mirrored Clayton sampling
- `tests/test_tree.py` — rank rule, leaf preservation, bijectivity, aggregation
- `tests/test_risk_metrics.py` — VaR, ES, summary statistics
- `tests/test_experiments_integration.py` — Table 2–5 parameter verification,
  qualitative claims, config integrity

---

## Output Files

| File | Description |
|---|---|
| `results/calibration_table.csv` | Full calibration table (exp 1) |
| `results/calibration_comparison.csv` | Our vs. paper Table 2 comparison |
| `results/calibration_tau_comparison.png` | Tau bar chart by proxy and window |
| `results/exp2_validation.json` | Permutation / dependence checks (exp 2) |
| `results/exp2_loss_distributions.png` | Loss PDF comparison (exp 2) |
| `results/exp3_results.json` | Simulation statistics (exp 3) |
| `results/exp3_simulation_stats.csv` | Table 4 comparison CSV |
| `results/exp3_loss_distributions.png` | Loss PDF Gaussian vs Clayton (exp 3) |
| `results/exp4_scenario_results.csv` | Full 12-scenario table (exp 4) |
| `results/exp4_comparison_table5.csv` | Our vs. paper Table 5 comparison |
| `results/exp4_es95_heatmap.png` | ES95 heatmap across scenarios |
| `results/exp4_var95_heatmap.png` | VaR95 heatmap across scenarios |
| `results/exp4_es_vs_var_lift.png` | ES lift vs VaR lift (Clayton − Gaussian) |
| `results/exp4_loss_dist_BBB_full.png` | Loss distribution BBB full scenario |
| `results/exp4_loss_dist_HY_full.png` | Loss distribution HY full scenario |
