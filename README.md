# Hierarchical Market-Credit Copula Calibration

Reproduces Tables 2–5 from the paper *"Hierarchical Risk Aggregation with Copulas"*
using public FRED data and a bottom-up rank-reordering aggregation engine.

## Experiments

| ID | Title | Output |
|---|---|---|
| exp_1 | Empirical calibration of market-credit dependence (FRED) | `results/calibration_table.csv` |
| exp_2 | Bottom-up hierarchical copula aggregation algorithm | `results/exp2_validation.json` |
| exp_3 | Two-level illustrative simulation (Gaussian vs mirrored Clayton) | `results/exp3_results.json` |
| exp_4 | Scenario analysis under empirically calibrated copulas | `results/exp4_scenario_results.csv` |

## Repository Structure

```
.
├── config/
│   └── simulation_config.json   # Tree, marginal, copula, and FRED parameters
├── data/
│   ├── download_fred.py         # Standalone FRED data fetch script
│   ├── paired_BBB.csv           # Cleaned aligned BBB market-credit dataset
│   ├── paired_IG.csv            # Cleaned aligned IG market-credit dataset
│   └── paired_HY.csv            # Cleaned aligned HY market-credit dataset
├── src/
│   ├── calibrator.py            # Kendall tau, copula-parameter mappings, FRED pipeline
│   ├── copula_sampler.py        # Gaussian and mirrored Clayton copula samplers
│   ├── tree.py                  # Hierarchical aggregation tree (Node, AggregationTree)
│   ├── risk_metrics.py          # VaR, ES, summary statistics
│   └── reporting.py             # Table formatting and plotting helpers
├── exp/
│   ├── exp_1_calibration.py
│   ├── exp_2_tree_aggregation.py
│   ├── exp_3_illustrative_simulation.py
│   └── exp_4_scenario_analysis.py
├── tests/
│   ├── test_calibrator.py
│   ├── test_copula_sampler.py
│   ├── test_tree.py
│   ├── test_risk_metrics.py
│   └── test_experiments_integration.py
└── results/
    └── RESULTS.md               # Full experiment outputs and qualitative findings
```

## Setup

```bash
pip install pandas numpy scipy statsmodels pandas-datareader matplotlib seaborn
```

Optional (for full pre-2020 FRED history):
```bash
export FRED_API_KEY=<your_key>
```

## Running Experiments

```bash
# Run all experiments sequentially
python exp/exp_1_calibration.py
python exp/exp_2_tree_aggregation.py
python exp/exp_3_illustrative_simulation.py
python exp/exp_4_scenario_analysis.py

# Run test suite (143 tests)
python -m pytest tests/ -v
```

## Data Note

FRED ICE BofA OAS series (`BAMLC0A4CBBB`, `BAMLC0A0CM`, `BAMLH0A0HYM2`) are only
available from ≈ 2023-10-09 onward without an API key. Set `FRED_API_KEY` to fetch
data from April 2016 and reproduce the paper's COVID 2020 stress window.
Without an API key, the code uses the full available history and finds the global
maximum-tau 50-observation window as a documented fallback.

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full tables, parameter mappings,
and qualitative finding verification.
