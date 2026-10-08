"""
Experiment 1: Empirical Calibration of Market-Credit Dependence from FRED Data

Reproduces the paper's Table 2 calibration:
  - Downloads SP500 and BBB/IG/HY OAS from FRED
  - Computes Kendall's tau for full sample and COVID-50 stress window
  - Maps tau to Gaussian rho and mirrored Clayton theta
  - Compares to paper-reported target values

Expected calibration targets (paper Table 2):
  BBB full: tau=0.2848, rho=0.4327, theta=0.7966
  BBB COVID: tau=0.4035, rho=0.5922, theta=1.3527
  IG  full: tau=0.2732, rho=0.4161, theta=0.7519
  IG  COVID: tau=0.3926, rho=0.5783, theta=1.2927
  HY  full: tau=0.3741, rho=0.5544, theta=1.1954
  HY  COVID: tau=0.5166, rho=0.7252, theta=2.1369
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

from src.calibrator import (
    build_paired_dataset,
    fetch_fred_series,
    find_covid_window,
    run_calibration,
    tau_to_clayton_theta,
    tau_to_gaussian_rho,
)
from src.reporting import (
    compare_to_paper_table2,
    plot_calibration_results,
    save_table_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "simulation_config.json"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> pd.DataFrame:
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    fred_cfg = config["fred"]
    paper_table2 = config["paper_table2"]

    # --- Download data ---
    logger.info("Fetching FRED data...")
    market = fetch_fred_series(
        fred_cfg["market"],
        start=fred_cfg["start_date"],
        end="2024-12-31",
    )

    all_records = []
    paired_datasets = {}

    for proxy_name, fred_id in fred_cfg["proxies"].items():
        logger.info("Processing proxy %s (%s)", proxy_name, fred_id)
        credit = fetch_fred_series(fred_id, start=fred_cfg["start_date"], end="2024-12-31")
        df = build_paired_dataset(market, credit, proxy_name)
        paired_datasets[proxy_name] = df

        # Save paired dataset
        paired_path = DATA_DIR / f"paired_{proxy_name}.csv"
        df.to_csv(paired_path, index=False)
        logger.info("  N=%d observations (after differencing)", len(df))

        # Full-sample Kendall tau
        from scipy.stats import kendalltau
        x_full = df["X_t"].values.astype(np.float64)
        y_full = df["Y_t"].values.astype(np.float64)
        tau_full = float(kendalltau(x_full, y_full).statistic)
        rho_full = tau_to_gaussian_rho(tau_full)
        theta_full = tau_to_clayton_theta(tau_full)

        all_records.append({
            "proxy": proxy_name,
            "window": "full",
            "N": len(df),
            "tau": round(tau_full, 4),
            "rho_Gaussian": round(rho_full, 4),
            "theta_Clayton": round(theta_full, 4),
        })

        # Stress window (COVID-crisis primary, global max-tau fallback)
        stress_df, c_start, c_end = find_covid_window(
            df, n_obs=fred_cfg["covid_n_obs"]
        )
        is_covid_range = (
            pd.Timestamp("2020-01-15") <= pd.to_datetime(stress_df["date"].iloc[0])
            <= pd.Timestamp("2020-06-30")
        )
        window_label = "COVID" if is_covid_range else "stress-fallback"
        logger.info(
            "  %s window: %s to %s (%d obs)",
            window_label,
            stress_df["date"].iloc[0],
            stress_df["date"].iloc[-1],
            len(stress_df),
        )
        x_stress = stress_df["X_t"].values.astype(np.float64)
        y_stress = stress_df["Y_t"].values.astype(np.float64)
        tau_stress = float(kendalltau(x_stress, y_stress).statistic)
        rho_stress = tau_to_gaussian_rho(tau_stress)
        theta_stress = tau_to_clayton_theta(tau_stress)

        all_records.append({
            "proxy": proxy_name,
            "window": "covid",
            "N": len(stress_df),
            "tau": round(tau_stress, 4),
            "rho_Gaussian": round(rho_stress, 4),
            "theta_Clayton": round(theta_stress, 4),
            "window_dates": f"{stress_df['date'].iloc[0]} – {stress_df['date'].iloc[-1]}",
            "window_type": window_label,
        })

    calibration_df = pd.DataFrame(all_records)

    # --- Comparison with paper ---
    comparison_df = compare_to_paper_table2(calibration_df, paper_table2)

    logger.info("\n=== Calibration Table (Estimated) ===")
    logger.info("\n%s", calibration_df.to_string(index=False))
    logger.info("\n=== Comparison with Paper Table 2 ===")
    logger.info("\n%s", comparison_df[
        ["proxy", "window", "N", "tau", "target_tau", "diff_tau",
         "rho_Gaussian", "target_rho", "diff_rho",
         "theta_Clayton", "target_theta", "diff_theta"]
    ].to_string(index=False))

    # --- Verify parameter mapping formulas ---
    for _, row in calibration_df.iterrows():
        tau = row["tau"]
        rho_check = round(tau_to_gaussian_rho(tau), 4)
        theta_check = round(tau_to_clayton_theta(tau), 4)
        assert abs(rho_check - row["rho_Gaussian"]) < 1e-3, \
            f"Gaussian rho mapping mismatch for {row['proxy']} {row['window']}"
        assert abs(theta_check - row["theta_Clayton"]) < 1e-3, \
            f"Clayton theta mapping mismatch for {row['proxy']} {row['window']}"

    # --- Qualitative assertions ---
    for proxy in ["BBB", "IG", "HY"]:
        row_full = calibration_df[(calibration_df.proxy == proxy) & (calibration_df.window == "full")]
        row_covid = calibration_df[(calibration_df.proxy == proxy) & (calibration_df.window == "covid")]
        if len(row_full) > 0 and len(row_covid) > 0:
            assert row_covid["tau"].values[0] > row_full["tau"].values[0], \
                f"{proxy}: COVID tau should exceed full-sample tau"
            logger.info("%s: tau_full=%.4f, tau_covid=%.4f  ✓ COVID > Full", 
                       proxy, row_full["tau"].values[0], row_covid["tau"].values[0])

    # HY > IG dependence check
    hy_full = calibration_df[(calibration_df.proxy == "HY") & (calibration_df.window == "full")]["tau"].values[0]
    ig_full = calibration_df[(calibration_df.proxy == "IG") & (calibration_df.window == "full")]["tau"].values[0]
    assert hy_full > ig_full, "HY tau should exceed IG tau in full sample"
    logger.info("HY tau_full (%.4f) > IG tau_full (%.4f)  ✓", hy_full, ig_full)

    # --- Save results ---
    calib_path = save_table_csv(calibration_df, "calibration_table.csv")
    comp_path = save_table_csv(comparison_df, "calibration_comparison.csv")
    logger.info("Saved: %s, %s", calib_path, comp_path)

    # --- Plot ---
    plot_path = plot_calibration_results(comparison_df, "calibration_tau_comparison.png")
    logger.info("Plot saved: %s", plot_path)

    return calibration_df


if __name__ == "__main__":
    main()
