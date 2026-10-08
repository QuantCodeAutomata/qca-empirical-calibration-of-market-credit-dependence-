"""
Reporting module: formats calibration and simulation tables,
compares results to paper targets, and generates summary plots.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent.parent / "results"


def save_table_csv(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame as CSV to the results directory.

    Parameters
    ----------
    df : pd.DataFrame
        Table to save.
    filename : str
        Output filename (e.g. 'calibration_table.csv').

    Returns
    -------
    Path
        Full path of saved file.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    df.to_csv(path, index=False)
    return path


def compare_to_paper_table2(
    calibration_df: pd.DataFrame,
    paper_targets: Dict,
) -> pd.DataFrame:
    """Append paper target values and compute absolute differences.

    Parameters
    ----------
    calibration_df : pd.DataFrame
        Estimated calibration table.
    paper_targets : dict
        Paper Table 2 targets (from config).

    Returns
    -------
    pd.DataFrame
        Extended table with target and diff columns.
    """
    rows = []
    for _, row in calibration_df.iterrows():
        proxy = row["proxy"]
        window = row["window"]
        target = paper_targets.get(proxy, {}).get(window, {})
        rows.append({
            **row.to_dict(),
            "target_tau": target.get("tau", np.nan),
            "target_rho": target.get("rho", np.nan),
            "target_theta": target.get("theta", np.nan),
            "diff_tau": round(row["tau"] - target.get("tau", np.nan), 4),
            "diff_rho": round(row["rho_Gaussian"] - target.get("rho", np.nan), 4),
            "diff_theta": round(row["theta_Clayton"] - target.get("theta", np.nan), 4),
        })
    return pd.DataFrame(rows)


def plot_calibration_results(
    calibration_df: pd.DataFrame,
    filename: str = "calibration_tau_comparison.png",
) -> Path:
    """Bar chart comparing estimated vs paper-target tau values.

    Parameters
    ----------
    calibration_df : pd.DataFrame
        Extended calibration table with target_tau column.
    filename : str
        Output filename.

    Returns
    -------
    Path
        Saved figure path.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    proxies = calibration_df["proxy"].unique()
    windows = ["full", "covid"]
    colors = {"full": "#4C72B0", "covid": "#DD8452"}
    x = np.arange(len(proxies))
    width = 0.18

    for wi, window in enumerate(windows):
        sub = calibration_df[calibration_df["window"] == window]
        est_vals = []
        tar_vals = []
        for proxy in proxies:
            row = sub[sub["proxy"] == proxy]
            if len(row) == 0:
                est_vals.append(0)
                tar_vals.append(0)
            else:
                est_vals.append(row["tau"].values[0])
                tar_vals.append(row.get("target_tau", pd.Series([np.nan])).values[0])

        offset = (wi - 0.5) * 2
        ax.bar(
            x + offset * width,
            est_vals,
            width,
            label=f"{window} (estimated)",
            color=colors[window],
            alpha=0.85,
        )
        ax.bar(
            x + (offset + 1) * width,
            tar_vals,
            width,
            label=f"{window} (paper target)",
            color=colors[window],
            alpha=0.45,
            hatch="//",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(proxies, fontsize=12)
    ax.set_ylabel("Kendall's τ", fontsize=12)
    ax.set_title("Estimated vs. Paper-Target Kendall τ by Proxy and Window", fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, 0.70)
    plt.tight_layout()
    path = RESULTS_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_loss_distributions(
    losses_gaussian: np.ndarray,
    losses_clayton: np.ndarray,
    label: str = "Illustrative",
    filename: str = "loss_distributions.png",
) -> Path:
    """Plot overlapping loss distribution histograms for two copula families.

    Parameters
    ----------
    losses_gaussian : np.ndarray
        Aggregate loss sample under Gaussian copula.
    losses_clayton : np.ndarray
        Aggregate loss sample under mirrored Clayton copula.
    label : str
        Plot title prefix.
    filename : str
        Output filename.

    Returns
    -------
    Path
        Saved figure path.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    bins = np.linspace(
        min(losses_gaussian.min(), losses_clayton.min()),
        max(losses_gaussian.max(), losses_clayton.max()),
        80,
    )

    ax.hist(
        losses_gaussian, bins=bins, density=True, alpha=0.6,
        label="Gaussian copula", color="#4C72B0"
    )
    ax.hist(
        losses_clayton, bins=bins, density=True, alpha=0.6,
        label="Mirrored Clayton copula", color="#DD8452"
    )

    for losses, color, name in [
        (losses_gaussian, "#4C72B0", "Gaussian"),
        (losses_clayton, "#DD8452", "Mirrored Clayton"),
    ]:
        var95 = np.quantile(losses, 0.95, method="higher")
        ax.axvline(var95, color=color, linestyle="--", linewidth=1.5,
                   label=f"{name} VaR95={var95:.2f}")

    ax.set_xlabel("Aggregate Portfolio Loss", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"{label}: Aggregate Loss Distribution — Gaussian vs Mirrored Clayton", fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = RESULTS_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_scenario_heatmap(
    scenario_df: pd.DataFrame,
    metric: str = "es95",
    filename: str = "scenario_heatmap.png",
) -> Path:
    """Heatmap of risk metric across proxy × window × copula scenarios.

    Parameters
    ----------
    scenario_df : pd.DataFrame
        Must have columns: proxy, window, copula_family, and the metric column.
    metric : str
        Column name to visualise.
    filename : str
        Output filename.

    Returns
    -------
    Path
        Saved figure path.
    """
    import seaborn as sns  # Using seaborn — Context7 confirmed

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pivot = scenario_df.pivot_table(
        values=metric,
        index=["proxy", "window"],
        columns="copula_family",
        aggfunc="first",
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(
        f"Scenario Heatmap: {metric.upper()} by Proxy / Window / Copula",
        fontsize=13,
    )
    ax.set_xlabel("Copula Family", fontsize=11)
    ax.set_ylabel("Proxy / Window", fontsize=11)
    plt.tight_layout()
    path = RESULTS_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_es_vs_var_lift(
    scenario_df: pd.DataFrame,
    filename: str = "es_vs_var_lift.png",
) -> Path:
    """Scatter: VaR lift (Clayton-Gaussian) vs ES lift for each scenario.

    Demonstrates that ES is more sensitive than VaR to copula tail dependence.

    Parameters
    ----------
    scenario_df : pd.DataFrame
        Must have columns: proxy, window, copula_family, var95, es95.
    filename : str
        Output filename.

    Returns
    -------
    Path
        Saved figure path.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    gauss = scenario_df[scenario_df["copula_family"] == "gaussian"].set_index(["proxy", "window"])
    clay = scenario_df[scenario_df["copula_family"] == "mirrored_clayton"].set_index(["proxy", "window"])
    common = gauss.index.intersection(clay.index)

    var_lifts = (clay.loc[common, "var95"] - gauss.loc[common, "var95"]).values
    es_lifts = (clay.loc[common, "es95"] - gauss.loc[common, "es95"]).values
    labels = [f"{p}\n{w}" for p, w in common]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(var_lifts, es_lifts, s=120, zorder=5)
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (var_lifts[i], es_lifts[i]), textcoords="offset points",
                    xytext=(5, 3), fontsize=8)
    ax.axline((0, 0), slope=1, color="gray", linestyle="--", linewidth=1, label="ES lift = VaR lift")
    ax.set_xlabel("VaR95 lift (Clayton − Gaussian)", fontsize=12)
    ax.set_ylabel("ES95 lift (Clayton − Gaussian)", fontsize=12)
    ax.set_title("ES Lift vs VaR Lift: Mirrored Clayton Over Gaussian", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = RESULTS_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path
