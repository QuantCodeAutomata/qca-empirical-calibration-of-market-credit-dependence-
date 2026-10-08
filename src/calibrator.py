"""
Calibrator module: downloads FRED data, computes Kendall's tau,
and maps tau to Gaussian and mirrored Clayton copula parameters.

Methodology follows paper Table 2 calibration:
  rho_Gaussian    = sin((pi/2) * tau)          [Gaussian copula parameter]
  theta_Clayton   = 2*tau / (1 - tau)           [mirrored Clayton copula parameter]
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_datareader as pdr
from scipy.stats import kendalltau  # Using scipy.stats.kendalltau — Context7 confirmed

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FRED data access
# ---------------------------------------------------------------------------

def fetch_fred_series(series_id: str, start: str, end: str) -> pd.Series:
    """Fetch a single FRED time series as a pandas Series indexed by date.

    Parameters
    ----------
    series_id : str
        FRED series identifier (e.g. 'SP500', 'BAMLC0A4CBBB').
    start : str
        Start date string, e.g. '2016-04-01'.
    end : str
        End date string, e.g. '2024-12-31'.

    Returns
    -------
    pd.Series
        Daily time series with timezone-naive DatetimeIndex.
    """
    data: pd.DataFrame = pdr.get_data_fred(series_id, start=start, end=end)
    series = data.iloc[:, 0].copy()
    series.index = pd.to_datetime(series.index).tz_localize(None)
    series.sort_index(inplace=True)
    series.name = series_id
    return series


def build_paired_dataset(
    market_series: pd.Series,
    credit_series: pd.Series,
    proxy_name: str,
) -> pd.DataFrame:
    """Align market and credit series on common dates, remove NAs,
    and compute transformed variables X_t and Y_t.

    X_t = -log(S_t / S_{t-1})   (market loss-like)
    Y_t = OAS_t - OAS_{t-1}     (credit spread change)

    Parameters
    ----------
    market_series : pd.Series
        Daily SP500 levels.
    credit_series : pd.Series
        Daily OAS levels for one credit proxy.
    proxy_name : str
        Label for the credit proxy, e.g. 'BBB'.

    Returns
    -------
    pd.DataFrame
        Columns: date, market_level, credit_level, X_t, Y_t, proxy.
    """
    # Inner join on date
    df = pd.DataFrame(
        {"market_level": market_series, "credit_level": credit_series}
    ).dropna()
    df.sort_index(inplace=True)

    # Compute transformed variables on aligned level data (methodology step 5)
    df["X_t"] = -np.log(df["market_level"] / df["market_level"].shift(1))
    df["Y_t"] = df["credit_level"] - df["credit_level"].shift(1)

    # Drop first row created by lagging (methodology step 6)
    df.dropna(subset=["X_t", "Y_t"], inplace=True)

    df["proxy"] = proxy_name
    df.index.name = "date"
    df.reset_index(inplace=True)

    return df[["date", "market_level", "credit_level", "X_t", "Y_t", "proxy"]]


# ---------------------------------------------------------------------------
# Kendall tau estimation
# ---------------------------------------------------------------------------

def estimate_kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Kendall's tau correlation between x and y.

    Uses scipy.stats.kendalltau with tie correction (method='auto'),
    which uses the tau-b estimator appropriate when ties may be present.

    Parameters
    ----------
    x, y : np.ndarray
        Paired observation arrays.

    Returns
    -------
    float
        Kendall's tau statistic.
    """
    # Using scipy.stats.kendalltau — Context7 confirmed
    result = kendalltau(x, y)
    return float(result.statistic)


# ---------------------------------------------------------------------------
# COVID window search
# ---------------------------------------------------------------------------

def find_covid_window(
    df: pd.DataFrame,
    n_obs: int = 50,
    search_start: str = "2020-01-15",
    search_end: str = "2020-06-30",
) -> Tuple[pd.DataFrame, int, int]:
    """Search over candidate 50-observation windows for the stress peak.

    Primary strategy: scan all windows whose start date falls within
    [search_start, search_end] (the 2020 COVID crisis range as in the paper).
    Fallback strategy: if no data exists in the primary range (e.g. the FRED
    ICE BofA OAS anonymous endpoint only provides data from ~2023-10 onward),
    search the entire dataset for the 50-obs window with the highest Kendall
    tau.  This fallback is documented and logged as a deviation.

    Parameters
    ----------
    df : pd.DataFrame
        Full paired dataset with columns X_t, Y_t, date.
    n_obs : int
        Exact number of observations in the subwindow (50).
    search_start : str
        Earliest window-start date for the primary search.
    search_end : str
        Latest window-start date for the primary search.

    Returns
    -------
    Tuple[pd.DataFrame, int, int]
        (stress_df, best_start_idx, best_end_idx) where stress_df is the
        n_obs-observation subwindow with the highest Kendall tau.
    """
    if len(df) < n_obs:
        raise ValueError(
            f"Dataset has only {len(df)} rows, need at least {n_obs}."
        )

    df = df.copy().reset_index(drop=True)
    date_col = pd.to_datetime(df["date"])
    search_start_dt = pd.Timestamp(search_start)
    search_end_dt = pd.Timestamp(search_end)

    best_tau: float = -np.inf
    best_start: int = 0
    best_end: int = n_obs
    found_in_range: bool = False

    # Primary search: windows whose start falls in [search_start, search_end]
    for i in range(len(df) - n_obs + 1):
        window_start_date = date_col.iloc[i]
        if window_start_date < search_start_dt:
            continue
        if window_start_date > search_end_dt:
            break  # sorted ascending; no later window can satisfy the constraint
        j = i + n_obs
        x_win = df["X_t"].iloc[i:j].values
        y_win = df["Y_t"].iloc[i:j].values
        tau_win = estimate_kendall_tau(x_win, y_win)
        found_in_range = True
        if tau_win > best_tau:
            best_tau = tau_win
            best_start = i
            best_end = j

    # Fallback: no data in primary range — search entire dataset
    if not found_in_range:
        logger.warning(
            "No observations found in COVID search range [%s, %s]. "
            "FRED ICE BofA OAS anonymous endpoint only provides data from "
            "~2023-10 onward — pre-2020 history requires an API key. "
            "Falling back to the global maximum-tau %d-obs stress window.",
            search_start, search_end, n_obs,
        )
        best_tau = -np.inf
        for i in range(len(df) - n_obs + 1):
            j = i + n_obs
            x_win = df["X_t"].iloc[i:j].values
            y_win = df["Y_t"].iloc[i:j].values
            tau_win = estimate_kendall_tau(x_win, y_win)
            if tau_win > best_tau:
                best_tau = tau_win
                best_start = i
                best_end = j

    stress_df = df.iloc[best_start:best_end].copy()
    logger.info(
        "%s window: %s to %s (idx %d:%d), tau=%.4f",
        "COVID" if found_in_range else "Stress-fallback",
        stress_df["date"].iloc[0],
        stress_df["date"].iloc[-1],
        best_start,
        best_end,
        best_tau,
    )
    return stress_df, best_start, best_end


# ---------------------------------------------------------------------------
# Copula parameter mappings (paper formulas)
# ---------------------------------------------------------------------------

def tau_to_gaussian_rho(tau: float) -> float:
    """Map Kendall's tau to Gaussian copula parameter rho.

    rho = sin((pi/2) * tau)    [paper formula]

    Parameters
    ----------
    tau : float
        Kendall's tau in (-1, 1).

    Returns
    -------
    float
        Gaussian copula correlation rho in (-1, 1).
    """
    return float(np.sin(np.pi / 2.0 * tau))


def tau_to_clayton_theta(tau: float) -> float:
    """Map Kendall's tau to mirrored Clayton parameter theta.

    theta = 2*tau / (1 - tau)    [paper formula]

    Requires tau > 0 for meaningful positive dependence.

    Parameters
    ----------
    tau : float
        Kendall's tau in (0, 1).

    Returns
    -------
    float
        Mirrored Clayton parameter theta > 0.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive for Clayton, got {tau:.4f}")
    if tau >= 1.0:
        raise ValueError(f"tau must be < 1 for Clayton, got {tau:.4f}")
    return float(2.0 * tau / (1.0 - tau))


# ---------------------------------------------------------------------------
# Full calibration pipeline for one proxy
# ---------------------------------------------------------------------------

def calibrate_proxy(
    market_series: pd.Series,
    credit_series: pd.Series,
    proxy_name: str,
    n_covid: int = 50,
) -> List[Dict]:
    """Run full calibration for one credit proxy: full sample + COVID window.

    Parameters
    ----------
    market_series : pd.Series
        Daily SP500 levels.
    credit_series : pd.Series
        Daily OAS levels.
    proxy_name : str
        Proxy label (e.g. 'BBB').
    n_covid : int
        Number of observations in the COVID window.

    Returns
    -------
    List[Dict]
        Two records (full sample, covid) with calibration results.
    """
    df = build_paired_dataset(market_series, credit_series, proxy_name)
    records = []

    # Full sample
    x_full = df["X_t"].values.astype(np.float64)
    y_full = df["Y_t"].values.astype(np.float64)
    tau_full = estimate_kendall_tau(x_full, y_full)
    rho_full = tau_to_gaussian_rho(tau_full)
    theta_full = tau_to_clayton_theta(tau_full)
    records.append(
        {
            "proxy": proxy_name,
            "window": "full",
            "N": len(df),
            "tau": round(tau_full, 4),
            "rho_Gaussian": round(rho_full, 4),
            "theta_Clayton": round(theta_full, 4),
        }
    )

    # COVID stress window
    covid_df, _, _ = find_covid_window(df, n_obs=n_covid)
    x_covid = covid_df["X_t"].values.astype(np.float64)
    y_covid = covid_df["Y_t"].values.astype(np.float64)
    tau_covid = estimate_kendall_tau(x_covid, y_covid)
    rho_covid = tau_to_gaussian_rho(tau_covid)
    theta_covid = tau_to_clayton_theta(tau_covid)
    records.append(
        {
            "proxy": proxy_name,
            "window": "covid",
            "N": len(covid_df),
            "tau": round(tau_covid, 4),
            "rho_Gaussian": round(rho_covid, 4),
            "theta_Clayton": round(theta_covid, 4),
        }
    )

    return records


def run_calibration(
    start_date: str = "2016-04-01",
    end_date: str = "2024-12-31",
    proxies: Optional[Dict[str, str]] = None,
    market_id: str = "SP500",
    n_covid: int = 50,
) -> pd.DataFrame:
    """Download FRED data and produce the full calibration table.

    Parameters
    ----------
    start_date : str
        Series start date.
    end_date : str
        Series end date.
    proxies : dict
        Mapping proxy_name -> FRED series ID.
    market_id : str
        FRED series ID for the market index.
    n_covid : int
        COVID window size.

    Returns
    -------
    pd.DataFrame
        Calibration table with columns: proxy, window, N, tau,
        rho_Gaussian, theta_Clayton.
    """
    if proxies is None:
        proxies = {
            "BBB": "BAMLC0A4CBBB",
            "IG": "BAMLC0A0CM",
            "HY": "BAMLH0A0HYM2",
        }

    logger.info("Fetching FRED market series: %s", market_id)
    market = fetch_fred_series(market_id, start=start_date, end=end_date)

    all_records = []
    for proxy_name, fred_id in proxies.items():
        logger.info("Calibrating proxy %s (%s)", proxy_name, fred_id)
        credit = fetch_fred_series(fred_id, start=start_date, end=end_date)
        records = calibrate_proxy(market, credit, proxy_name, n_covid=n_covid)
        all_records.extend(records)

    return pd.DataFrame(all_records)
