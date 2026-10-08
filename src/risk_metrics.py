"""
Risk metrics module: computes empirical Value-at-Risk (VaR) and
Expected Shortfall (ES) from loss distribution samples.

Definitions used (consistent with paper):
  VaR_alpha = np.quantile(losses, alpha, method='higher')
  ES_alpha  = mean of losses >= VaR_alpha

Using the 'higher' quantile method ensures VaR_alpha is a realised sample
value, which is the natural empirical estimator for discrete distributions.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_var(losses: np.ndarray, level: float = 0.95) -> float:
    """Empirical Value-at-Risk at a given confidence level.

    Parameters
    ----------
    losses : np.ndarray
        Loss sample array.
    level : float
        Confidence level; must be in (0, 1).

    Returns
    -------
    float
        Empirical VaR.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return float(np.quantile(losses, level, method="higher"))


def compute_es(losses: np.ndarray, level: float = 0.95) -> float:
    """Empirical Expected Shortfall (CVaR) at a given confidence level.

    Computed as the mean of losses that are >= VaR_alpha.
    This is consistent with the paper's reported ES values.

    Parameters
    ----------
    losses : np.ndarray
        Loss sample array.
    level : float
        Confidence level; must be in (0, 1).

    Returns
    -------
    float
        Empirical ES.
    """
    var = compute_var(losses, level)
    tail_losses = losses[losses >= var]
    if len(tail_losses) == 0:
        return float(var)
    return float(np.mean(tail_losses))


def compute_risk_metrics(losses: np.ndarray, level: float = 0.95) -> Dict[str, float]:
    """Compute a standard set of risk metrics from a loss sample.

    Parameters
    ----------
    losses : np.ndarray
        Loss sample of shape (n,).
    level : float
        VaR/ES confidence level.

    Returns
    -------
    dict
        Keys: 'mean', 'std', 'var95', 'es95' (with level suffix).
    """
    var = compute_var(losses, level)
    es = compute_es(losses, level)
    suffix = str(int(level * 100))
    return {
        "mean": float(np.mean(losses)),
        "std": float(np.std(losses, ddof=0)),
        f"var{suffix}": var,
        f"es{suffix}": es,
    }


# Alias used by tests and integration modules
compute_summary = compute_risk_metrics
