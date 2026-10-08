"""
Copula sampling module: generates bivariate uniform samples from
Gaussian and mirrored Clayton copulas.

Gaussian copula:
  Draw (Z1, Z2) ~ N(0, [[1, rho],[rho, 1]]) and return (Phi(Z1), Phi(Z2)).

Mirrored Clayton (survival Clayton) copula:
  Draw (U1, U2) from standard Clayton with parameter theta using the
  conditional inversion method, then apply the survival transform
  (1-U1, 1-U2) to obtain the mirrored version.

These are implemented from scratch as no library directly exposes the
mirrored Clayton sampler in the exact form needed here.
  # Custom — Context7 found no library equivalent for mirrored Clayton bivariate sampler
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.random import Generator
from scipy.stats import norm  # Using scipy.stats.norm.cdf — Context7 confirmed


def sample_gaussian_copula(
    n: int,
    rho: float,
    rng: Generator,
) -> np.ndarray:
    """Sample n bivariate uniform pairs from a Gaussian copula with
    correlation parameter rho.

    Parameters
    ----------
    n : int
        Number of samples to draw.
    rho : float
        Pearson correlation of the underlying bivariate normal; must be in (-1, 1).
    rng : numpy.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray, shape (n, 2)
        Uniform samples (u1, u2) in [0,1]^2.
    """
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must be in (-1, 1), got {rho:.4f}")

    cov = np.array([[1.0, rho], [rho, 1.0]])
    z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
    # Transform to uniforms via standard normal CDF
    u = norm.cdf(z)  # shape (n, 2)
    return u.astype(np.float64)


def _sample_clayton_bivariate(
    n: int,
    theta: float,
    rng: Generator,
) -> np.ndarray:
    """Sample n bivariate uniform pairs from the standard Clayton copula
    with parameter theta > 0 using the conditional inversion method.

    Algorithm (Nelsen 2006):
      1. Draw u1 ~ Uniform(0, 1)
      2. Draw v1 ~ Uniform(0, 1)  (independent auxiliary)
      3. Set u2 = ((v1^(-theta/(1+theta)) - 1) * u1^(-theta) + 1)^(-1/theta)

    Parameters
    ----------
    n : int
        Number of samples.
    theta : float
        Clayton copula parameter; must be > 0.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray, shape (n, 2)
        Uniform samples.
    """
    if theta <= 0.0:
        raise ValueError(f"theta must be > 0 for Clayton copula, got {theta:.4f}")

    u1 = rng.uniform(0.0, 1.0, size=n)
    v1 = rng.uniform(0.0, 1.0, size=n)

    # Conditional inversion (Custom — paper's mirrored Clayton formulation)
    exponent = -theta / (1.0 + theta)
    inner = v1**exponent - 1.0
    u2 = (inner * u1 ** (-theta) + 1.0) ** (-1.0 / theta)

    # Clip numerical noise to [0, 1]
    u2 = np.clip(u2, 0.0, 1.0)
    return np.column_stack([u1, u2]).astype(np.float64)


def sample_mirrored_clayton_copula(
    n: int,
    theta: float,
    rng: Generator,
) -> np.ndarray:
    """Sample n bivariate uniform pairs from the mirrored (survival) Clayton
    copula with parameter theta > 0.

    The mirrored Clayton is obtained by applying the survival transform
    (u, v) -> (1-u, 1-v) to standard Clayton samples, which gives a copula
    with upper tail dependence (matching the paper's use of mirrored Clayton
    to capture market-credit stress co-movement in the upper loss tail).

    Parameters
    ----------
    n : int
        Number of samples.
    theta : float
        Mirrored Clayton parameter; must be > 0.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray, shape (n, 2)
        Uniform samples in [0,1]^2.
    """
    u_clayton = _sample_clayton_bivariate(n, theta, rng)
    # Survival (mirror) transform: upper-tail dependence
    u_mirrored = 1.0 - u_clayton
    return u_mirrored.astype(np.float64)


def sample_copula(
    n: int,
    family: Literal["gaussian", "mirrored_clayton"],
    param: float,
    rng: Generator,
) -> np.ndarray:
    """Dispatch function to sample from a named bivariate copula.

    Parameters
    ----------
    n : int
        Number of samples.
    family : str
        'gaussian' or 'mirrored_clayton'.
    param : float
        Copula parameter (rho for Gaussian, theta for mirrored Clayton).
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray, shape (n, 2)
        Bivariate uniform samples.
    """
    if family == "gaussian":
        return sample_gaussian_copula(n, param, rng)
    elif family == "mirrored_clayton":
        return sample_mirrored_clayton_copula(n, param, rng)
    else:
        raise ValueError(f"Unknown copula family: {family!r}. Use 'gaussian' or 'mirrored_clayton'.")
