r"""Asymptotic formulas of the chain model (theta fixed, n -> infinity).

Notation: S(z) = sum_{m>=1} z^m / binom(2m-2, m-1), radius of convergence 4,
z_n the saddle point (theta z S'(z) = n), Delta_n = 1 - z_n / 4 and
Delta_0 = (3 pi theta / n)^{2/5} ~ Delta_n.

* Mean:      E[K_n] = C1 n^{3/5} - (2/5)(3 pi theta)^{4/5} n^{1/5} + 4 theta/3 + 1/5 + o(1),
             C1 = (2/3)(3 pi theta)^{2/5}.
* Variance:  Var(K_n) = (2/5) C1 n^{3/5} - (8/25)(3 pi theta)^{4/5} n^{1/5} + 4 theta/3 + o(1),
             and (K_n - E K_n) / sd(K_n) -> N(0, 1).
* Blocks of fixed size m: X_n(m) -> Poisson(theta 4^m / binom(2m-2, m-1));
             mu_{n,m} = theta z_n^m / binom(2m-2, m-1) is the accurate parameter at finite n.
* Largest block: P(Delta_n M_n - y_n <= x) -> exp(-e^{-x}) (Gumbel), with
             y_n = (3/5) log n + (1/2) log((3/5) log n) + log lambda_theta,
             lambda_theta = 4 sqrt(pi) theta (3 pi theta)^{-3/5};
             M_n ~ C3 n^{2/5} log n, C3 = (3/5)(3 pi theta)^{-2/5}.
* Maximal height: H_n = M_n - 1 (every block is a chain).
"""
from __future__ import annotations

from math import exp, log, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


# ---------------------------------------------------------------------------
# The series S
# ---------------------------------------------------------------------------

def S(z):
    """S(z) = 4z/(4-z) + 4 z^{3/2} arcsin(sqrt(z)/2) / (4-z)^{3/2}, for 0 <= z < 4."""
    z = np.asarray(z, dtype=float)
    return 4 * z / (4 - z) + 4 * z ** 1.5 * np.arcsin(np.sqrt(z) / 2) / (4 - z) ** 1.5


def S_prime(z):
    """S'(z) = (16 + 2z)/(4-z)^2 + 24 sqrt(z) arcsin(sqrt(z)/2) / (4-z)^{5/2}."""
    z = np.asarray(z, dtype=float)
    return (16 + 2 * z) / (4 - z) ** 2 + 24 * np.sqrt(z) * np.arcsin(np.sqrt(z) / 2) / (4 - z) ** 2.5


def S_tail(m: int, z: float) -> float:
    """R_m(z) = sum_{j>m} z^j / binom(2j-2, j-1) = S(z) - (partial sum up to m)."""
    j = np.arange(1, m + 1, dtype=float)
    partial = np.exp(j * log(z) - (gammaln(2 * j - 1) - 2 * gammaln(j))).sum()
    return float(S(z) - partial)


# ---------------------------------------------------------------------------
# Saddle point and constants
# ---------------------------------------------------------------------------

def saddle_point(n: float, theta: float) -> float:
    """z_n in (0, 4), the unique solution of theta z S'(z) = n."""
    f = lambda d: theta * (4 - 4 * d) * float(S_prime(4 - 4 * d)) - n     # in terms of Delta
    return 4 * (1 - brentq(f, 1e-12, 1 - 1e-15, xtol=1e-15, rtol=1e-14))


def delta_n(n: float, theta: float) -> float:
    """Delta_n = 1 - z_n / 4 (exact saddle point)."""
    return 1 - saddle_point(n, theta) / 4


def delta_0(n: float, theta: float) -> float:
    """First-order approximation Delta_0 = (3 pi theta / n)^{2/5} of Delta_n."""
    return (3 * pi * theta / n) ** 0.4


def C1(theta: float) -> float:
    return (2 / 3) * (3 * pi * theta) ** 0.4


def C3(theta: float) -> float:
    return 0.6 * (3 * pi * theta) ** -0.4


def lambda_theta(theta: float) -> float:
    return 4 * sqrt(pi) * theta * (3 * pi * theta) ** -0.6


# ---------------------------------------------------------------------------
# Number of blocks
# ---------------------------------------------------------------------------

def mean_blocks(n: float, theta: float, terms: int = 2) -> float:
    """Expansion of E[K_n] with 1, 2 or 3 terms (terms=2 is the theorem, terms=3 adds the constant)."""
    a = 3 * pi * theta
    out = C1(theta) * n ** 0.6
    if terms >= 2:
        out -= 0.4 * a ** 0.8 * n ** 0.2
    if terms >= 3:
        out += 4 * theta / 3 + 0.2
    return out


def var_blocks(n: float, theta: float, terms: int = 1) -> float:
    """Expansion of Var(K_n) with 1 term ((2/5) C1 n^{3/5}) or 3 terms."""
    a = 3 * pi * theta
    out = 0.4 * C1(theta) * n ** 0.6
    if terms >= 3:
        out += -(8 / 25) * a ** 0.8 * n ** 0.2 + 4 * theta / 3
    return out


def log_h(n: float, theta: float) -> float:
    """Expansion of log h_n(theta) = log [z^n] exp(theta S(z)), error O(n^{-1/5})."""
    a = 3 * pi * theta
    c = 4 * theta / 3 - 0.5 * log(15 * pi ** 2 * theta) + 0.7 * log(a)
    return -n * log(4) + (5 / 3) * a ** 0.4 * n ** 0.6 - 0.5 * a ** 0.8 * n ** 0.2 - 0.7 * log(n) + c


# ---------------------------------------------------------------------------
# Block sizes
# ---------------------------------------------------------------------------

def _log_s(m):
    m = np.asarray(m, dtype=float)
    return -(gammaln(2 * m - 1) - 2 * gammaln(m))


def poisson_parameter(m, theta: float, n: float | None = None):
    """mu_{n,m} = theta z_n^m s_m if n is given, else the limit mu_m = theta 4^m s_m."""
    z = 4.0 if n is None else saddle_point(n, theta)
    return theta * np.exp(np.asarray(m, dtype=float) * log(z) + _log_s(m))


def gumbel_centering(n: float, theta: float) -> float:
    """y_n = (3/5) log n + (1/2) log((3/5) log n) + log lambda_theta."""
    return 0.6 * log(n) + 0.5 * log(0.6 * log(n)) + log(lambda_theta(theta))


def max_block_cdf(m, n: float, theta: float, exact_saddle: bool = True):
    """Gumbel approximation of P(M_n <= m): exp(-exp(-(Delta m - y_n)))."""
    d = delta_n(n, theta) if exact_saddle else delta_0(n, theta)
    x = d * np.asarray(m, dtype=float) - gumbel_centering(n, theta)
    return np.exp(-np.exp(-x))


def max_block_cdf_tail(m: int, n: float, theta: float) -> float:
    """Sharper approximation P(M_n <= m) ~ exp(-theta R_m(z_n))."""
    return exp(-theta * S_tail(m, saddle_point(n, theta)))


def max_block_scale(n: float, theta: float) -> float:
    """First-order size of the largest block, C3 n^{2/5} log n."""
    return C3(theta) * n ** 0.4 * log(n)
