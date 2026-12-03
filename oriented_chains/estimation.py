"""Maximum-likelihood estimation of theta from one observed hierarchy.

In the chain model, the likelihood of a hierarchy with k blocks on n
variables is L(theta) = theta^k prod_i s_{m_i} / (n! h_n(theta)), so that

    d/dtheta log L = (k - E_theta[K_n]) / theta.

For 1 < k < n the maximum is unique and solves E_theta[K_n] = k; it depends on
the data only through (n, k).  The Fisher information for log(theta) is
Var_theta(K_n), which gives an approximate standard error of log(theta_hat).
The same holds for the Ewens partition (s_m = 1/m) and for the comb variant.

Note: several hierarchies built on nested subsets of the same variables are
not independent observations; their likelihoods must not be multiplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt

from scipy.stats import norm

from .model import GibbsPartition


@dataclass
class ThetaEstimate:
    n: int
    k: int
    kind: str
    theta: float
    se_log_theta: float
    ci_low: float
    ci_high: float
    level: float

    def __str__(self) -> str:
        return (f"theta_hat = {self.theta:.4g} ({self.kind}, n={self.n}, k={self.k}), "
                f"{100 * self.level:.0f}% CI [{self.ci_low:.3g}, {self.ci_high:.3g}]")


def mle_theta(n: int, k: int, kind: str = "chain", tol: float = 1e-10) -> float:
    """theta_hat solving E_theta[K_n] = k (bisection on log theta)."""
    if n < 2 or not 1 < k < n:
        raise ValueError("need n >= 2 and 1 < k < n (otherwise the maximum is at 0 or infinity)")
    f = lambda c: GibbsPartition(n, exp(c), kind).mean_blocks() - k
    lo, hi = -5.0, 5.0
    while f(lo) > 0:
        lo -= 5.0
    while f(hi) < 0:
        hi += 5.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return exp((lo + hi) / 2)


def estimate_theta(n: int, k: int, kind: str = "chain", level: float = 0.95) -> ThetaEstimate:
    """MLE of theta with a Wald confidence interval on log(theta)."""
    theta = mle_theta(n, k, kind)
    se = 1 / sqrt(GibbsPartition(n, theta, kind).var_blocks())
    zq = norm.ppf(0.5 + level / 2)
    return ThetaEstimate(n, k, kind, theta, se, theta * exp(-zq * se), theta * exp(zq * se), level)


def max_partition_loglik(sizes, kind: str = "chain") -> tuple:
    """(theta_hat, maximal log-likelihood of the observed block sizes) for one model."""
    sizes = list(sizes)
    n, k = sum(sizes), len(sizes)
    theta = mle_theta(n, k, kind)
    return theta, GibbsPartition(n, theta, kind).partition_loglik(sizes)
