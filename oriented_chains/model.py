r"""Exact computations for the chain model and the comparison models.

Every partition law used here is a Gibbs partition of the form

    P(B) = theta^k * prod_i m_i! s_{m_i} / (n! h_n(theta)),
    h_n(theta) = [z^n] exp(theta S(z)),   S(z) = sum_{m>=1} s_m z^m,

where B has k blocks of sizes m_1, ..., m_k.  The bivariate generating
function is exp(theta u S(z)), so that

    E[u^{K_n}] = h_n(theta u) / h_n(theta),
    E[K_n]     = theta [z^n] S e^{theta S} / h_n,
    P(K_n = k) = theta^k [z^n] S^k / k! / h_n,
    E[X_n(m)]  = theta s_m h_{n-m} / h_n         (X_n(m): number of blocks of size m),
    P(M_n <= m)= [z^n] exp(theta sum_{j<=m} s_j z^j) / h_n   (M_n: largest block).

The coefficients satisfy h_0 = 1 and q h_q = theta sum_{m=1}^q m s_m h_{q-m}.
All computations are exact up to floating-point rounding; they are done in
log scale, so that n can be large (n = 30 000 takes a few seconds).

Three families of weights are provided:

``"chain"``  s_m = 1 / binom(2m-2, m-1)
    The chain model: Ewens partition + uniform oriented hierarchy on each
    block, conditioned on every block being a chain.  The block weight is
    theta (m-1)! / C_{m-1} = theta m! s_m.
``"ewens"``  s_m = 1 / m
    The Ewens partition, which is also the partition of the (unconditioned)
    Ewens--Catalan model; then h_n = theta^{(n)} / n! and
    E[K_n] = sum_{i<n} theta / (theta + i).
``"comb"``   s_1 = 1, s_m = 2^{m-2} / binom(2m-2, m-1) for m >= 2
    Ewens--Catalan conditioned on every block being a comb (2^{m-2} of the
    C_{m-1} shapes are combs).  Used as a variant for real data.
"""
from __future__ import annotations

from functools import cached_property
from math import exp, lgamma, log
from typing import Iterable, Sequence

import numpy as np
from scipy.special import gammaln

KINDS = ("chain", "ewens", "comb")
RADIUS = {"chain": 4.0, "ewens": 1.0, "comb": 2.0}


def log_weights(kind: str, n: int) -> np.ndarray:
    """log s_m for m = 0, ..., n (log s_0 = -inf)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    m = np.arange(1, n + 1, dtype=float)
    if kind == "ewens":
        ls = -np.log(m)
    else:
        ls = -(gammaln(2 * m - 1) - 2 * gammaln(m))          # 1 / binom(2m-2, m-1)
        if kind == "comb":
            ls = ls + np.maximum(m - 2, 0) * log(2.0)
    out = np.full(n + 1, -np.inf)
    out[1:] = ls
    return out


def _lse(v: np.ndarray) -> float:
    """log(sum(exp(v))), with -inf for an empty or all -inf vector."""
    if v.size == 0:
        return -np.inf
    top = v.max()
    if top == -np.inf:
        return -np.inf
    return float(top + np.log(np.exp(v - top).sum()))


def log_coefficients(log_s: np.ndarray, theta: float, n: int) -> np.ndarray:
    """log h_q(theta), q = 0..n, from h_0 = 1 and q h_q = theta sum_m m s_m h_{q-m}."""
    if theta <= 0:
        raise ValueError("theta must be positive")
    lms = np.log(np.arange(len(log_s), dtype=float).clip(min=1)) + log_s     # log(m s_m)
    lh = np.empty(n + 1)
    lh[0] = 0.0
    lt = log(theta)
    for q in range(1, n + 1):
        lh[q] = lt - log(q) + _lse(lms[1:q + 1] + lh[:q][::-1])
    return lh


def _log_convolution_at(la: np.ndarray, lb: np.ndarray, q: int) -> float:
    """log sum_{j=1}^{q} a_j b_{q-j} for arrays given in log scale."""
    return _lse(la[1:q + 1] + lb[:q][::-1])


class GibbsPartition:
    """Exact laws of a Gibbs partition of {1, ..., n} (see the module docstring).

    >>> model = GibbsPartition(75, 1.576, "chain")
    >>> round(model.mean_blocks(), 2)
    21.0
    """

    def __init__(self, n: int, theta: float, kind: str = "chain"):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.theta, self.kind = int(n), float(theta), kind
        self.log_s = log_weights(kind, self.n)
        self.log_h = log_coefficients(self.log_s, self.theta, self.n)

    # ------------------------------------------------------------------ K_n
    @cached_property
    def _log_A(self) -> np.ndarray:
        """log A_q, A_q = [z^q] S e^{theta S} = sum_j s_j h_{q-j}, q = 0..n."""
        la = np.full(self.n + 1, -np.inf)
        for q in range(1, self.n + 1):
            la[q] = _log_convolution_at(self.log_s, self.log_h, q)
        return la

    def mean_blocks(self) -> float:
        """E[K_n]."""
        return exp(log(self.theta) + self._log_A[self.n] - self.log_h[self.n])

    def var_blocks(self) -> float:
        """Var(K_n), from E[K_n(K_n - 1)] = theta^2 [z^n] S^2 e^{theta S} / h_n."""
        lb = _log_convolution_at(self.log_s, self._log_A, self.n)
        m = self.mean_blocks()
        return exp(2 * log(self.theta) + lb - self.log_h[self.n]) + m - m * m

    def blocks_law(self, tol: float = 1e-17) -> np.ndarray:
        """Exact law of K_n: an array p with p[k] = P(K_n = k), k = 0..kmax.

        Uses the rows g_k(q) = [z^q] S^k / k!, computed by
        q g_k(q) = sum_j j s_j g_{k-1}(q - j), rescaled by a saddle-point radius
        and renormalised row by row.  Rows are computed until the probabilities
        fall below ``tol`` times their maximum (beyond the mode).
        """
        n, theta = self.n, self.theta
        rho = _scaling_radius(self.log_s, theta, n, RADIUS[self.kind])
        q = np.arange(n + 1, dtype=float)
        lms = np.log(q.clip(min=1)) + self.log_s + q * log(rho)
        a = np.exp(lms)                                 # m s_m rho^m
        a[0] = 0.0
        row = np.zeros(n + 1)
        row[0] = 1.0                                    # g_0 = delta_0
        log_scale, lt, top, previous = 0.0, log(theta), -np.inf, -np.inf
        out = [0.0]                                     # P(K_n = 0) = 0 for n >= 1
        for k in range(1, n + 1):
            row = np.convolve(a, row)[:n + 1]
            row[1:] /= q[1:]
            row[0] = 0.0
            mx = row.max()
            if mx <= 0:
                break
            row /= mx
            log_scale += log(mx)
            if row[n] > 0:
                lp = k * lt + log_scale + log(row[n]) - n * log(rho) - self.log_h[n]
            else:
                lp = -np.inf
            out.append(exp(lp) if lp > -745 else 0.0)
            top = max(top, lp)
            if lp < previous and lp < top + log(tol):  # beyond the mode and negligible
                break
            previous = lp
        return np.array(out)

    # ----------------------------------------------------------- block sizes
    def expected_block_counts(self) -> np.ndarray:
        """E[X_n(m)] for m = 0..n (entry 0 is 0)."""
        m = np.arange(1, self.n + 1)
        out = np.zeros(self.n + 1)
        out[1:] = np.exp(log(self.theta) + self.log_s[1:] + self.log_h[self.n - m] - self.log_h[self.n])
        return out

    def block_count_law(self, m: int) -> np.ndarray:
        """Exact law of X_n(m): p[r] = P(X_n(m) = r), r = 0..n//m."""
        if not 1 <= m <= self.n:
            raise ValueError("1 <= m <= n required")
        ls = self.log_s.copy()
        ls[m] = -np.inf
        lh_m = log_coefficients(ls, self.theta, self.n)   # [z^q] exp(theta (S - s_m z^m))
        r = np.arange(self.n // m + 1)
        lp = (r * (log(self.theta) + self.log_s[m]) - gammaln(r + 1)
              + lh_m[self.n - r * m] - self.log_h[self.n])
        return np.exp(lp)

    def max_block_cdf(self, m) -> np.ndarray | float:
        """P(M_n <= m), for an integer m or an array of integers."""
        ms = np.atleast_1d(np.asarray(m, dtype=int))
        out = np.empty(len(ms))
        for i, mm in enumerate(ms):
            if mm <= 0:
                out[i] = 0.0
            elif mm >= self.n:
                out[i] = 1.0
            else:
                ls = self.log_s.copy()
                ls[mm + 1:] = -np.inf
                lh_t = _log_coefficients_truncated(ls, self.theta, self.n, mm)
                out[i] = exp(lh_t - self.log_h[self.n])
        return out if np.ndim(m) else float(out[0])

    def max_block_law(self) -> np.ndarray:
        """Law of M_n: p[m] = P(M_n = m), m = 0..n.  Cost O(n^3); meant for n <= a few hundred."""
        cdf = self.max_block_cdf(np.arange(self.n + 1))
        return np.diff(cdf, prepend=0.0)

    # ------------------------------------------------------------ sampling
    def block_size_probabilities(self, q: int | None = None) -> np.ndarray:
        """p_q(m) = theta m s_m h_{q-m} / (q h_q), m = 0..q: size of the block of a given element."""
        q = self.n if q is None else q
        m = np.arange(1, q + 1)
        p = np.zeros(q + 1)
        p[1:] = np.exp(log(self.theta) + np.log(m) + self.log_s[1:q + 1]
                       + self.log_h[q - m] - log(q) - self.log_h[q])
        return p

    # ------------------------------------------------------------ likelihood
    def partition_loglik(self, sizes: Sequence[int]) -> float:
        """log P(B) for a set partition B with the given block sizes."""
        sizes = list(sizes)
        if sum(sizes) != self.n:
            raise ValueError("the block sizes must add up to n")
        return (len(sizes) * log(self.theta) + sum(lgamma(m + 1) + self.log_s[m] for m in sizes)
                - lgamma(self.n + 1) - self.log_h[self.n])

    def log_acceptance_probability(self) -> float:
        """log P(yes): probability that one pass of steps 1-2 passes the test of step 3.

        Equal to log(n! h_n / theta^{(n)}).  Meaningful for ``"chain"`` and ``"comb"``.
        """
        n, t = self.n, self.theta
        return lgamma(n + 1) + self.log_h[n] - (lgamma(t + n) - lgamma(t))


def _log_coefficients_truncated(log_s: np.ndarray, theta: float, n: int, mmax: int) -> float:
    """log [z^n] exp(theta sum_{j<=mmax} s_j z^j), in O(n mmax)."""
    lms = np.log(np.arange(mmax + 1, dtype=float).clip(min=1)) + log_s[:mmax + 1]
    lh = np.empty(n + 1)
    lh[0] = 0.0
    lt = log(theta)
    for q in range(1, n + 1):
        j = min(q, mmax)
        lh[q] = lt - log(q) + _lse(lms[1:j + 1] + lh[q - j:q][::-1])
    return float(lh[n])


def _scaling_radius(log_s: np.ndarray, theta: float, n: int, radius: float) -> float:
    """rho in (0, radius] with theta sum_{j<=n} j s_j rho^j = n (or radius if impossible)."""
    j = np.arange(1, n + 1, dtype=float)
    base = log(theta) + np.log(j) + log_s[1:]

    def f(lr: float) -> float:
        return _lse(base + j * lr) - log(n)

    hi = log(radius)
    if f(hi) <= 0:
        return radius
    lo = hi - 1.0
    while f(lo) > 0:
        lo -= 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return exp((lo + hi) / 2)


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def mean_blocks(n: int, theta: float, kind: str = "chain") -> float:
    return GibbsPartition(n, theta, kind).mean_blocks()


def var_blocks(n: int, theta: float, kind: str = "chain") -> float:
    return GibbsPartition(n, theta, kind).var_blocks()


def acceptance_probability(n: int, theta: float, kind: str = "chain") -> float:
    return exp(GibbsPartition(n, theta, kind).log_acceptance_probability())


def ewens_mean_blocks(n: int, theta: float) -> float:
    """Closed form E[K_n] = sum_{i=0}^{n-1} theta / (theta + i) of the Ewens partition."""
    i = np.arange(n)
    return float(np.sum(theta / (theta + i)))


def size_profile(sizes: Iterable[int], n: int) -> np.ndarray:
    """Observed number of blocks of each size m = 0..n."""
    out = np.zeros(n + 1, dtype=int)
    for m in sizes:
        out[m] += 1
    return out
