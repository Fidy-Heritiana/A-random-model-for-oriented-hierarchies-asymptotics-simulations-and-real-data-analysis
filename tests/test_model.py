"""Exact laws checked against brute-force enumeration and known values."""
from fractions import Fraction
from math import comb, factorial

import numpy as np
import pytest

import oriented_chains as oc


def set_partitions(elements):
    if not elements:
        yield []
        return
    first, rest = elements[0], elements[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def catalan(k):
    return comb(2 * k, k) // (k + 1)


BLOCK_WEIGHT = {  # weight of a block of size m, divided by theta
    "chain": lambda m: Fraction(factorial(m - 1), catalan(m - 1)),
    "ewens": lambda m: Fraction(factorial(m - 1)),
    "comb": lambda m: Fraction(factorial(m - 1) * 2 ** max(m - 2, 0), catalan(m - 1)),
}


@pytest.mark.parametrize("kind", ["chain", "ewens", "comb"])
@pytest.mark.parametrize("n", [1, 2, 5, 7])
def test_laws_match_enumeration(kind, n):
    theta = Fraction(3, 2)
    lawK, lawM, Z = {}, {}, Fraction(0)
    for p in set_partitions(list(range(n))):
        w = theta ** len(p)
        for b in p:
            w *= BLOCK_WEIGHT[kind](len(b))
        Z += w
        lawK[len(p)] = lawK.get(len(p), 0) + w
        m = max(map(len, p))
        lawM[m] = lawM.get(m, 0) + w
    g = oc.GibbsPartition(n, 1.5, kind)
    assert factorial(n) * np.exp(g.log_h[n]) == pytest.approx(float(Z), rel=1e-12)
    K, M = g.blocks_law(), g.max_block_law()
    for k in range(n + 1):
        assert (K[k] if k < len(K) else 0.0) == pytest.approx(float(lawK.get(k, 0) / Z), abs=1e-13)
        assert M[k] == pytest.approx(float(lawM.get(k, 0) / Z), abs=1e-13)
    mean = float(sum(k * v for k, v in lawK.items()) / Z)
    var = float(sum(k * k * v for k, v in lawK.items()) / Z) - mean ** 2
    assert g.mean_blocks() == pytest.approx(mean, rel=1e-12)
    assert g.var_blocks() == pytest.approx(var, rel=1e-9, abs=1e-12)


def test_n3_example():
    # n = 3, theta = 1: the five partitions become equiprobable, P(yes) = 5/6
    g = oc.GibbsPartition(3, 1.0)
    assert g.blocks_law() == pytest.approx([0, 0.2, 0.6, 0.2])
    assert oc.acceptance_probability(3, 1.0) == pytest.approx(5 / 6)


def test_ewens_closed_form():
    for n, theta in ((10, 0.5), (75, 9.335), (500, 2.0)):
        assert oc.mean_blocks(n, theta, "ewens") == pytest.approx(oc.ewens_mean_blocks(n, theta), rel=1e-10)


def test_article_values():
    g = oc.GibbsPartition(1000, 1.0)
    assert g.mean_blocks() == pytest.approx(95.539, abs=1e-3)
    assert g.var_blocks() == pytest.approx(35.393, abs=1e-3)
    E = g.expected_block_counts()
    assert (E[1], E[3], E[30]) == pytest.approx((3.437, 6.766, 0.395), abs=1e-3)
    assert oc.GibbsPartition(3000, 1.0).max_block_cdf([60, 80, 100]) == pytest.approx([0.206, 0.791, 0.966], abs=1e-3)
    assert oc.acceptance_probability(8, 1.576) == pytest.approx(0.20, abs=0.01)


def test_law_of_K_and_block_counts_are_consistent():
    g = oc.GibbsPartition(400, 1.3)
    K = g.blocks_law()
    k = np.arange(len(K))
    assert K.sum() == pytest.approx(1, abs=1e-12)
    assert (k * K).sum() == pytest.approx(g.mean_blocks(), rel=1e-10)
    assert (k * k * K).sum() - (k * K).sum() ** 2 == pytest.approx(g.var_blocks(), rel=1e-7)
    E = g.expected_block_counts()
    assert E.sum() == pytest.approx(g.mean_blocks(), rel=1e-10)
    assert (np.arange(len(E)) * E).sum() == pytest.approx(400, rel=1e-10)
    for m in (1, 4, 20):
        law = g.block_count_law(m)
        assert law.sum() == pytest.approx(1, abs=1e-12)
        assert (np.arange(len(law)) * law).sum() == pytest.approx(E[m], rel=1e-9)


def test_block_size_probabilities_sum_to_one():
    g = oc.GibbsPartition(300, 0.7)
    for q in (1, 2, 50, 300):
        assert g.block_size_probabilities(q).sum() == pytest.approx(1, abs=1e-12)


def test_large_n_is_stable():
    g = oc.GibbsPartition(20000, 1.0)
    assert np.isfinite(g.log_h[-1])
    assert 0 < g.mean_blocks() < 20000
