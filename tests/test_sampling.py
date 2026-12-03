import numpy as np
from scipy.stats import chisquare

import oriented_chains as oc


def chi2_p(samples, law):
    R = len(samples)
    obs = np.bincount(samples, minlength=len(law))[:len(law)]
    keep = law * R > 5
    o = np.append(obs[keep], R - obs[keep].sum())
    e = np.append(law[keep] * R, R - law[keep].sum() * R)
    if e[-1] < 1:                       # no mass left outside the kept cells
        o[-2] += o[-1]
        o, e = o[:-1], e[:-1]
    return chisquare(o, e * o.sum() / e.sum()).pvalue


def test_chain_hierarchy_structure():
    h = oc.chain_hierarchy(200, 1.5, rng=1)
    assert sorted(v for b in h for v in oc.leaves(b)) == list(range(1, 201))
    assert all(oc.is_chain(b) for b in h)
    assert max(oc.height(b) for b in h) == max(oc.size(b) for b in h) - 1


def test_exact_sampler_law_of_K():
    n, theta = 60, 1.2
    g = oc.GibbsPartition(n, theta)
    rng = np.random.default_rng(3)
    K = np.array([len(oc.chain_block_sizes(n, theta, rng, g)) for _ in range(20000)])
    assert chi2_p(K, g.blocks_law()) > 1e-3


def test_rejection_sampler_agrees():
    n, theta = 6, 1.0
    g = oc.GibbsPartition(n, theta)
    rng = np.random.default_rng(4)
    K = np.array([len(oc.chain_hierarchy_by_rejection(n, theta, rng)[0]) for _ in range(5000)])
    assert chi2_p(K, g.blocks_law()) > 1e-3


def test_uniform_tree_is_uniform():
    # 3 variables: N_3 = 3! * C_2 = 12 hierarchies, each with probability 1/12
    rng = np.random.default_rng(5)
    counts = {}
    for _ in range(24000):
        t = oc.uniform_tree([1, 2, 3], rng)
        counts[t] = counts.get(t, 0) + 1
    assert len(counts) == 12
    assert chisquare(list(counts.values())).pvalue > 1e-3


def test_ewens_partition_mean():
    rng = np.random.default_rng(6)
    K = [len(oc.ewens_partition(100, 2.0, rng)) for _ in range(4000)]
    assert abs(np.mean(K) - oc.ewens_mean_blocks(100, 2.0)) < 0.15
