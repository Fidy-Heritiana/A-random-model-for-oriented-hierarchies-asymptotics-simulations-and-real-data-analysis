"""Validation of the samplers.

1. n = 8: the defining experiment (steps 1-3, rejection) and the exact
   recursive sampler give the same laws of K_n and M_n as the exact formulas.
2. n = 500: exact sampler vs exact laws; H_n = M_n - 1 on every sample.
3. The experiment without the test (Ewens--Catalan) has about theta log n blocks.

Outputs results/simulation_check.md.
"""
import numpy as np
from _common import markdown_table, write
from scipy.stats import chisquare

import oriented_chains as oc


def chi2_pvalue(samples, law, R):
    obs = np.bincount(samples, minlength=len(law))[:len(law)]
    ex = np.asarray(law) * R
    keep = ex > 5
    o = np.append(obs[keep], R - obs[keep].sum())
    e = np.append(ex[keep], R - ex[keep].sum())
    if e[-1] < 1:                       # no mass left outside the kept cells
        o[-2] += o[-1]
        o, e = o[:-1], e[:-1]
    return chisquare(o, e * o.sum() / e.sum()).pvalue


lines = ["# Validation of the samplers", ""]
rng = np.random.default_rng(2026)

# 1. n = 8 ---------------------------------------------------------------------
n, theta, R = 8, 1.576, 20000
g = oc.GibbsPartition(n, theta)
lawK, lawM = g.blocks_law(), g.max_block_law()
rej, tries = [], 0
for _ in range(R):
    h, t = oc.chain_hierarchy_by_rejection(n, theta, rng)
    rej.append(h)
    tries += t
exa = [oc.chain_hierarchy(n, theta, rng, g) for _ in range(R)]
rows = []
for name, sample in (("rejection (steps 1-3)", rej), ("exact recursive sampler", exa)):
    K = np.array([len(h) for h in sample])
    M = np.array([max(oc.size(b) for b in h) for h in sample])
    rows.append([name, f"{K.mean():.4f}", f"{chi2_pvalue(K, lawK, R):.3f}", f"{M.mean():.4f}", f"{chi2_pvalue(M, lawM, R):.3f}"])
rows.append(["exact law", f"{g.mean_blocks():.4f}", "", f"{(np.arange(len(lawM)) * lawM).sum():.4f}", ""])
lines += [f"## n = {n}, theta = {theta}, {R} samples per method", "",
          f"Observed acceptance rate of the test: {R / tries:.4f}; exact value n! h_n / theta^(n) = {oc.acceptance_probability(n, theta):.4f}.", "",
          markdown_table(["method", "mean K", "chi2 p-value (law of K)", "mean M", "chi2 p-value (law of M)"], rows), ""]

# 2. n = 500 -------------------------------------------------------------------
n, theta, R = 500, 1.0, 5000
g = oc.GibbsPartition(n, theta)
lawK = g.blocks_law()
sample = [oc.chain_hierarchy(n, theta, rng, g) for _ in range(R)]
K = np.array([len(h) for h in sample])
M = np.array([max(oc.size(b) for b in h) for h in sample])
H = np.array([max(oc.height(b) for b in h) for h in sample])
assert all(oc.is_chain(b) for h in sample for b in h)
ms = np.array([20, 30, 40, 50])
emp = [(M <= m).mean() for m in ms]
lines += [f"## n = {n}, theta = {theta}, {R} samples of the exact sampler", "",
          f"- mean of K: {K.mean():.3f} (exact {g.mean_blocks():.3f}); variance {K.var(ddof=1):.3f} (exact {g.var_blocks():.3f}); "
          f"chi2 p-value for the law of K: {chi2_pvalue(K, lawK, R):.3f}",
          f"- H_n = M_n - 1 on every sample: {bool(np.all(H == M - 1))}",
          "- P(M_n <= m), empirical vs exact: " + ", ".join(f"m={m}: {e:.3f} vs {x:.3f}" for m, e, x in zip(ms, emp, g.max_block_cdf(ms))), ""]

# 3. without the test ---------------------------------------------------------------
rows = []
for n in (100, 1000):
    Ks, chains = [], 0
    for _ in range(2000):
        h = oc.ewens_catalan_hierarchy(n, theta, rng)
        Ks.append(len(h))
        chains += all(oc.is_chain(b) for b in h)
    rows.append([n, f"{np.mean(Ks):.3f}", f"{oc.ewens_mean_blocks(n, theta):.3f}", f"{oc.mean_blocks(n, theta):.3f}",
                 f"{chains}/2000", f"10^{oc.GibbsPartition(n, theta).log_acceptance_probability() / np.log(10):.1f}"])
lines += ["## Without the test (Ewens--Catalan), theta = 1, 2000 samples", "",
          "The partition is an Ewens partition: about theta log n blocks, against n^(3/5) in the chain model.", "",
          markdown_table(["n", "mean K, simulated", "Ewens exact", "chain model exact", "samples made of chains only", "P(yes) exact"], rows), ""]
write("simulation_check.md", "\n".join(lines))
