"""Number of blocks K_n: exact moments vs asymptotics, exact law vs normal law, simulation.

Outputs results/number_of_blocks.md, results/figures/mean_blocks.png,
results/figures/law_K1000.png.
"""
import numpy as np
from _common import AQUA, BLUE, INK2, ORANGE, FIGURES, markdown_table, style, write
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import oriented_chains as oc
from oriented_chains import asymptotics as A

THETA = 1.0
style(plt)
lines = ["# Number of blocks $K_n$ (chain model, theta = 1)", ""]

# 1. exact moments vs expansions -------------------------------------------
rows = []
for n in (100, 300, 1000, 3000):
    g = oc.GibbsPartition(n, THETA)
    rows.append([n, f"{g.mean_blocks():.3f}", f"{A.mean_blocks(n, THETA, 1):.3f}", f"{A.mean_blocks(n, THETA, 2):.3f}",
                 f"{A.mean_blocks(n, THETA, 3):.3f}", f"{g.var_blocks():.3f}", f"{A.var_blocks(n, THETA, 1):.3f}",
                 f"{A.var_blocks(n, THETA, 3):.3f}"])
lines += ["## Exact mean and variance vs the asymptotic expansions", "",
          "C1 n^{3/5} is the first-order term; 'theorem' adds -(2/5)(3 pi theta)^{4/5} n^{1/5}; "
          "'3 terms' adds the constant 4 theta/3 + 1/5 (mean) or uses (2/5) C1 n^{3/5} - (8/25)(3 pi theta)^{4/5} n^{1/5} + 4 theta/3 (variance).", "",
          markdown_table(["n", "E[K_n] exact", "C1 n^{3/5}", "theorem", "3 terms", "Var exact", "(2/5) C1 n^{3/5}", "3 terms"], rows), ""]

# 2. mean as a function of n ------------------------------------------------
ns = np.unique(np.geomspace(10, 3000, 30).astype(int))
exact = [oc.GibbsPartition(int(n), THETA).mean_blocks() for n in ns]
ewens = [oc.ewens_mean_blocks(int(n), THETA) for n in ns]
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(ns, exact, color=BLUE, label="chain model, exact")
ax.plot(ns, A.C1(THETA) * ns ** 0.6, color=BLUE, ls="--", lw=1.5, label=r"$C_1 n^{3/5}$")
ax.plot(ns, ewens, color=ORANGE, label=r"Ewens–Catalan (no test), exact $\approx\theta\log n$")
ax.set_xlabel("number of variables $n$")
ax.set_ylabel(r"$E[K_n]$")
ax.set_title(r"Mean number of blocks, $\theta=1$", loc="left")
ax.legend(loc="upper left")
fig.savefig(FIGURES / "mean_blocks.png")
plt.close(fig)

# 3. exact law of K_1000, normal law, simulation -------------------------------
n = 1000
g = oc.GibbsPartition(n, THETA)
law = g.blocks_law()
k = np.arange(len(law))
mean, sd = g.mean_blocks(), g.var_blocks() ** 0.5
cdf_exact = np.cumsum(law)
kolmogorov = np.max(np.abs(cdf_exact - norm.cdf(k + 0.5, mean, sd)))
skew = np.sum((k - mean) ** 3 * law) / sd ** 3
rng = np.random.default_rng(2026)
R = 4000
sim = np.array([len(oc.chain_block_sizes(n, THETA, rng, g)) for _ in range(R)])
freq = np.bincount(sim, minlength=len(law))[:len(law)] / R
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.vlines(k, 0, law, color=BLUE, lw=2, label="exact law")
xs = np.linspace(k[law > 1e-6].min(), k[law > 1e-6].max(), 300)
ax.plot(xs, norm.pdf(xs, mean, sd), color=ORANGE, lw=1.6, label="normal density, same mean and sd")
ax.plot(k[freq > 0], freq[freq > 0], "o", color=AQUA, ms=4, label=f"exact sampler, {R} samples")
ax.set_xlim(70, 125)
ax.set_xlabel("$k$")
ax.set_ylabel(r"$P(K_{1000}=k)$")
ax.set_title(r"Law of $K_{1000}$, $\theta=1$", loc="left")
ax.legend(loc="upper left")
fig.savefig(FIGURES / "law_K1000.png")
plt.close(fig)
lines += ["## Law of K_1000", "",
          f"Exact: mean {mean:.3f}, sd {sd:.3f}, skewness {skew:.3f}; Kolmogorov distance to the normal law {kolmogorov:.4f}.",
          f"Exact sampler ({R} samples): mean {sim.mean():.3f}, sd {sim.std(ddof=1):.3f}.", "",
          "![mean](figures/mean_blocks.png)", "", "![law](figures/law_K1000.png)", ""]
write("number_of_blocks.md", "\n".join(lines))
