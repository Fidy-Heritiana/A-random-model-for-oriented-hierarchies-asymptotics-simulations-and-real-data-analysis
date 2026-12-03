"""Block sizes: Poisson law of the small blocks, Gumbel law of the largest block (= height + 1).

Outputs results/block_sizes.md and results/figures/largest_block.png.
"""
import numpy as np
from _common import AQUA, BLUE, INK2, ORANGE, FIGURES, markdown_table, style, write
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import poisson

import oriented_chains as oc
from oriented_chains import asymptotics as A

THETA = 1.0
style(plt)
lines = ["# Block sizes (chain model, theta = 1)", ""]


def tv(p, mu):
    """Total variation distance between the law p (array on 0..len-1) and Poisson(mu)."""
    r = np.arange(len(p))
    return 0.5 * (np.abs(p - poisson.pmf(r, mu)).sum() + poisson.sf(len(p) - 1, mu))


# 1. Poisson law of X_n(m) ---------------------------------------------------
rows = []
for n, ms in ((1000, (1, 3, 30)), (3000, (3, 10, 30))):
    g = oc.GibbsPartition(n, THETA)
    E = g.expected_block_counts()
    D0 = A.delta_0(n, THETA)
    for m in ms:
        law = g.block_count_law(m)
        mu_n = float(A.poisson_parameter(m, THETA, n))
        mu_inf = float(A.poisson_parameter(m, THETA))
        mu_cr = 4 * np.sqrt(np.pi) * THETA * np.sqrt(m) * np.exp(-m * D0)
        rows.append([n, m, f"{E[m]:.3f}", f"{mu_n:.3f} ({tv(law, mu_n):.4f})", f"{mu_inf:.3f} ({tv(law, mu_inf):.3f})",
                     f"{mu_cr:.3f} ({tv(law, mu_cr):.3f})"])
lines += ["## Blocks of size m: exact law of X_n(m) vs Poisson laws", "",
          "In brackets: total variation distance between the exact law of X_n(m) and the Poisson law. "
          "mu_{n,m} = theta z_n^m / binom(2m-2, m-1) (exact saddle point z_n), mu_m = theta 4^m / binom(2m-2, m-1) (limit for fixed m), "
          "and 4 sqrt(pi) theta sqrt(m) e^{-m Delta_0} (regime m -> infinity).", "",
          markdown_table(["n", "m", "E[X_n(m)] exact", "Poisson(mu_{n,m})", "Poisson(mu_m)", "Poisson(4 sqrt(pi m) e^{-m Delta_0})"], rows), ""]

# 2. Largest block: exact law vs Gumbel ---------------------------------------
n = 3000
g = oc.GibbsPartition(n, THETA)
dn, d0 = A.delta_n(n, THETA), A.delta_0(n, THETA)
rows = []
for m in (60, 80, 100):
    rows.append([m, f"{g.max_block_cdf(m):.3f}", f"{A.max_block_cdf_tail(m, n, THETA):.3f}",
                 f"{float(A.max_block_cdf(m, n, THETA)):.3f}", f"{float(A.max_block_cdf(m, n, THETA, False)):.3f}"])
lines += [f"## Largest block M_n, n = {n} (Delta_n = {dn:.4f}, Delta_0 = {d0:.4f})", "",
          "Gumbel law: P(Delta_n M_n - y_n <= x) -> exp(-e^{-x}), y_n = (3/5) log n + (1/2) log((3/5) log n) + log lambda_theta. "
          "In the chain model the maximal height is H_n = M_n - 1, so the same table gives the law of H_n + 1.", "",
          markdown_table(["m", "P(M_n <= m) exact", "exp(-theta R_m(z_n))", "Gumbel, exact Delta_n", "Gumbel, Delta_0"], rows), ""]

ms = np.arange(25, 141)
exact_cdf = g.max_block_cdf(ms)
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.step(ms, exact_cdf, where="post", color=BLUE, label="exact")
ax.plot(ms, A.max_block_cdf(ms, n, THETA), color=ORANGE, lw=1.6, label=r"Gumbel, exact saddle point $\Delta_n$")
ax.plot(ms, A.max_block_cdf(ms, n, THETA, False), color=AQUA, lw=1.6, ls="--", label=r"Gumbel, $\Delta_0=(3\pi\theta/n)^{2/5}$")
ax.set_xlabel("$m$")
ax.set_ylabel(r"$P(M_n\leq m)$")
ax.set_title(r"Largest block, $n=3000$, $\theta=1$  ($H_n = M_n-1$)", loc="left")
ax.legend(loc="lower right")
fig.savefig(FIGURES / "largest_block.png")
plt.close(fig)
q = np.searchsorted(exact_cdf, [0.05, 0.5, 0.95]) + ms[0]
lines += [f"Exact quantiles of M_{n}: 5% {q[0]}, median {q[1]}, 95% {q[2]}; first-order scale C3 n^(2/5) log n = {A.max_block_scale(n, THETA):.1f} "
          "(the log log n correction in y_n matters at every realistic n).", "",
          "![largest block](figures/largest_block.png)", ""]
write("block_sizes.md", "\n".join(lines))
