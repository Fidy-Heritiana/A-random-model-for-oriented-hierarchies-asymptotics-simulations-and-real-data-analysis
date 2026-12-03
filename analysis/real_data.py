"""Real hierarchies: estimation of theta and test of the chain model.

* 75 animal characteristics (CHIC): one hierarchy with 21 blocks.
* Three Guttman-type didactics data sets (fraction, TIMSS, ECPE), hierarchies
  built with the entropic intensity (main analysis) or the classical intensity.

For each hierarchy: MLE of theta under the chain model, the Ewens partition
and the comb variant (same number of parameters), maximal log-likelihoods of
the observed block sizes, P(M <= observed largest block), and the shapes of
the blocks (the chain model predicts that every block is a chain).

Outputs results/real_data.md, results/real_data.json and
results/figures/real_data_profiles.png.
"""
import json
from math import comb, log

import numpy as np
from _common import BLUE, INK2, NEUTRAL, ORANGE, FIGURES, RESULTS, markdown_table, style, write
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import oriented_chains as oc
from oriented_chains.data import load_animals, load_guttman

KINDS = ("chain", "ewens", "comb")
catalan = lambda k: comb(2 * k, k) // (k + 1)


def p_at_least(ps, k):
    """P(at least k successes) for independent Bernoulli(ps)."""
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[k:].sum())


def analyse(blocks):
    sizes = oc.block_sizes(blocks)
    n, k, M = sum(sizes), len(sizes), max(sizes)
    res = {"n": n, "K": k, "M": M, "H": max(oc.height(b) for b in blocks), "sizes": sizes}
    for kind in KINDS:
        if 1 < k < n:
            est = oc.estimate_theta(n, k, kind)
            g = oc.GibbsPartition(n, est.theta, kind)
            res[kind] = {"theta": est.theta, "ci95": [est.ci_low, est.ci_high],
                         "loglik": g.partition_loglik(sizes), "P_M_le_obs": g.max_block_cdf(M),
                         "expected_counts": g.expected_block_counts().tolist()}
    big = [b for b in blocks if oc.size(b) >= 3]
    n_chain, n_comb = sum(map(oc.is_chain, big)), sum(map(oc.is_comb, big))
    res["shapes"] = {
        "blocks_ge3": len(big), "chains": n_chain, "combs": n_comb,
        # under uniform trees (Ewens--Catalan), a block of size m is a chain w.p. 1/C_{m-1}, a comb w.p. 2^{m-2}/C_{m-1}
        "P_uniform_chains_ge_obs": p_at_least([1 / catalan(oc.size(b) - 1) for b in big], n_chain),
        "P_uniform_combs_ge_obs": p_at_least([2 ** (oc.size(b) - 2) / catalan(oc.size(b) - 1) for b in big], n_comb)}
    return res


style(plt)
results = {"animals": analyse(load_animals()["blocks"])}
guttman = load_guttman()
for key, entry in guttman.items():
    results[key] = analyse(entry["blocks"])
    hs = [h for h in entry["loevinger_H"] if h is not None]
    results[key]["loevinger_H_range"] = [min(hs), max(hs)] if hs else None
    results[key]["blocks"] = [oc.to_string(b) for b in entry["blocks"] if oc.size(b) >= 3]
(RESULTS / "real_data.json").write_text(json.dumps(results, indent=1))

# ---------------------------------------------------------------- report
lines = ["# Real data", ""]
a = results["animals"]
lines += ["## 75 animal characteristics (CHIC)", "",
          f"K = {a['K']} blocks, largest block M = {a['M']}, maximal height H = {a['H']}, sizes {a['sizes']}.", ""]
rows = [[kind, f"{a[kind]['theta']:.3f}", f"[{a[kind]['ci95'][0]:.2f}, {a[kind]['ci95'][1]:.2f}]",
         f"{a[kind]['loglik']:.2f}", f"{a[kind]['P_M_le_obs']:.3f}"] for kind in KINDS]
lines += [markdown_table(["model", "theta_hat", "95% CI", "log-likelihood of the sizes", "P(M_75 <= 8)"], rows), ""]
obs = oc.size_profile(a["sizes"], a["n"])
head = [str(m) for m in range(1, 9)] + [">=9"]
prof = lambda v: [f"{x:.2f}" if isinstance(x, float) else str(x) for x in list(v[1:9]) + [sum(v[9:])]]
lines += ["Number of blocks of each size, observed and expected (each model with its own theta_hat):", "",
          markdown_table(["size"] + head, [["observed"] + prof(obs.tolist())]
                         + [[kind] + prof([float(x) for x in a[kind]["expected_counts"]]) for kind in ("chain", "ewens")]), "",
          f"Shapes: none of the {sum(1 for s in a['sizes'] if s >= 4)} blocks of size >= 4 is a comb; "
          f"{a['shapes']['chains']} of the {a['shapes']['blocks_ge3']} blocks of size >= 3 are chains. "
          "The block sizes follow the chain-model partition law much better than the Ewens law, but the shapes reject "
          "the chain model: on these data the model is a model of the block sizes only.", ""]

lines += ["## Guttman-type didactics data", "",
          "Log-likelihoods of the observed block sizes, each model with its own theta_hat (one parameter each). "
          "'chains' / 'combs': number of blocks of size >= 3 that are chains / combs; p_unif: probability of at least as many "
          "under uniform trees.", ""]
rows = []
for key in guttman:
    r = results[key]
    rows.append([key, r["K"], r["M"], f"{r['chain']['theta']:.2f}", f"{r['ewens']['loglik']:.2f}", f"{r['chain']['loglik']:.2f}",
                 f"{r['comb']['loglik']:.2f}", f"{r['chain']['loglik'] - r['ewens']['loglik']:+.2f}",
                 f"{r['shapes']['chains']}/{r['shapes']['blocks_ge3']} (p_unif {r['shapes']['P_uniform_chains_ge_obs']:.2g})",
                 f"{r['shapes']['combs']}/{r['shapes']['blocks_ge3']} (p_unif {r['shapes']['P_uniform_combs_ge_obs']:.2g})"])
lines += [markdown_table(["hierarchy", "K", "M", "theta_hat (chain)", "logL Ewens", "logL chain", "logL comb",
                          "chain - Ewens", "chains", "combs"], rows), ""]
for intensity in ("entropic", "classical"):
    keys = [k for k in guttman if k.endswith(intensity)]
    gap = sum(results[k]["chain"]["loglik"] - results[k]["ewens"]["loglik"] for k in keys)
    gapc = sum(results[k]["comb"]["loglik"] - results[k]["ewens"]["loglik"] for k in keys)
    lines.append(f"- {intensity} intensity, total over the three data sets: chain - Ewens = {gap:+.2f}, comb - Ewens = {gapc:+.2f}.")
f = results["fraction/entropic"]
lines += ["", "Blocks of size >= 3 of the fraction hierarchy (entropic intensity): " + "; ".join(f["blocks"]) + ".",
          f"Loevinger's H of its blocks ranges from {f['loevinger_H_range'][0]:.2f} to {f['loevinger_H_range'][1]:.2f}.", "",
          "![profiles](figures/real_data_profiles.png)", ""]
write("real_data.md", "\n".join(lines))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, key, cats, title in ((axes[0], "fraction/entropic", 5, "Fraction subtraction, n = 20"),
                            (axes[1], "animals", 9, "Animal characteristics, n = 75")):
    r = results[key]
    o = oc.size_profile(r["sizes"], r["n"]).astype(float)
    group = lambda v: np.append(np.asarray(v[1:cats]), np.sum(v[cats:]))
    x = np.arange(1, cats + 1)
    ax.bar(x, group(o), width=0.6, color=NEUTRAL, label="observed")
    ax.plot(x, group(np.array(r["chain"]["expected_counts"])), "o-", color=BLUE, label=f"chain model, θ = {r['chain']['theta']:.2f}")
    ax.plot(x, group(np.array(r["ewens"]["expected_counts"])), "s--", color=ORANGE, label=f"Ewens, θ = {r['ewens']['theta']:.2f}")
    ax.set_xticks(x, [str(m) for m in range(1, cats)] + [f"≥{cats}"])
    ax.set_xlabel("block size")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("number of blocks")
axes[0].legend(loc="upper right")
fig.savefig(FIGURES / "real_data_profiles.png")
plt.close(fig)
