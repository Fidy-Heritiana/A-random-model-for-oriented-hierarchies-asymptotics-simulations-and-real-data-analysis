"""Interactive demonstration of the chain model of oriented hierarchies.

Run locally with:  streamlit run streamlit_app.py
"""
from __future__ import annotations

from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

import oriented_chains as oc
from oriented_chains import asymptotics as A
from oriented_chains.data import load_animals, load_guttman

REPO = "https://github.com/Fidy-Heritiana/A-random-model-for-oriented-hierarchies-asymptotics-simulations-and-real-data-analysis"
BLUE, ORANGE, AQUA, NEUTRAL, GRID, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#e6e6e6", "#666666"
plt.rcParams.update({"axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "legend.frameon": False, "lines.linewidth": 2.0, "font.size": 10})

st.set_page_config(page_title="Random oriented hierarchies", layout="wide")
st.title("A random model for oriented hierarchies made of chains")
st.markdown(
    "Draw an **Ewens partition** of the n variables (parameter θ), put a **uniform oriented hierarchy** on each "
    "block, and keep the result only if **every block is a chain** a₁ ⇒ a₂ ⇒ … ⇒ aₘ. "
    "The number of blocks then grows like n^{3/5} (against θ log n without the test), with Gaussian fluctuations, "
    f"and the largest block follows a Gumbel law. Code, data and reports: [{REPO.split('/')[-1]}]({REPO})."
)


@st.cache_resource(show_spinner=False)
def model(n: int, theta: float, kind: str = "chain") -> oc.GibbsPartition:
    return oc.GibbsPartition(n, theta, kind)


@st.cache_data(show_spinner=False)
def max_cdf(n: int, theta: float, ms: tuple) -> np.ndarray:
    return model(n, theta).max_block_cdf(np.array(ms))


def fig_ax(w=6.4, h=3.8):
    return plt.subplots(figsize=(w, h))


tabs = st.tabs(["The experiment", "Exact sampler", "Number of blocks", "Largest block", "Real data",
                "Estimate θ", "About"])

# ---------------------------------------------------------------------------- 1
with tabs[0]:
    st.subheader("The random experiment, step by step")
    st.markdown(
        "1. **Ewens partition** (Chinese restaurant process): variable i opens a new block with probability "
        "θ/(θ+i−1), otherwise it joins the block of a uniformly chosen earlier variable.\n"
        "2. **Uniform oriented hierarchy** on each block of size m: one of the m!·C₍ₘ₋₁₎ trees with ordered "
        "leaves (Rémy's algorithm).\n"
        "3. **Test**: if every block is a chain (a left comb), keep the hierarchy; otherwise start again.\n\n"
        "A block of size m passes the test with probability 1/C₍ₘ₋₁₎, so the test favours small blocks. "
        "Step 3 succeeds very rarely when n grows; the other tabs use an exact sampler that needs no rejection."
    )
    c1, c2, c3 = st.columns(3)
    n = c1.slider("number of variables n", 3, 14, 8, key="exp_n")
    theta = c2.number_input("θ", 0.1, 20.0, 1.576, 0.1, key="exp_theta")
    seed = c3.number_input("seed", 0, 10 ** 6, 1, key="exp_seed")
    p_yes = oc.acceptance_probability(n, theta)
    st.write(f"Exact probability that one pass is accepted: **{p_yes:.4g}** "
             f"(on average {1 / p_yes:.1f} passes).")
    if 1 / p_yes > 2 * 10 ** 4:
        st.warning("Acceptance is too rare for these values: decrease n or increase θ.")
    elif st.button("Run the experiment"):
        rng = np.random.default_rng(int(seed))
        tries, shown, ok = 0, [], False
        while not ok and tries < 2 * 10 ** 5:
            tries += 1
            h = oc.ewens_catalan_hierarchy(n, theta, rng)
            ok = all(oc.is_chain(b) for b in h)
            if len(shown) < 5:
                shown.append((tries, h, ok))
        for t, hh, good in shown:
            st.markdown(f"Pass {t}: " + " | ".join(f"`{oc.to_string(b, arrow=False)}`" for b in hh)
                        + ("  → **accepted**" if good else "  → rejected"))
        if ok and tries > len(shown):
            st.markdown(f"… accepted at pass {tries}: " + " | ".join(f"`{oc.to_string(b)}`" for b in h))
        elif not ok:
            st.warning(f"No accepted pass after {tries} tries.")

# ---------------------------------------------------------------------------- 2
with tabs[1]:
    st.subheader("Exact sampler (recursive method)")
    st.markdown(
        "The block of a given variable among q remaining ones has size m with probability "
        "p_q(m) = θ m s_m h_{q−m} / (q h_q), with s_m = 1/binom(2m−2, m−1) and h_q = [z^q] exp(θ S(z)). "
        "A uniform permutation of the variables is then cut into chains of the drawn sizes."
    )
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("n", 2, 5000, 200, key="s_n")
    theta = c2.number_input("θ", 0.05, 50.0, 1.0, 0.1, key="s_theta")
    seed = c3.number_input("seed", 0, 10 ** 6, 2026, key="s_seed")
    g = model(int(n), float(theta))
    h = oc.chain_hierarchy(int(n), float(theta), int(seed), g)
    sizes = oc.block_sizes(h)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("blocks K", len(h), f"E[K] = {g.mean_blocks():.1f}", delta_color="off")
    c2.metric("largest block M", max(sizes))
    c3.metric("maximal height H", max(oc.height(b) for b in h), "= M − 1", delta_color="off")
    c4.metric("singletons", sizes.count(1))
    obs = oc.size_profile(sizes, int(n))
    exp_ = g.expected_block_counts()
    top = int(min(n, max(max(sizes), np.searchsorted(np.cumsum(exp_), 0.995 * exp_.sum())) + 1))
    fig, ax = fig_ax()
    x = np.arange(1, top + 1)
    ax.bar(x, obs[1:top + 1], width=0.7, color=NEUTRAL, label="this sample")
    ax.plot(x, exp_[1:top + 1], color=BLUE, marker="o", ms=4, label="expected number E[X_n(m)]")
    ax.set_xlabel("block size m")
    ax.set_ylabel("number of blocks")
    ax.legend(loc="upper right")
    st.pyplot(fig)
    with st.expander("The chains of this sample"):
        st.text("\n".join(oc.to_string(b) for b in sorted(h, key=oc.size, reverse=True)))

# ---------------------------------------------------------------------------- 3
with tabs[2]:
    st.subheader("Number of blocks K_n")
    c1, c2 = st.columns(2)
    n = c1.number_input("n", 10, 5000, 1000, step=100, key="k_n")
    theta = c2.number_input("θ", 0.05, 50.0, 1.0, 0.1, key="k_theta")
    g = model(int(n), float(theta))
    E, V = g.mean_blocks(), g.var_blocks()
    table = pd.DataFrame({
        "exact": [E, V],
        "first-order term": [A.mean_blocks(n, theta, 1), A.var_blocks(n, theta, 1)],
        "expansion with 3 terms": [A.mean_blocks(n, theta, 3), A.var_blocks(n, theta, 3)],
    }, index=["E[K_n]", "Var(K_n)"])
    st.dataframe(table.style.format("{:.3f}"))
    st.caption("E[K_n] = C1 n^{3/5} − (2/5)(3πθ)^{4/5} n^{1/5} + 4θ/3 + 1/5 + o(1), C1 = (2/3)(3πθ)^{2/5};  "
               "Var(K_n) = (2/5) C1 n^{3/5} − (8/25)(3πθ)^{4/5} n^{1/5} + 4θ/3 + o(1).")
    law = g.blocks_law()
    k = np.arange(len(law))
    sd = V ** 0.5
    kolm = np.max(np.abs(np.cumsum(law) - norm.cdf(k + 0.5, E, sd)))
    lo, hi = max(0, int(E - 5 * sd)), int(E + 5 * sd) + 1
    col1, col2 = st.columns(2)
    fig, ax = fig_ax(5.6, 3.6)
    ax.vlines(k[lo:hi], 0, law[lo:hi], color=BLUE, lw=2, label="exact law")
    xs = np.linspace(lo, hi, 300)
    ax.plot(xs, norm.pdf(xs, E, sd), color=ORANGE, lw=1.6, label="normal, same mean and sd")
    ax.set_xlabel("k")
    ax.set_ylabel("P(K_n = k)")
    ax.set_title(f"Kolmogorov distance to the normal law: {kolm:.4f}", loc="left", fontsize=10)
    ax.legend(loc="upper left")
    col1.pyplot(fig)
    ns = np.unique(np.geomspace(5, max(10, int(n)), 25).astype(int))
    fig, ax = fig_ax(5.6, 3.6)
    ax.plot(ns, [model(int(m), float(theta)).mean_blocks() for m in ns], color=BLUE, label="chain model, exact")
    ax.plot(ns, A.C1(theta) * ns ** 0.6, color=BLUE, ls="--", lw=1.5, label="C1 n^{3/5}")
    ax.plot(ns, [oc.ewens_mean_blocks(int(m), theta) for m in ns], color=ORANGE, label="without the test (Ewens)")
    ax.set_xlabel("n")
    ax.set_ylabel("E[K_n]")
    ax.legend(loc="upper left")
    col2.pyplot(fig)

# ---------------------------------------------------------------------------- 4
with tabs[3]:
    st.subheader("Largest block M_n and maximal height H_n = M_n − 1")
    c1, c2 = st.columns(2)
    n = c1.number_input("n (≤ 3000 for speed)", 20, 3000, 1000, step=100, key="m_n")
    theta = c2.number_input("θ", 0.05, 50.0, 1.0, 0.1, key="m_theta")
    dn, d0, yn = A.delta_n(n, theta), A.delta_0(n, theta), A.gumbel_centering(n, theta)
    mmax = int(min(n, (yn + 6) / dn))
    ms = np.arange(1, mmax + 1)
    with st.spinner("exact law of M_n…"):
        cdf = max_cdf(int(n), float(theta), tuple(int(m) for m in ms))
    fig, ax = fig_ax()
    ax.step(ms, cdf, where="post", color=BLUE, label="exact P(M_n ≤ m)")
    ax.plot(ms, A.max_block_cdf(ms, n, theta), color=ORANGE, lw=1.6, label="Gumbel, exact saddle point Δ_n")
    ax.plot(ms, A.max_block_cdf(ms, n, theta, False), color=AQUA, lw=1.6, ls="--", label="Gumbel, Δ_0 = (3πθ/n)^{2/5}")
    ax.set_xlabel("m")
    ax.set_ylabel("P(M_n ≤ m)")
    ax.legend(loc="lower right")
    st.pyplot(fig)
    q = np.searchsorted(cdf, [0.05, 0.5, 0.95]) + 1
    st.markdown(
        f"Δ_n = {dn:.4f}, Δ_0 = {d0:.4f}, y_n = {yn:.3f}. Exact quantiles of M_n: 5 % **{q[0]}**, median **{q[1]}**, "
        f"95 % **{q[2]}**; first-order scale C3 n^{{2/5}} log n = {A.max_block_scale(n, theta):.1f}.\n\n"
        "Gumbel law: P(Δ_n M_n − y_n ≤ x) → exp(−e^{−x}), with y_n = (3/5) log n + (1/2) log((3/5) log n) + log λ_θ "
        "and λ_θ = 4√π θ (3πθ)^{−3/5}."
    )

# ---------------------------------------------------------------------------- 5
REAL = {"75 animal characteristics (CHIC)": "animals"}
for key in ("fraction", "timss", "ecpe"):
    for intensity in ("entropic", "classical"):
        label = {"fraction": "Fraction subtraction", "timss": "TIMSS 2003", "ecpe": "ECPE"}[key]
        REAL[f"{label}, {intensity} intensity"] = f"{key}/{intensity}"


@st.cache_data(show_spinner=False)
def real_blocks(key: str):
    if key == "animals":
        return load_animals()["blocks"]
    return load_guttman()[key]["blocks"]


with tabs[4]:
    st.subheader("Real hierarchies")
    st.markdown(
        "Each model is fitted by maximum likelihood (one parameter θ each). The chain model predicts block sizes "
        "*and* shapes (every block a chain); the Ewens law is the partition of the model without the test; the comb "
        "variant conditions on every block being a comb."
    )
    name = st.selectbox("hierarchy", list(REAL))
    blocks = real_blocks(REAL[name])
    sizes = oc.block_sizes(blocks)
    n, k = sum(sizes), len(sizes)
    rows = []
    for kind in ("chain", "ewens", "comb"):
        est = oc.estimate_theta(n, k, kind)
        g = model(n, est.theta, kind)
        rows.append({"model": kind, "θ̂": est.theta, "95% CI": f"[{est.ci_low:.2f}, {est.ci_high:.2f}]",
                     "log-likelihood of the sizes": g.partition_loglik(sizes),
                     f"P(M ≤ {max(sizes)})": g.max_block_cdf(max(sizes))})
    st.write(f"n = {n} variables, K = {k} blocks, largest block M = {max(sizes)}, "
             f"maximal height H = {max(oc.height(b) for b in blocks)}.")
    st.dataframe(pd.DataFrame(rows).set_index("model").style.format(
        {"θ̂": "{:.3f}", "log-likelihood of the sizes": "{:.2f}", f"P(M ≤ {max(sizes)})": "{:.3f}"}))
    cats = min(9, max(sizes) + 1)
    group = lambda v: np.append(np.asarray(v[1:cats]), np.sum(v[cats:]))
    fig, ax = fig_ax()
    x = np.arange(1, cats + 1)
    ax.bar(x, group(oc.size_profile(sizes, n)), width=0.6, color=NEUTRAL, label="observed")
    for kind, color, style in (("chain", BLUE, "o-"), ("ewens", ORANGE, "s--")):
        th = oc.mle_theta(n, k, kind)
        ax.plot(x, group(model(n, th, kind).expected_block_counts()), style, color=color, label=f"{kind}, θ̂ = {th:.2f}")
    ax.set_xticks(x, [str(m) for m in range(1, cats)] + [f"≥{cats}"])
    ax.set_xlabel("block size")
    ax.set_ylabel("number of blocks")
    ax.legend(loc="upper right")
    st.pyplot(fig)
    big = [b for b in blocks if oc.size(b) >= 3]
    st.markdown(f"**Shapes.** Blocks of size ≥ 3: {len(big)}; chains: {sum(map(oc.is_chain, big))}; "
                f"combs: {sum(map(oc.is_comb, big))}. Under uniform trees, a block of size m is a chain with "
                "probability 1/C₍ₘ₋₁₎ and a comb with probability 2^{m−2}/C₍ₘ₋₁₎.")
    with st.expander("Blocks of size ≥ 2"):
        st.text("\n".join(f"[{oc.size(b)}] {oc.to_string(b)}" for b in sorted(blocks, key=oc.size, reverse=True)
                          if oc.size(b) >= 2))

# ---------------------------------------------------------------------------- 6
with tabs[5]:
    st.subheader("Maximum-likelihood estimate of θ")
    st.markdown("In the chain model the likelihood depends on the data only through n and the number of blocks k; "
                "θ̂ solves E_θ[K_n] = k. Enter the block sizes of an observed hierarchy, separated by commas.")
    text = st.text_input("block sizes", "8, 7, 7, 6, 6, 5, 4, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1")
    try:
        sizes = [int(s) for s in text.replace(";", ",").split(",") if s.strip()]
        if not sizes or min(sizes) < 1:
            raise ValueError
    except ValueError:
        st.error("Enter positive integers separated by commas.")
        sizes = []
    if sizes:
        n, k = sum(sizes), len(sizes)
        if not 1 < k < n:
            st.warning(f"k = {k}, n = {n}: the likelihood is maximal at θ → 0 (k = 1) or θ → ∞ (k = n).")
        elif n > 3000:
            st.warning("n > 3000: too large for this demo.")
        else:
            rows = []
            for kind in ("chain", "ewens", "comb"):
                est = oc.estimate_theta(n, k, kind)
                rows.append({"model": kind, "θ̂": est.theta, "95% CI": f"[{est.ci_low:.3g}, {est.ci_high:.3g}]",
                             "log-likelihood of the sizes": model(n, est.theta, kind).partition_loglik(sizes)})
            st.write(f"n = {n}, k = {k}")
            st.dataframe(pd.DataFrame(rows).set_index("model").style.format(
                {"θ̂": "{:.4g}", "log-likelihood of the sizes": "{:.2f}"}))

# ---------------------------------------------------------------------------- 7
with tabs[6]:
    st.subheader("About")
    st.markdown(
        "The partition of the chain model has probability proportional to θ^k ∏ (m_i − 1)!/C₍ₘᵢ₋₁₎ and generating "
        "function exp(θ u S(z)), S(z) = Σ z^m / binom(2m−2, m−1). All values shown are exact computations from the "
        "recurrence q h_q = θ Σ m s_m h_{q−m}, except the samples and the asymptotic formulas.\n\n"
        f"Source code, data, reports and citation: [{REPO}]({REPO})."
    )
