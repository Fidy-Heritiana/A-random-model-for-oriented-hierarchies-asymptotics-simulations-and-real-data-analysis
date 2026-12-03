# A random model for oriented hierarchies: asymptotics, simulations and real-data analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fidy-Heritiana/A-random-model-for-oriented-hierarchies-asymptotics-simulations-and-real-data-analysis/blob/main/demo.ipynb)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Fidy-Heritiana/A-random-model-for-oriented-hierarchies-asymptotics-simulations-and-real-data-analysis/main?labpath=demo.ipynb)
[![Streamlit app](https://img.shields.io/badge/Streamlit-Live%20app-FF4B4B?logo=streamlit&logoColor=white)](https://oriented-chains.streamlit.app/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24799480.svg)](https://doi.org/10.5281/zenodo.24799480)

Oriented hierarchies are the structures built by Statistical Implicative Analysis (SIA, R. Gras): the variables are split into blocks, and each block carries a binary tree whose leaves are ordered. The simplest blocks are **implicative chains** `a1 => a2 => ... => am`, as in a Guttman scale.

This repository studies a random model of oriented hierarchies made of chains, the **chain model**. It contains:

- a Python package, `oriented_chains`, that computes the exact laws of the model, its asymptotic approximations, an exact sampler and the maximum-likelihood estimate of the parameter;
- scripts that check the limit theorems against exact computations and simulations;
- an analysis of real hierarchies: 75 animal characteristics (CHIC) and three Guttman-type data sets from mathematics education;
- a demonstration notebook (`demo.ipynb`, runs in Colab or Binder) and an interactive Streamlit app (`streamlit_app.py`).

## Correction notice

An earlier version of this repository attributed the results below to the model "Ewens partition + uniform oriented hierarchy on each block". **That was wrong.** In that model the partition is still an Ewens partition, so the number of blocks grows like θ log n. The n^{3/5} regime holds for the chain model, which conditions that model on every block being a chain. The old scripts had other errors too, and they have all been removed:

- the variance of K_n was taken equal to its mean (Poisson approximation); in fact Var(K_n) ~ (2/5) C1 n^{3/5};
- the Gumbel law of the largest block was centred without the (1/2) log((3/5) log n) term, with an arbitrary constant;
- the height of the hierarchy was given as 2√(π M_n); in the chain model, H_n = M_n − 1;
- θ was estimated by multiplying the likelihoods of nested sub-hierarchies (31, 51 and 75 variables) as if they were independent, with the Ewens likelihood instead of the chain-model one;
- the animal hierarchy was described with a largest block of 12 and a height of 7; the published figure gives 8 and 5.

## The model

The random experiment has three steps:

1. Draw a partition of the n variables from the Ewens law with parameter θ > 0 (Chinese restaurant process).
2. On each block of size m, draw an oriented hierarchy uniformly among the N_m = m! C_{m−1} possible ones (a uniform order of the variables and a uniform binary tree; C_k is the k-th Catalan number).
3. Keep the result if **every block is a chain**; otherwise, start again from step 1.

Given the test, a block of size m is a chain with probability 1/C_{m−1}. The accepted partition B, with blocks of sizes m_1, …, m_k, has probability

```
P(B) = θ^k ∏ (m_i − 1)! / C_{m_i − 1}  /  Z_n(θ),
```

and the order inside each chain is uniform. The bivariate generating function is

```
H(z, u) = exp(θ u S(z)),    S(z) = Σ_{m≥1} z^m / binom(2m−2, m−1),
```

whose dominant singularity, S(z) ≈ 2π (1 − z/4)^{−3/2} at z = 4, drives every asymptotic result. Step 3 is not a usable algorithm: it succeeds with probability n! h_n(θ) / θ^{(n)}, about 0.2 for n = 8 and 10^{−23} for n = 75. The package uses an exact recursive sampler instead.

## Main results

Notation: K_n is the number of blocks, X_n(m) the number of blocks of size m, M_n the size of the largest block, H_n the maximal height, z_n the saddle point (θ z S′(z) = n), Δ_n = 1 − z_n/4 ~ (3πθ/n)^{2/5}.

| Quantity | Result |
|---|---|
| Mean number of blocks | E[K_n] = C1 n^{3/5} − (2/5)(3πθ)^{4/5} n^{1/5} + O(1), with C1 = (2/3)(3πθ)^{2/5} |
| Fluctuations | Var(K_n) ~ (2/5) C1 n^{3/5}, and (K_n − E K_n)/sd(K_n) → N(0, 1) |
| Blocks of fixed size | X_n(m) → Poisson(θ 4^m / binom(2m−2, m−1)) |
| Largest block | P(Δ_n M_n − y_n ≤ x) → exp(−e^{−x}) (Gumbel), with y_n = (3/5) log n + (1/2) log((3/5) log n) + log λ_θ and λ_θ = 4√π θ (3πθ)^{−3/5}; M_n ~ C3 n^{2/5} log n, C3 = (3/5)(3πθ)^{−2/5} |
| Maximal height | H_n = M_n − 1 |
| Estimation | the MLE of θ solves E_θ[K_n] = k, where k is the observed number of blocks |

Without the test of step 3, the mean number of blocks is Σ_{i<n} θ/(θ+i) ~ θ log n.

## Installation

```bash
pip install -r requirements.txt
```

The package itself only needs `numpy` and `scipy`. It can also be installed with `pip install -e .`.

## Quick start

```python
import oriented_chains as oc
from oriented_chains import asymptotics as A

g = oc.GibbsPartition(n=1000, theta=1.0)        # chain model ("ewens" and "comb" also available)
g.mean_blocks(), g.var_blocks()                  # 95.539, 35.393 (exact)
A.mean_blocks(1000, 1.0, terms=3)                # 95.136 (asymptotic expansion)
law = g.blocks_law()                             # law[k] = P(K_1000 = k)
g.max_block_cdf([60, 80])                        # exact P(M_n <= m)

h = oc.chain_hierarchy(20, theta=1.5, rng=1)     # exact sample: a list of chains
[oc.to_string(b) for b in h]                     # ['1 => 15 => 10', '2 => 4 => 8 => 7 => 19 => 14', ...]

print(oc.estimate_theta(n=75, k=21))             # theta_hat = 1.576 (chain, n=75, k=21), 95% CI [0.741, 3.35]
```

## Demos

**In the browser, without installation:** open `demo.ipynb` with the Colab or Binder badge above and run all cells (about a minute). The notebook runs the random experiment, the exact sampler, the limit laws of the number of blocks and of the largest block, and the real-data analysis.

**Interactive app:** the Streamlit app runs the experiment step by step, draws exact samples, and shows the exact laws of K_n and M_n next to their normal and Gumbel approximations, the real hierarchies, and the estimation of θ for block sizes that you type in. Online: https://oriented-chains.streamlit.app/. Locally:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Reproducing the results

Each script writes a Markdown report in `results/` and its figures in `results/figures/`:

```bash
python analysis/number_of_blocks.py    # exact E[K_n], Var(K_n) vs expansions; law of K_1000 vs normal law
python analysis/block_sizes.py         # Poisson law of small blocks; Gumbel law of the largest block
python analysis/simulation_check.py    # sampler validation (rejection vs exact sampler), H_n = M_n - 1
python analysis/real_data.py           # real hierarchies: theta_hat, likelihoods, block profiles, shapes
python -m pytest                       # tests (exact laws checked against brute-force enumeration)
```

Selected values (θ = 1):

| n | E[K_n] exact | expansion with 3 terms | Var(K_n) exact | P(M_n ≤ 80) exact | Gumbel |
|---:|---:|---:|---:|---:|---:|
| 1000 | 95.539 | 95.136 | 35.393 | | |
| 3000 | 189.426 | 189.072 | 71.977 | 0.791 | 0.766 |

All values in `results/` are exact computations, except the simulation checks. The Gumbel approximation needs the exact saddle point Δ_n: with Δ_0 = (3πθ/n)^{2/5} instead, the error is much larger at realistic n.

## Real data

| Hierarchy | n | K | θ̂ (chain) | log-likelihood, chain − Ewens | Block shapes |
|---|---:|---:|---:|---:|---|
| 75 animal characteristics (CHIC) | 75 | 21 | 1.58 [0.74, 3.35] | +5.31 | no block of size ≥ 4 is a comb |
| Fraction subtraction (Tatsuoka) | 20 | 8 | 1.27 | +3.28 | 2 of the 3 blocks of size ≥ 3 are chains, the 3rd is a comb |
| TIMSS 2003 | 23 | 11 | 2.79 | +3.83 | 1 of the 2 blocks of size ≥ 3 is a chain |
| ECPE | 28 | 22 | 32.95 | +0.91 | blocks of size ≤ 2 only |

(Guttman-type data: hierarchies built with the entropic intensity; see `results/real_data.md` for the classical intensity and for the comb variant.)

On every hierarchy, with one parameter each, the chain-model partition law fits the block sizes better than the Ewens law: it predicts many medium blocks and few singletons, as observed. The block shapes tell a different story. The animal hierarchy contradicts the prediction that every block is a chain, so there the model only describes block sizes. On the Guttman-type data (entropic intensity), the 5 blocks of size ≥ 3 are all combs and 3 of them are chains, as expected for Guttman scales; with so few blocks this is consistent with the model but not yet a strong test. Each hierarchy is a single, deterministic output of a clustering algorithm, not a random sample. A full validation needs more data sets.

Data provenance is described in [`data/README.md`](data/README.md).

## Repository layout

```
demo.ipynb              demonstration notebook (Colab, Binder)
streamlit_app.py        interactive app
oriented_chains/        Python package
  model.py              exact laws: h_n, K_n, X_n(m), M_n, likelihood (chain, Ewens and comb weights)
  asymptotics.py        saddle point and limit theorems
  sampling.py           exact sampler, rejection sampler, Ewens partition, Remy's uniform trees
  estimation.py         maximum likelihood for theta
  trees.py, data.py     tree helpers, loaders for data/
analysis/               scripts that produce results/
data/                   real hierarchies (JSON) and their provenance
results/                reports (Markdown, JSON) and figures
tests/                  pytest suite
```

## Citation

Archived version of this repository (version 2.0.0): [doi:10.5281/zenodo.24799480](https://doi.org/10.5281/zenodo.24799480). The DOI [10.5281/zenodo.24799479](https://doi.org/10.5281/zenodo.24799479) always points to the latest version.

If you use this code or these data, please cite the archive (see [`CITATION.cff`](CITATION.cff)):

> F. H. Andrianarivony (2026). *A random model for oriented hierarchies: asymptotics, simulations and real-data analysis* (version 2.0.0) [software]. Zenodo. https://doi.org/10.5281/zenodo.24799480

The code is released under the MIT licence ([`LICENSE`](LICENSE)).

## References

- W. J. Ewens (1972). The sampling theory of selectively neutral alleles. *Theoretical Population Biology* 3, 87–112.
- J. Pitman (2006). *Combinatorial Stochastic Processes*. Lecture Notes in Mathematics 1875, Springer.
- P. Flajolet and R. Sedgewick (2009). *Analytic Combinatorics*. Cambridge University Press.
- K. Panagiotou and L. Ramzews (2022). Cluster statistics in expansive combinatorial structures. arXiv:2208.00925.
- J.-L. Rémy (1985). Un procédé itératif de dénombrement d'arbres binaires et son application à leur génération aléatoire. *RAIRO Informatique théorique* 19, 179–195.
- R. Gras, E. Suzuki, F. Guillet and F. Spagnolo (2008). *Statistical Implicative Analysis*. Springer.
- F. Andrianarivony, V. Ravelomanana, J.-C. Régnier and A. Raherinirina (2026). Combinatorial and algorithmic analysis of oriented hierarchies in statistical implicative analysis. *Annals of Mathematics and Artificial Intelligence*.
- L. Guttman (1944). A basis for scaling qualitative data. *American Sociological Review* 9, 139–150.
