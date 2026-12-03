# Real data

## 75 animal characteristics (CHIC)

K = 21 blocks, largest block M = 8, maximal height H = 5, sizes [8, 7, 7, 6, 6, 5, 4, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1].

| model | theta_hat | 95% CI | log-likelihood of the sizes | P(M_75 <= 8) |
|---:|---:|---:|---:|---:|
| chain | 1.576 | [0.74, 3.35] | -183.75 | 0.317 |
| ewens | 9.335 | [5.32, 16.37] | -189.06 | 0.027 |
| comb | 4.362 | [2.17, 8.76] | -184.96 | 0.199 |

Number of blocks of each size, observed and expected (each model with its own theta_hat):

| size | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | >=9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| observed | 3 | 4 | 7 | 1 | 1 | 2 | 2 | 1 | 0 |
| chain | 3.87 | 4.74 | 3.86 | 2.83 | 1.96 | 1.32 | 0.87 | 0.57 | 0.97 |
| ewens | 8.40 | 3.78 | 2.26 | 1.52 | 1.09 | 0.81 | 0.62 | 0.48 | 2.05 |

Shapes: none of the 7 blocks of size >= 4 is a comb; 2 of the 14 blocks of size >= 3 are chains. The block sizes follow the chain-model partition law much better than the Ewens law, but the shapes reject the chain model: on these data the model is a model of the block sizes only.

## Guttman-type didactics data

Log-likelihoods of the observed block sizes, each model with its own theta_hat (one parameter each). 'chains' / 'combs': number of blocks of size >= 3 that are chains / combs; p_unif: probability of at least as many under uniform trees.

| hierarchy | K | M | theta_hat (chain) | logL Ewens | logL chain | logL comb | chain - Ewens | chains | combs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fraction/entropic | 8 | 4 | 1.27 | -35.53 | -32.25 | -34.20 | +3.28 | 2/3 (p_unif 0.35) | 3/3 (p_unif 0.8) |
| fraction/classical | 7 | 4 | 0.80 | -35.09 | -32.08 | -33.51 | +3.01 | 1/4 (p_unif 0.84) | 2/4 (p_unif 1) |
| timss/entropic | 11 | 3 | 2.79 | -41.87 | -38.04 | -40.72 | +3.83 | 1/2 (p_unif 0.75) | 2/2 (p_unif 1) |
| timss/classical | 7 | 5 | 0.59 | -41.18 | -38.13 | -39.32 | +3.06 | 1/5 (p_unif 0.89) | 4/5 (p_unif 0.82) |
| ecpe/entropic | 22 | 2 | 32.95 | -29.91 | -29.00 | -29.82 | +0.91 | 0/0 (p_unif 1) | 0/0 (p_unif 1) |
| ecpe/classical | 8 | 5 | 0.60 | -54.22 | -50.26 | -51.52 | +3.96 | 5/7 (p_unif 0.028) | 6/7 (p_unif 0.72) |

- entropic intensity, total over the three data sets: chain - Ewens = +8.02, comb - Ewens = +2.56.
- classical intensity, total over the three data sets: chain - Ewens = +10.03, comb - Ewens = +6.15.

Blocks of size >= 3 of the fraction hierarchy (entropic intensity): I13 => I2 => I5 => I9; (I15, (I3, I6)); I17 => I11 => I4.
Loevinger's H of its blocks ranges from 0.51 to 0.89.

![profiles](figures/real_data_profiles.png)
