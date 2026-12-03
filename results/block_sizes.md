# Block sizes (chain model, theta = 1)

## Blocks of size m: exact law of X_n(m) vs Poisson laws

In brackets: total variation distance between the exact law of X_n(m) and the Poisson law. mu_{n,m} = theta z_n^m / binom(2m-2, m-1) (exact saddle point z_n), mu_m = theta 4^m / binom(2m-2, m-1) (limit for fixed m), and 4 sqrt(pi) theta sqrt(m) e^{-m Delta_0} (regime m -> infinity).

| n | m | E[X_n(m)] exact | Poisson(mu_{n,m}) | Poisson(mu_m) | Poisson(4 sqrt(pi m) e^{-m Delta_0}) |
|---:|---:|---:|---:|---:|---:|
| 1000 | 1 | 3.437 | 3.435 (0.0005) | 4.000 (0.117) | 6.073 (0.462) |
| 1000 | 3 | 6.766 | 6.754 (0.0021) | 10.667 (0.496) | 7.719 (0.141) |
| 1000 | 30 | 0.395 | 0.397 (0.0036) | 38.345 (1.000) | 0.374 (0.017) |
| 3000 | 3 | 7.937 | 7.932 (0.0008) | 10.667 (0.347) | 9.104 (0.159) |
| 3000 | 10 | 8.049 | 8.036 (0.0033) | 21.567 (0.931) | 8.269 (0.031) |
| 3000 | 30 | 1.986 | 1.983 (0.0057) | 38.345 (1.000) | 1.949 (0.013) |

## Largest block M_n, n = 3000 (Delta_n = 0.0940, Delta_0 = 0.0997)

Gumbel law: P(Delta_n M_n - y_n <= x) -> exp(-e^{-x}), y_n = (3/5) log n + (1/2) log((3/5) log n) + log lambda_theta. In the chain model the maximal height is H_n = M_n - 1, so the same table gives the law of H_n + 1.

| m | P(M_n <= m) exact | exp(-theta R_m(z_n)) | Gumbel, exact Delta_n | Gumbel, Delta_0 |
|---:|---:|---:|---:|---:|
| 60 | 0.206 | 0.218 | 0.173 | 0.289 |
| 80 | 0.791 | 0.786 | 0.766 | 0.845 |
| 100 | 0.966 | 0.964 | 0.960 | 0.977 |

Exact quantiles of M_3000: 5% 54, median 69, 95% 96; first-order scale C3 n^(2/5) log n = 48.2 (the log log n correction in y_n matters at every realistic n).

![largest block](figures/largest_block.png)
