# Number of blocks $K_n$ (chain model, theta = 1)

## Exact mean and variance vs the asymptotic expansions

C1 n^{3/5} is the first-order term; 'theorem' adds -(2/5)(3 pi theta)^{4/5} n^{1/5}; '3 terms' adds the constant 4 theta/3 + 1/5 (mean) or uses (2/5) C1 n^{3/5} - (8/25)(3 pi theta)^{4/5} n^{1/5} + 4 theta/3 (variance).

| n | E[K_n] exact | C1 n^{3/5} | theorem | 3 terms | Var exact | (2/5) C1 n^{3/5} | 3 terms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 21.877 | 25.919 | 19.873 | 21.406 | 7.355 | 10.368 | 6.864 |
| 300 | 44.556 | 50.106 | 42.574 | 44.108 | 15.837 | 20.042 | 15.350 |
| 1000 | 95.539 | 103.185 | 93.603 | 95.136 | 35.393 | 41.274 | 34.941 |
| 3000 | 189.426 | 199.476 | 187.539 | 189.072 | 71.977 | 79.790 | 71.574 |

## Law of K_1000

Exact: mean 95.539, sd 5.949, skewness 0.058; Kolmogorov distance to the normal law 0.0039.
Exact sampler (4000 samples): mean 95.755, sd 5.988.

![mean](figures/mean_blocks.png)

![law](figures/law_K1000.png)
