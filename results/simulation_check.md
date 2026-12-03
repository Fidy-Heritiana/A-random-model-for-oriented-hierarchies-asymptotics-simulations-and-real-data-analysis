# Validation of the samplers

## n = 8, theta = 1.576, 20000 samples per method

Observed acceptance rate of the test: 0.2041; exact value n! h_n / theta^(n) = 0.2017.

| method | mean K | chi2 p-value (law of K) | mean M | chi2 p-value (law of M) |
|---:|---:|---:|---:|---:|
| rejection (steps 1-3) | 4.4587 | 0.925 | 3.1060 | 0.675 |
| exact recursive sampler | 4.4489 | 0.961 | 3.1122 | 0.478 |
| exact law | 4.4524 |  | 3.1137 |  |

## n = 500, theta = 1.0, 5000 samples of the exact sampler

- mean of K: 61.776 (exact 61.699); variance 22.604 (exact 22.365); chi2 p-value for the law of K: 0.882
- H_n = M_n - 1 on every sample: True
- P(M_n <= m), empirical vs exact: m=20: 0.030 vs 0.032, m=30: 0.635 vs 0.629, m=40: 0.933 vs 0.937, m=50: 0.990 vs 0.991

## Without the test (Ewens--Catalan), theta = 1, 2000 samples

The partition is an Ewens partition: about theta log n blocks, against n^(3/5) in the chain model.

| n | mean K, simulated | Ewens exact | chain model exact | samples made of chains only | P(yes) exact |
|---:|---:|---:|---:|---:|---:|
| 100 | 5.206 | 5.187 | 21.877 | 0/2000 | 10^-36.4 |
| 1000 | 7.543 | 7.485 | 95.539 | 0/2000 | 10^-497.0 |
