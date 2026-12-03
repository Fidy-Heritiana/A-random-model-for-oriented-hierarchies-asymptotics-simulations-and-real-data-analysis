# Real data

Only the oriented hierarchies are stored here (block structure and trees), not the raw answer tables.

## `animals_chic.json`

Oriented hierarchy of 75 characteristics of animals, from a questionnaire designed by R. Gras's team; the hierarchy was built by the CHIC software. The exact structure was reconstructed from the vector drawing of the published figure: 75 leaves, 54 merges, hence 21 blocks of sizes 8, 7, 7, 6, 6, 5, 4, 3 (×7), 2 (×4), 1 (×3). The largest block has 8 variables and the maximal height is 5. The variables are numbered 1 to 75 from left to right in the figure.

## `guttman_hierarchies.json`

Oriented hierarchies of three didactics data sets, of Guttman type (items that are mastered in a roughly fixed order):

| key | data | students × items |
|---|---|---|
| `fraction/...` | fraction subtraction (Tatsuoka) | 536 × 20 |
| `timss/...` | TIMSS 2003, US 8th graders, booklet 1 | 757 × 23 |
| `ecpe/...` | ECPE grammar test | 2922 × 28 |

The raw data come from the R package [CDM](https://CRAN.R-project.org/package=CDM) (GPL ≥ 2). The hierarchies were built with the exact maximal-cohesion rule of the repository [oriented-hierarchies-sia](https://github.com/Fidy-Heritiana/oriented-hierarchies-sia), with Gras's entropic intensity (`.../entropic`, main analysis) or classical intensity (`.../classical`). Items are labelled `I1`–`I20`, `T1`–`T23` and `E1`–`E28` in the column order of the CDM tables. For each block of size at least 2, `loevinger_H` gives Loevinger's H of the scale read in the order of the leaves.

To rebuild this file from the raw data:

```bash
python analysis/build_guttman_hierarchies.py --sia /path/to/oriented-hierarchies-sia
```
