"""Rebuild data/guttman_hierarchies.json from the raw data (optional).

The three didactics data sets (fraction subtraction, TIMSS 2003, ECPE) and the
construction of the oriented hierarchies come from the repository
https://github.com/Fidy-Heritiana/oriented-hierarchies-sia (data taken from
the R package CDM, GPL >= 2).  The hierarchy of each data set is built with
the exact reference rule of that repository: implication intensity (Gras'
entropic or classical intensity), frequency order imposed, pair cohesion, and
merge of the pair of classes with maximal geometric cohesion.

Usage:
    python analysis/build_guttman_hierarchies.py --sia /path/to/oriented-hierarchies-sia
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"fraction": ("I", "Fraction subtraction (Tatsuoka), 536 students x 20 items"),
            "timss": ("T", "TIMSS 2003, 757 US 8th graders x 23 mathematics items"),
            "ecpe": ("E", "ECPE grammar test, 2922 examinees x 28 items")}


def loevinger_h(X, seq):
    """Loevinger's H of the scale x1 => x2 => ... (Guttman errors: x_i = 1 and x_j = 0, i < j)."""
    if len(seq) < 2:
        return None
    N, p = X.shape[0], X.mean(axis=0)
    obs = exp_ = 0.0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            a, b = seq[i], seq[j]
            obs += np.sum((X[:, a] == 1) & (X[:, b] == 0))
            exp_ += N * p[a] * (1 - p[b])
    return round(1 - obs / exp_, 4) if exp_ > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sia", required=True, type=Path, help="path to a clone of oriented-hierarchies-sia")
    args = ap.parse_args()
    sys.path.insert(0, str(args.sia / "code"))
    from ohier import (classical_intensity, entropic_intensity, exact_heap,
                       impose_frequency_order, pair_cohesion)

    out = {"description": "Oriented hierarchies of three didactics data sets, built with the exact "
                          "maximal-cohesion rule of https://github.com/Fidy-Heritiana/oriented-hierarchies-sia "
                          "(raw data: R package CDM). Trees are nested pairs of item labels; "
                          "loevinger_H is given for each block of size >= 2, read in the order of its leaves.",
           "hierarchies": {}}
    for name, (prefix, label) in DATASETS.items():
        X = (pd.read_csv(args.sia / "data" / f"{name}_data.csv").to_numpy() > 0).astype(int)
        for intensity, f in (("entropic", entropic_intensity), ("classical", classical_intensity)):
            H = exact_heap(pair_cohesion(impose_frequency_order(f(X), X)))
            tree = {(i,): f"{prefix}{i + 1}" for i in range(X.shape[1])}
            for a, b, _ in H.merges:
                tree[tuple(a) + tuple(b)] = [tree[tuple(a)], tree[tuple(b)]]
            blocks = [tree[tuple(r)] for r in H.roots]
            out["hierarchies"][f"{name}/{intensity}"] = {
                "data": label, "N": int(X.shape[0]), "n": int(X.shape[1]), "intensity": intensity,
                "blocks": blocks,
                "loevinger_H": [loevinger_h(X, list(r)) for r in H.roots]}
    path = ROOT / "data" / "guttman_hierarchies.json"
    path.write_text(json.dumps(out, indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
