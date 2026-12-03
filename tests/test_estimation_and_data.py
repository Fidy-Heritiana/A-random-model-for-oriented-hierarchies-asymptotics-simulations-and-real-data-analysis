import pytest

import oriented_chains as oc
from oriented_chains.data import load_animals, load_guttman


def test_mle_animals():
    est = oc.estimate_theta(75, 21, "chain")
    assert est.theta == pytest.approx(1.576, abs=1e-3)
    assert (est.ci_low, est.ci_high) == pytest.approx((0.74, 3.35), abs=0.01)
    assert oc.mle_theta(75, 21, "ewens") == pytest.approx(9.335, abs=1e-3)
    assert oc.GibbsPartition(75, est.theta).mean_blocks() == pytest.approx(21, abs=1e-8)


def test_mle_boundary():
    with pytest.raises(ValueError):
        oc.mle_theta(10, 1)
    with pytest.raises(ValueError):
        oc.mle_theta(10, 10)


def test_animals_data():
    d = load_animals()
    sizes = oc.block_sizes(d["blocks"])
    assert sizes == [8, 7, 7, 6, 6, 5, 4, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1]
    assert max(oc.height(b) for b in d["blocks"]) == 5
    assert sorted(v for b in d["blocks"] for v in oc.leaves(b)) == list(range(1, 76))
    assert not any(oc.is_comb(b) for b in d["blocks"] if oc.size(b) >= 4)
    assert oc.max_partition_loglik(sizes, "chain")[1] == pytest.approx(-183.75, abs=0.01)
    assert oc.max_partition_loglik(sizes, "ewens")[1] == pytest.approx(-189.06, abs=0.01)


def test_guttman_data():
    h = load_guttman()
    f = h["fraction/entropic"]["blocks"]
    assert oc.block_sizes(f) == [4, 3, 3, 2, 2, 2, 2, 2]
    gap = sum(oc.max_partition_loglik(oc.block_sizes(h[f"{d}/entropic"]["blocks"]), "chain")[1]
              - oc.max_partition_loglik(oc.block_sizes(h[f"{d}/entropic"]["blocks"]), "ewens")[1]
              for d in ("fraction", "timss", "ecpe"))
    assert gap == pytest.approx(8.02, abs=0.01)
