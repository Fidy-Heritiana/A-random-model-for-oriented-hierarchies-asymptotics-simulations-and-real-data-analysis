import numpy as np
import pytest

import oriented_chains as oc
from oriented_chains import asymptotics as A
from oriented_chains.model import log_weights


def test_closed_form_of_S():
    j = np.arange(1, 6000)
    ls = log_weights("chain", 5999)[1:]
    for z in (0.3, 2.0, 3.7):
        assert A.S(z) == pytest.approx(np.exp(j * np.log(z) + ls).sum(), rel=1e-12)
        assert A.S_prime(z) == pytest.approx((j * np.exp((j - 1) * np.log(z) + ls)).sum(), rel=1e-12)


def test_saddle_point():
    assert A.delta_n(3000, 1) == pytest.approx(0.0940, abs=1e-4)
    for n in (10 ** 4, 10 ** 6):
        d0 = A.delta_0(n, 1.0)
        assert A.delta_n(n, 1.0) == pytest.approx(d0 * (1 - 0.6 * d0), rel=2 * d0 ** 2)


def test_mean_and_variance_expansions():
    for n in (1000, 3000):
        g = oc.GibbsPartition(n, 1.0)
        assert g.mean_blocks() - A.mean_blocks(n, 1.0, 3) == pytest.approx(0, abs=0.5)
        assert g.var_blocks() - A.var_blocks(n, 1.0, 3) == pytest.approx(0, abs=0.5)
    # the error of the 3-term expansion decreases
    errs = [abs(oc.GibbsPartition(n, 2.0).mean_blocks() - A.mean_blocks(n, 2.0, 3)) for n in (300, 3000)]
    assert errs[1] < errs[0]


def test_log_h_expansion():
    errs = [oc.GibbsPartition(n, 1.0).log_h[n] - A.log_h(n, 1.0) for n in (300, 1000, 3000)]
    assert errs == pytest.approx([0.387, 0.346, 0.302], abs=2e-3)


def test_gumbel_and_poisson_values():
    assert A.max_block_cdf([60, 80, 100], 3000, 1.0) == pytest.approx([0.174, 0.766, 0.960], abs=1e-3)
    assert A.max_block_cdf([60, 80, 100], 3000, 1.0, exact_saddle=False) == pytest.approx([0.289, 0.845, 0.977], abs=1e-3)
    assert [A.max_block_cdf_tail(m, 3000, 1.0) for m in (60, 80, 100)] == pytest.approx([0.218, 0.786, 0.964], abs=1e-3)
    assert A.poisson_parameter([1, 3], 1.0) == pytest.approx([4, 32 / 3])
    assert A.poisson_parameter(3, 1.0, 1000) == pytest.approx(6.754, abs=1e-3)
