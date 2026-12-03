import oriented_chains as oc


def test_chain_helpers():
    t = oc.chain([3, 1, 2, 5])
    assert t == (((3, 1), 2), 5)
    assert oc.is_chain(t) and oc.is_comb(t)
    assert oc.height(t) == 3 and oc.size(t) == 4
    assert oc.to_string(t) == "3 => 1 => 2 => 5"
    right = (1, (2, 3))
    assert not oc.is_chain(right) and oc.is_comb(right)
    balanced = ((1, 2), (3, 4))
    assert not oc.is_comb(balanced) and oc.height(balanced) == 2
    assert oc.to_string(balanced) == "((1, 2), (3, 4))"
