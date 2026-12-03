"""Random generation.

``chain_hierarchy(n, theta)``
    Exact sampler of the chain model (recursive method).  The block sizes are
    drawn one after the other: the block of a given element among q
    remaining ones has size m with probability
    p_q(m) = theta m s_m h_{q-m} / (q h_q).  A uniform permutation of the
    variables is then cut into consecutive segments of these sizes, and each
    segment (a1, ..., am) is read as the chain a1 => a2 => ... => am.
    Precomputation O(n^2) (pass ``model`` to reuse it), then O(n) per sample.

``chain_hierarchy_by_rejection(n, theta)``
    The three-step experiment that defines the model: Ewens partition,
    uniform oriented hierarchy on each block, and acceptance only if every
    block is a chain.  Exact but exponentially slow (acceptance probability
    about 0.2 for n = 8 and 1e-23 for n = 75); useful only to check the exact
    sampler on small n.

``ewens_catalan_hierarchy(n, theta)``
    Steps 1-2 only (no test): an Ewens partition and a uniform oriented
    hierarchy on each block (uniform order of the variables, uniform binary
    tree drawn by Remy's algorithm).  Comparison model.

A hierarchy is returned as a list of blocks; each block is a tree in the
format of :mod:`oriented_chains.trees` (nested pairs, leaves = variables
1..n).  All functions take an optional ``rng`` (``numpy.random.Generator``
or seed).
"""
from __future__ import annotations

from math import log
from typing import List, Optional, Sequence

import numpy as np

from .model import GibbsPartition
from .trees import Tree, chain, is_chain


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


# ---------------------------------------------------------------------------
# Chain model: exact recursive sampler
# ---------------------------------------------------------------------------

def chain_block_sizes(n: int, theta: float, rng=None, model: Optional[GibbsPartition] = None,
                      chunk: int = 64) -> List[int]:
    """Block sizes of a chain-model hierarchy, in order of drawing."""
    rng = _rng(rng)
    g = model if model is not None else GibbsPartition(n, theta, "chain")
    if g.n != n or g.theta != float(theta):
        raise ValueError("model does not match (n, theta)")
    lt, ls, lh = log(g.theta), g.log_s, g.log_h
    sizes, q = [], n
    while q > 0:
        u, acc, start, m = rng.random(), 0.0, 1, q
        while start <= q:                      # scan m = 1, 2, ... by chunks
            stop = min(q, start + chunk - 1)
            mm = np.arange(start, stop + 1)
            p = np.exp(lt + np.log(mm) + ls[mm] + lh[q - mm] - log(q) - lh[q])
            c = acc + np.cumsum(p)
            i = int(np.searchsorted(c, u, side="right"))
            if i < len(c):
                m = start + i
                break
            acc, start = c[-1], stop + 1
        sizes.append(m)
        q -= m
    return sizes


def chain_hierarchy(n: int, theta: float, rng=None, model: Optional[GibbsPartition] = None) -> List[Tree]:
    """Exact sample of the chain model on the variables 1..n (list of chains)."""
    rng = _rng(rng)
    sizes = chain_block_sizes(n, theta, rng, model)
    perm = rng.permutation(np.arange(1, n + 1)).tolist()
    blocks, start = [], 0
    for m in sizes:
        blocks.append(chain(perm[start:start + m]))
        start += m
    return blocks


# ---------------------------------------------------------------------------
# Ewens partition and uniform trees
# ---------------------------------------------------------------------------

def ewens_partition(n: int, theta: float, rng=None) -> List[List[int]]:
    """Ewens partition of {1..n} by the Chinese restaurant process, in time O(n).

    Element i+1 opens a new block with probability theta/(theta+i), otherwise
    it joins the block of a uniformly chosen earlier element (that is, block b
    with probability |b|/(theta+i)).
    """
    if theta <= 0:
        raise ValueError("theta must be positive")
    rng = _rng(rng)
    block_of: List[int] = []
    blocks: List[List[int]] = []
    u = rng.random(n)
    for i in range(n):
        if u[i] < theta / (theta + i):
            block_of.append(len(blocks))
            blocks.append([i + 1])
        else:
            b = block_of[int(rng.integers(i))]
            block_of.append(b)
            blocks[b].append(i + 1)
    return blocks


def uniform_tree(variables: Sequence, rng=None) -> Tree:
    """Uniform oriented hierarchy on a block, by Remy's algorithm (time O(m)).

    Leaf k is inserted at step k next to a uniform node among the 2k-1 nodes,
    on a uniform side.  The 2^{m-1} (2m-3)!! = N_m = m! C_{m-1} outcomes are
    the N_m hierarchies on the block (shape and order of the variables), each
    with the same probability.
    """
    rng = _rng(rng)
    m = len(variables)
    if m == 0:
        raise ValueError("a block has at least one variable")
    size = 2 * m - 1
    left, right, parent = [-1] * size, [-1] * size, [-1] * size
    label = [-1] * size
    label[0], used, root = 0, 1, 0
    for k in range(1, m):
        x = int(rng.integers(used))                 # uniform node among the 2k-1 nodes
        y, z = used, used + 1                       # new internal node y, new leaf z
        used += 2
        label[z] = k
        p = parent[x]
        if p == -1:
            root = y
        elif left[p] == x:
            left[p] = y
        else:
            right[p] = y
        parent[y] = p
        if rng.random() < 0.5:
            left[y], right[y] = x, z
        else:
            left[y], right[y] = z, x
        parent[x] = parent[z] = y
    built, stack = {}, [(root, False)]
    while stack:
        v, done = stack.pop()
        if label[v] >= 0:
            built[v] = variables[label[v]]
        elif done:
            built[v] = (built.pop(left[v]), built.pop(right[v]))
        else:
            stack += [(v, True), (right[v], False), (left[v], False)]
    return built[root]


def ewens_catalan_hierarchy(n: int, theta: float, rng=None) -> List[Tree]:
    """Steps 1-2 of the experiment: Ewens partition and uniform trees (no test)."""
    rng = _rng(rng)
    return [uniform_tree(b, rng) for b in ewens_partition(n, theta, rng)]


def chain_hierarchy_by_rejection(n: int, theta: float, rng=None, max_tries: int = 10 ** 6):
    """Steps 1-3 literally: repeat steps 1-2 until every block is a chain.

    Returns ``(hierarchy, number_of_tries)``.  Only for small n.
    """
    rng = _rng(rng)
    for tries in range(1, max_tries + 1):
        h = ewens_catalan_hierarchy(n, theta, rng)
        if all(is_chain(t) for t in h):
            return h, tries
    raise RuntimeError("no accepted hierarchy after max_tries attempts")
