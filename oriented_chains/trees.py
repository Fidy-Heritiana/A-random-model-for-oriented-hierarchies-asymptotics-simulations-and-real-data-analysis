"""Small helpers for the trees carried by the blocks of an oriented hierarchy.

A tree is either a leaf (any non-tuple value, usually an int or a str) or a
pair ``(left, right)`` of trees.  A *chain* ``a1 => a2 => ... => am`` is the
left comb ``((...((a1, a2), a3)...), am)``.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Sequence

Tree = Any


def is_leaf(t: Tree) -> bool:
    return not isinstance(t, tuple)


def as_tree(t: Tree) -> Tree:
    """Convert nested lists (as read from JSON) into nested tuples."""
    if isinstance(t, list):
        if len(t) != 2:
            raise ValueError("an internal node must have exactly two children")
        return (as_tree(t[0]), as_tree(t[1]))
    return t


def leaves(t: Tree) -> List:
    """Leaves of ``t`` from left to right (iterative, safe for deep trees)."""
    out, stack = [], [t]
    while stack:
        u = stack.pop()
        if is_leaf(u):
            out.append(u)
        else:
            stack += [u[1], u[0]]
    return out


def size(t: Tree) -> int:
    return len(leaves(t))


def height(t: Tree) -> int:
    """Number of internal nodes on the longest root-to-leaf path (a leaf has height 0)."""
    best, stack = 0, [(t, 0)]
    while stack:
        u, d = stack.pop()
        if is_leaf(u):
            best = max(best, d)
        else:
            stack += [(u[0], d + 1), (u[1], d + 1)]
    return best


def is_chain(t: Tree) -> bool:
    """True if ``t`` is a left comb, i.e. a chain a1 => a2 => ... => am."""
    while not is_leaf(t):
        if not is_leaf(t[1]):
            return False
        t = t[0]
    return True


def is_comb(t: Tree) -> bool:
    """True if every internal node has at least one leaf child (left, right or mixed comb)."""
    stack = [t]
    while stack:
        u = stack.pop()
        if is_leaf(u):
            continue
        if not (is_leaf(u[0]) or is_leaf(u[1])):
            return False
        stack += [u[0], u[1]]
    return True


def chain(seq: Sequence) -> Tree:
    """The chain seq[0] => seq[1] => ... as a left comb."""
    if len(seq) == 0:
        raise ValueError("a chain has at least one element")
    t = seq[0]
    for x in seq[1:]:
        t = (t, x)
    return t


def to_string(t: Tree, arrow: bool = True) -> str:
    """Readable form: chains as ``a => b => c`` (if ``arrow``), other trees with parentheses."""
    if arrow and is_chain(t):
        return " => ".join(str(x) for x in leaves(t))
    if is_leaf(t):
        return str(t)
    return "(" + to_string(t[0], False) + ", " + to_string(t[1], False) + ")"


def block_sizes(blocks: Iterable[Tree]) -> List[int]:
    """Sizes of the blocks, in decreasing order."""
    return sorted((size(b) for b in blocks), reverse=True)
