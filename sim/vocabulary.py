"""The dense Horn-3 clause vocabulary -- the R^m the passive learner lives in.

A1 (PassiveLearn) has no channel to prune the vocabulary, so it carries the
full set of candidate Horn-3 clauses over the n atoms: every clause of <= 3
literals with AT MOST ONE positive literal (Horn). |vocabulary| = O(n^3) = m.
The ground-truth M_H* clauses are a subset of this vocabulary, so the class
G = {g_theta : theta in R^m} contains the truth -> the sample is realizable
(A1b) and a zero-error theta_hat exists (T1 S1).
"""

from __future__ import annotations

from itertools import combinations


def horn3_vocabulary(atoms: list[int]) -> list[tuple[int, ...]]:
    """All Horn clauses of 1..3 literals over `atoms` (<= 1 positive literal)."""
    clauses: list[tuple[int, ...]] = []
    for size in (1, 2, 3):
        for combo in combinations(atoms, size):
            # assign each chosen atom a sign; keep assignments with <= 1 positive
            for pos_choice in _at_most_one_positive(size):
                lits = tuple(a if pos else -a for a, pos in zip(combo, pos_choice))
                clauses.append(lits)
    return clauses


def _at_most_one_positive(size: int):
    """Sign patterns over `size` atoms with at most one True (positive)."""
    yield (False,) * size                      # all negative
    for k in range(size):                      # exactly one positive at slot k
        pat = [False] * size
        pat[k] = True
        yield tuple(pat)
