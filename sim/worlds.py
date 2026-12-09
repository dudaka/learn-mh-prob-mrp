"""Enumerate the 2^n propositional worlds and clause satisfaction.

The simulator works in the SMALL-n regime by design (ABLATION_LOG keeps
domains tiny -- it bounds SAMPLE cost, not compute). Enumerating all 2^n
worlds directly makes the log-linear marginal P_theta(eps) an exact dense
linear-algebra call, so the learner's inner loop needs no MaxSAT.

Atoms are 1-indexed positive ints (Vasileiou convention). A literal is a
signed int: +a means atom a true, -a means atom a false. A clause is a
sequence of literals (satisfied iff ANY literal holds). A formula is a
sequence of clauses (satisfied iff ALL clauses hold).
"""

from __future__ import annotations

import numpy as np


class WorldSet:
    """All 2^n assignments over a fixed atom list, with clause masks."""

    def __init__(self, atoms: list[int]):
        self.atoms = list(atoms)
        self.n = len(atoms)
        self._index = {a: i for i, a in enumerate(self.atoms)}
        # truth[w, i] = value of atoms[i] in world w
        grid = np.indices((2,) * self.n).reshape(self.n, -1).T
        self.truth = grid.astype(bool)  # shape (2^n, n)

    @property
    def size(self) -> int:
        return self.truth.shape[0]

    def clause_mask(self, clause: tuple[int, ...]) -> np.ndarray:
        """Boolean array over worlds: True where the clause is satisfied."""
        sat = np.zeros(self.size, dtype=bool)
        for lit in clause:
            col = self.truth[:, self._index[abs(lit)]]
            sat |= col if lit > 0 else ~col
        return sat

    def formula_mask(self, clauses) -> np.ndarray:
        """Boolean array over worlds: True where ALL clauses are satisfied."""
        mask = np.ones(self.size, dtype=bool)
        for c in clauses:
            mask &= self.clause_mask(tuple(c))
        return mask

    def feature_matrix(self, clauses) -> np.ndarray:
        """F[w, c] = 1.0 if world w satisfies clause c. Shape (2^n, len)."""
        cols = [self.clause_mask(tuple(c)) for c in clauses]
        if not cols:
            return np.zeros((self.size, 0))
        return np.stack(cols, axis=1).astype(float)
