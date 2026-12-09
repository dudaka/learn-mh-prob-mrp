"""Log-linear (Markov-logic) belief base over a fixed clause vocabulary.

P_theta(world) propto exp(sum_c theta_c * [world |= clause_c])   (D1/D2).
P_theta(formula) = (1/Z) sum_{world |= formula} exp(<theta, f(world)>).

This is the hypothesis representation of ALGORITHMS.md A0.1: theta is the
log-linear parameter vector over the clause vocabulary. The ground-truth
M_H* is one such theta (the active clauses at their weights, everything
else at 0); the learner searches over theta in the same space.

Semantics verified against Vasileiou's utils_PLMRP.probability in
check_equiv.py (the "verify weight->probability semantics first" mandate).
"""

from __future__ import annotations

import numpy as np

from .worlds import WorldSet


class LogLinearModel:
    """A clause vocabulary plus weights theta, over a shared WorldSet."""

    def __init__(self, worlds: WorldSet, clauses: list[tuple[int, ...]],
                 theta: np.ndarray | None = None):
        self.worlds = worlds
        self.clauses = [tuple(c) for c in clauses]
        self.features = worlds.feature_matrix(self.clauses)  # (2^n, m)
        if theta is None:
            theta = np.zeros(len(self.clauses))
        self.theta = np.asarray(theta, dtype=float)

    @property
    def world_logweights(self) -> np.ndarray:
        return self.features @ self.theta  # (2^n,)

    def prob(self, formula) -> float:
        """P_theta(formula): marginal mass of worlds satisfying the formula."""
        lw = self.world_logweights
        lw = lw - lw.max()  # stabilize
        w = np.exp(lw)
        mask = self.worlds.formula_mask(formula)
        return float(w[mask].sum() / w.sum())
