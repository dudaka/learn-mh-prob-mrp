"""Oracle simulator over a known M_H* (the contribution -- A0.3).

PASSIVE (realizes T1's sampling): consumes a PAIR (eps_i, eps_j) drawn
i.i.d. from an exogenous distribution D over E x E (the agent does NOT
choose the pair) and returns the binary preference

    y = +1  if  P_{theta*}(eps_i) > P_{theta*}(eps_j),  else -1

with the `-1` branch covering `<` and the exact tie `=` (L1 Step 3). By
A1b the label equals g_{theta*}(eps_i, eps_j), so the sample is realizable
and noise-free (A1a).

ACTIVE (realizes T2's four-response oracle; D4, Branch B): consumes an
agent-CHOSEN explanation eps and returns its categorical status plus, on
rejection, a minimal VIOLATION CERTIFICATE omega -- a minimal subset of
M_H*'s own clauses whose removal restores acceptance. Only (T,T)/(*,omega)
and the categorical status are load-bearing for T2.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


class PassiveOracle:
    """Realizable, noise-free pairwise preference oracle over M_H* (A1a/A1b)."""

    def __init__(self, mh_star, pool):
        self.mh_star = mh_star
        self.pool = pool
        # Precompute the hidden plausibilities once (the human's internal scalar).
        self._p = np.array([mh_star.prob(eps) for eps in pool])

    def compare(self, i: int, j: int) -> int:
        """+1 if eps_i strictly more plausible than eps_j, else -1 (tie -> -1)."""
        return 1 if self._p[i] > self._p[j] else -1

    def true_scores(self) -> np.ndarray:
        return self._p


class ActiveOracle:
    """Four-response oracle over a hidden M_H* with latent threshold tau (A0.3).

    The agent sees only the categorical RESPONSE, never tau. On a rejected
    eps the oracle returns a minimal depressor set omega: a smallest subset
    W of M_H*'s clauses whose REMOVAL (weights -> 0, an exp(0)=1 contribution,
    L2) lifts P(eps) back to >= tau. The subset search (not leave-one-out)
    returns the JOINT W that clauses only-jointly-removable would hide (Catch
    A). This is SIMULATOR compute, exponential in |supp(M_H*)|, with zero
    bearing on the agent's sample complexity (L5 / carry-forward #3).
    """

    def __init__(self, mh_star, tau: float):
        self.mh_star = mh_star
        self.tau = tau
        self.n_omega_queries = 0    # count of (*,omega) certificates served

    def categorical_status(self, eps) -> int:
        """c_{theta*}(eps) = 1[P_{theta*}(eps) >= tau]."""
        return int(self.mh_star.prob(eps) >= self.tau)

    def query(self, eps):
        """Return ('accept', None) or ('violated', frozenset(omega_clauses))."""
        if self.categorical_status(eps) == 1:
            return "accept", None
        omega = self._minimal_depressor(eps)
        self.n_omega_queries += 1
        return "violated", omega

    def _prob_with_zeroed(self, eps, zero_idx) -> float:
        theta = self.mh_star.theta.copy()
        theta[list(zero_idx)] = 0.0
        m = self.mh_star
        from .model import LogLinearModel
        return LogLinearModel(m.worlds, m.clauses, theta).prob(eps)

    def _minimal_depressor(self, eps) -> frozenset:
        """Smallest-cardinality clause set whose removal lifts P(eps) >= tau."""
        idxs = range(len(self.mh_star.clauses))
        for k in range(1, len(self.mh_star.clauses) + 1):
            for combo in combinations(idxs, k):
                if self._prob_with_zeroed(eps, combo) >= self.tau:
                    return frozenset(self.mh_star.clauses[i] for i in combo)
        return frozenset()   # no removal restores acceptance (degenerate)


def sample_pairs(n_pool: int, n_samples: int, rng) -> list[tuple[int, int]]:
    """Draw n_samples ordered distinct pairs i.i.d. from D = uniform over E x E.

    Ordered (i, j) with i != j: the order carries the +1/-1 label direction;
    the agent has no say in which pair arrives (passive, A0.3).
    """
    out = []
    while len(out) < n_samples:
        i, j = rng.integers(0, n_pool, size=2)
        if i != j:
            out.append((int(i), int(j)))
    return out
