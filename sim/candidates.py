"""Candidate-explanation pool for the Skeptical Patient (A0.2).

The full framework draws candidates as SMUSes of `eps /\\ ¬phi` from the
agent's KB (A4 -- each entails phi). For the Discover sanity check we use a
small hand-built pool of phi-entailing explanations spanning a range of
plausibility P(eps), and ASSERT entailment of phi explicitly (so the
EP-ties / rank-by-P(eps) reduction of Corollary 1 holds for every member).

The pool is exogenous to the sample bound (L1: capacity is independent of
|E|); it only has to give the ranking task more than the two-candidate
degenerate case of A3.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .worlds import WorldSet

# Each explanation entails phi=bacterial(1) under M_H*'s vocabulary.
# Spread of P(eps) comes from different evidence routes + inert conjuncts.
POOL = {
    "assert_bact": [[1]],                                 # bacterial asserted   P*=0.245
    "culture": [[5], [-5, 1]],                            # eps_culture          P*=0.122
    "culture+notviral": [[5], [-5, 1], [-2]],             # culture, not-viral   P*=0.100
    "culture+crp": [[5], [-5, 1], [4]],                   # culture, high_CRP    P*=0.061
    "fever_crp": [[3], [4], [-3, -4, 1]],                 # eps_fever            P*=0.029
    "fever_crp+notviral": [[3], [4], [-3, -4, 1], [-2]],  # fever, not-viral     P*=0.018
    "fever_crp+culture": [[3], [4], [-3, -4, 1], [5]],    # fever + culture too  P*=0.015
}


def pool_clauses() -> list[list[list[int]]]:
    return list(POOL.values())


def pool_names() -> list[str]:
    return list(POOL.keys())


def entails_phi(worlds: WorldSet, eps, phi) -> bool:
    """eps |= phi iff every world satisfying eps also satisfies phi."""
    eps_mask = worlds.formula_mask(eps)
    phi_mask = worlds.formula_mask(phi)
    return bool((eps_mask & ~phi_mask).sum() == 0)


# Building blocks for the EXTENDED Skeptical-Patient pool (Stage Establish).
_BUNDLES = [[[5], [-5, 1]], [[3], [4], [-3, -4, 1]]]  # culture / fever routes
_EXTRAS = [[2], [-2], [3], [-3], [4], [-4], [5], [-5]]


def extended_skeptical_pool(model, worlds: WorldSet, phi):
    """Deterministic phi-entailing pool on the locked M_H* (no randomness).

    Each route bundle conjoined with subsets of inert observation literals,
    filtered to satisfiable phi-entailers and deduped by P*. Returns
    (pool, masks, true_scores) sorted by P* descending -- a richer ranking
    task than the 2-candidate A3 case, on the SAME locked example (faithful,
    not synthetic). Small n -> small capacity q, so the proper learner
    reaches consistency reliably and the realizable 1/eps rate is visible.
    """
    pool = [[[1]]]
    scores = [model.prob([[1]])]
    seen = {round(scores[0], 6)}
    for bundle in _BUNDLES:
        for k in range(len(_EXTRAS)):
            for combo in combinations(range(len(_EXTRAS)), k):
                eps = [list(c) for c in bundle] + [_EXTRAS[i] for i in combo]
                if worlds.formula_mask(eps).sum() == 0:
                    continue
                if not entails_phi(worlds, eps, phi):
                    continue
                p = model.prob(eps)
                key = round(p, 6)
                if p > 0 and key not in seen:
                    seen.add(key)
                    pool.append(eps)
                    scores.append(p)
    order = np.argsort(-np.array(scores))
    pool = [pool[i] for i in order]
    masks = np.array([worlds.formula_mask(pool[i]) for i in range(len(pool))])
    return pool, masks, np.array(scores)[order]
