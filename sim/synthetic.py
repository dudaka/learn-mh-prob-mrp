"""Synthetic instance generator for Stage Establish / Differentiate.

Scales the Skeptical-Patient setup to n atoms with a larger candidate pool,
so that with N << K^2 training pairs GENERALIZATION (not pool exhaustion)
governs err_D -- the regime where the realizable T1 rate is visible.

An instance has:
  - worlds over n atoms (phi = atom 1);
  - a random weighted Horn-3 M_H* drawn FROM the dense vocabulary (so the
    truth lies in the learner's class -> realizable, A1b);
  - a pool of phi-entailing explanations with distinct plausibilities P*.

Explanations are self-contained phi-derivations: a fixed ROUTE gadget over
low atoms forces atom 1, and a random subset of OBSERVATION literals over
the remaining atoms shifts P* under M_H*. The route guarantees eps |= phi;
observation atoms are disjoint from the route, so eps stays satisfiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import LogLinearModel
from .vocabulary import horn3_vocabulary
from .worlds import WorldSet

# Routes to phi=atom 1 (each clause set, on its own, entails atom 1).
ROUTES = [
    [[2], [3], [-2, -3, 1]],   # atoms 2,3 -> bacterial
    [[4], [-4, 1]],            # atom 4 -> bacterial
]
ROUTE_ATOMS = {1, 2, 3, 4}


@dataclass
class Instance:
    n: int
    worlds: WorldSet
    mh_star: LogLinearModel
    vocabulary: list
    pool: list                 # list of explanation formulas
    pool_masks: np.ndarray     # (K, 2^n) bool
    true_scores: np.ndarray    # P*(eps) per pool member


def _random_mh_star(worlds, vocabulary, rng, k_clauses) -> LogLinearModel:
    """A random weighted Horn-3 belief base: k random clauses + skeptical prior."""
    idx = rng.choice(len(vocabulary), size=min(k_clauses, len(vocabulary)),
                     replace=False)
    clauses = [vocabulary[i] for i in idx]
    weights = list(rng.uniform(0.5, 2.5, size=len(clauses)))
    if (-1,) not in clauses:                       # skeptical not-bacterial prior
        clauses.append((-1,))
        weights.append(1.0)
    return LogLinearModel(worlds, clauses, np.array(weights))


def make_instance(n: int, seed: int = 0, pool_size: int = 120,
                  k_clauses: int = 8, min_gap: float = 0.0) -> Instance:
    """Build a synthetic instance.

    min_gap > 0 enforces a minimum absolute separation between any two pool
    plausibilities P*, so every candidate pair has a non-vanishing power-gap
    (surrogate margin). This isolates the SAMPLE-complexity rate (E1) from the
    surrogate-optimizer's vanishing-margin failure on near-tied tails -- the
    latter is the COMPUTE story (E3 / A4 #3), kept deliberately separate
    (carry-forward #3). min_gap = 0 packs candidates densely (the hard,
    near-tied regime used to stress the optimizer).
    """
    atoms = list(range(1, n + 1))
    worlds = WorldSet(atoms)
    vocabulary = horn3_vocabulary(atoms)
    rng = np.random.default_rng(seed)
    mh = _random_mh_star(worlds, vocabulary, rng, k_clauses)

    obs_atoms = [a for a in atoms if a not in ROUTE_ATOMS]
    pool, masks, scores = [], [], []
    tries = 0
    while len(pool) < pool_size and tries < 400 * pool_size:
        tries += 1
        route = ROUTES[rng.integers(len(ROUTES))]
        eps = [list(c) for c in route]
        for a in obs_atoms:
            r = rng.random()
            if r < 0.33:
                eps.append([a])
            elif r < 0.66:
                eps.append([-a])
        mask = worlds.formula_mask(eps)
        if mask.sum() == 0:
            continue
        p = mh.prob(eps)
        if p <= 0:
            continue
        if scores and min(abs(p - q) for q in scores) < min_gap:
            continue
        pool.append(eps)
        masks.append(mask)
        scores.append(p)
    return Instance(n, worlds, mh, vocabulary, pool,
                    np.array(masks), np.array(scores))
