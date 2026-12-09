"""Active learner A2: ActiveLearn = Move 1 (Lemma A) + Move 2 (Lemma B).

Realizes T2's instance-adaptive separation. MOVE 1 grows the sparse support
S_rel from (*,omega) certificates and halts by a capacity-FREE categorical
test (monotone clause discovery, <= m rounds). MOVE 2 resolves the
intra-category residual by a restricted ERM over G_{n'} -- the SAME proper
SolveConsistent as A1, but on the sub-vocabulary S_rel, so its capacity is
q_{S_rel} <= 2^{n'} instead of the full q <= 2^n.

The active win is ENTIRELY the 2^n -> 2^{n'} capacity reduction realized in
Move 1. The F2 ablation knob mutes the `S_rel |= clauses(omega)` line: with
S_rel empty, Move 2 falls back to the full dense vocabulary and A2 degrades
EXACTLY to A1 (Corollary T2.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .learner import PassiveLearner


@dataclass
class ActiveReport:
    theta: np.ndarray
    learner: PassiveLearner       # holds the (restricted or dense) vocabulary
    s_rel: frozenset              # discovered relevant clauses
    move1_queries: int            # categorical (*,omega) + accept queries
    move2_queries: int            # pairwise queries
    move1_rounds: int
    @property
    def total_queries(self) -> int:
        return self.move1_queries + self.move2_queries


def move1_discover(active_oracle, sample_expl, rng, n1, max_rounds, ablate):
    """Categorical termination: grow S_rel from omega until it stabilizes.

    Monotone clause discovery (Lemma A): each round draws n1 FRESH candidate
    explanations, queries them categorically, and absorbs any omega clauses.
    Halts when a fresh round reveals no new clause (the capacity-free
    fresh-sample test). With `ablate` set, omega is treated as a bare scalar
    reject -> S_rel stays empty (F2 / Corollary T2.1).
    """
    s_rel: set = set()
    queries = 0
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        grew = False
        for _ in range(n1):
            eps = sample_expl(rng)
            status, omega = active_oracle.query(eps)
            queries += 1
            if status == "violated" and not ablate and omega:
                new = omega - s_rel
                if new:
                    s_rel |= new
                    grew = True
        if not grew:
            break
    return frozenset(s_rel), queries, rounds


def move2_restricted(worlds, s_rel, dense_vocabulary, pool_masks, passive_oracle,
                     pool, n2, rng, beta, restarts, seed):
    """Restricted ERM over G_{n'} (S_rel clauses); falls back to dense if empty.

    The learner's vocabulary is S_rel (capacity q_{S_rel} <= 2^{n'}); when
    S_rel is empty (F2 ablation), it is the full dense vocabulary -- identical
    to A1. Pairwise samples are drawn from the FULL D (Lemma B: the eps_1
    residue is unfilterable), labeled by the passive oracle.
    """
    from .oracle import sample_pairs
    vocab = list(s_rel) if s_rel else list(dense_vocabulary)
    learner = PassiveLearner(worlds, vocab)
    pairs = sample_pairs(len(pool), n2, rng)
    y = [passive_oracle.compare(i, j) for i, j in pairs]
    rep = learner.solve_consistent(pool_masks, pairs, y, beta=beta,
                                   restarts=restarts, seed=seed)
    return learner, rep.theta


def active_learn(worlds, dense_vocabulary, pool, pool_masks, active_oracle,
                 passive_oracle, sample_expl, n1, n2, max_rounds=20,
                 ablate=False, beta=200.0, restarts=4, seed=0):
    """Full A2: Move 1 discovers S_rel, Move 2 fits the restricted ranking."""
    rng = np.random.default_rng(seed)
    s_rel, m1q, rounds = move1_discover(active_oracle, sample_expl, rng, n1,
                                        max_rounds, ablate)
    learner, theta = move2_restricted(worlds, s_rel, dense_vocabulary, pool_masks,
                                      passive_oracle, pool, n2, rng, beta,
                                      restarts, seed)
    return ActiveReport(theta, learner, s_rel, m1q, n2, rounds)
