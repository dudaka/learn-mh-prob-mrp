"""Stage Discover -- does the loop measure anything sane? (ABLATION_LOG D1)

Stands up learner + passive oracle over the known M_H* (Skeptical Patient),
runs on the §1 candidate pool, and confirms Kendall-tau-vs-samples is
measurable and bends the right way.

Gate (ABLATION_LOG): the curve decreases with more samples at all.

Run:
    uv run --with numpy python -m experiments.discover
"""

from __future__ import annotations

import numpy as np

from sim.candidates import pool_clauses, pool_names
from sim.learner import PassiveLearner
from sim.oracle import PassiveOracle, sample_pairs
from sim.ranking import kendall_tau_distance
from sim.scenario import ATOMS, mh_star_model, skeptical_patient_worlds
from sim.vocabulary import horn3_vocabulary

N_GRID = [3, 5, 8, 12, 20, 30, 50, 80]
N_SEEDS = 20


def run():
    worlds = skeptical_patient_worlds()
    mh_star = mh_star_model(worlds)
    pool = pool_clauses()
    oracle = PassiveOracle(mh_star, pool)
    s_true = oracle.true_scores()
    vocab = horn3_vocabulary(ATOMS)
    learner = PassiveLearner(worlds, vocab)
    pool_masks = np.array([worlds.formula_mask(eps) for eps in pool])

    print(f"pool: {len(pool)} candidates ({len(pool) * (len(pool) - 1) // 2} pairs); "
          f"vocabulary m = {len(vocab)} Horn-3 clauses; |worlds| = {worlds.size}")
    print(f"ground-truth ranking (by P*): "
          f"{[pool_names()[k] for k in np.argsort(-s_true)]}\n")
    print(f"{'N':>4s} {'tau_dist':>9s} {'std':>7s} {'solved%':>8s}")

    curve = []
    for N in N_GRID:
        taus, solved = [], 0
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed)
            pairs = sample_pairs(len(pool), N, rng)
            y = [oracle.compare(i, j) for i, j in pairs]
            rep = learner.solve_consistent(pool_masks, pairs, y, seed=seed)
            solved += int(rep.zero_error)
            s_pred = learner.scores(rep.theta, pool_masks)
            taus.append(kendall_tau_distance(s_true, s_pred))
        mt = float(np.mean(taus))
        curve.append(mt)
        print(f"{N:>4d} {mt:9.4f} {np.std(taus):7.4f} {100 * solved / N_SEEDS:7.0f}%")

    decreasing = curve[-1] < curve[0]
    print(f"\nGATE (curve decreases with more samples): "
          f"{'PASS' if decreasing else 'FAIL'} "
          f"(tau {curve[0]:.3f} @ N={N_GRID[0]} -> {curve[-1]:.3f} @ N={N_GRID[-1]})")
    return curve


if __name__ == "__main__":
    run()
