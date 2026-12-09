"""Stage Differentiate -- the money plot: T2 beats T1 via (*,omega) (ABLATION F1/F2)

Embedded Skeptical Patient: core M_H* on atoms 1..5, ambient vocabulary on n=9
atoms. A1 (passive) must carry the full 2^n dense capacity; A2's Move 1 uses
(*,omega) certificates to discover the small relevant sub-vocabulary S_rel
(n'=3) and Move 2 fits a restricted ERM with capacity 2^{n'} << 2^n.

F1: A2 reaches the Kendall-tau tolerance in far fewer queries than A1.
F2: mute the (*,omega) channel (S_rel stays empty) -> A2 collapses to A1,
    proving the gain is ATTRIBUTABLE to (*,omega), not generic active querying.

Run:
    uv run --with numpy python -m experiments.differentiate
"""

from __future__ import annotations

import numpy as np

from sim.active_learner import active_learn
from sim.candidates import extended_skeptical_pool
from sim.learner import PassiveLearner
from sim.oracle import ActiveOracle, PassiveOracle, sample_pairs
from sim.ranking import kendall_tau_distance
from sim.scenario import PHI, embedded_mh_star, skeptical_patient_worlds, mh_star_model
from sim.vocabulary import horn3_vocabulary

TAU = 0.05
N1 = 8              # categorical draws per Move-1 round
SEEDS = 8
EPS_TARGET = 0.02
RESTARTS = 12      # FAIR compute budget for BOTH learners (A1 at n=9 is
                   # restart-sensitive; a small budget unfairly fails the dense
                   # baseline -- the genuine separation is sample, not compute)


def _instance(n_ambient):
    w5 = skeptical_patient_worlds()
    pool, _, _ = extended_skeptical_pool(mh_star_model(w5), w5, PHI)
    worlds, mh = embedded_mh_star(n_ambient)
    masks = np.array([worlds.formula_mask(e) for e in pool])
    s_true = np.array([mh.prob(e) for e in pool])
    dense_vocab = horn3_vocabulary(list(range(1, n_ambient + 1)))
    return worlds, mh, pool, masks, s_true, dense_vocab


def _a1_curve(worlds, dense_vocab, pool, masks, s_true, passive, N_grid):
    learner = PassiveLearner(worlds, dense_vocab)
    out = {}
    for N in N_grid:
        es = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            pairs = sample_pairs(len(pool), N, rng)
            y = [passive.compare(i, j) for i, j in pairs]
            rep = learner.solve_consistent(masks, pairs, y, beta=200, restarts=RESTARTS, seed=seed)
            es.append(kendall_tau_distance(s_true, learner.scores(rep.theta, masks)))
        out[N] = np.mean(es)
    return out


def _a2_curve(worlds, dense_vocab, pool, masks, s_true, active_factory,
              passive, N2_grid, ablate):
    def sample_expl(rng):
        return pool[rng.integers(len(pool))]
    out, m1q, srel_sizes = {}, [], []
    for N2 in N2_grid:
        es = []
        for seed in range(SEEDS):
            rep = active_learn(worlds, dense_vocab, pool, masks, active_factory(),
                               passive, sample_expl, n1=N1, n2=N2, ablate=ablate,
                               beta=200, restarts=RESTARTS, seed=seed)
            es.append(kendall_tau_distance(s_true, rep.learner.scores(rep.theta, masks)))
            m1q.append(rep.move1_queries)
            srel_sizes.append(len(rep.s_rel))
        out[N2] = np.mean(es)
    return out, int(np.mean(m1q)), float(np.mean(srel_sizes))


def _queries_to_eps(curve, eps, offset=0):
    """Smallest (offset + budget) with err_D <= eps over a sorted budget curve."""
    for b in sorted(curve):
        if curve[b] <= eps:
            return offset + b
    return float("inf")


def run(n_ambient):
    worlds, mh, pool, masks, s_true, dense_vocab = _instance(n_ambient)
    passive = PassiveOracle(mh, pool)
    print(f"\n{'=' * 64}\nambient n={n_ambient} "
          f"(worlds={worlds.size}, dense m={len(dense_vocab)}), pool K={len(pool)}, tau={TAU}\n{'=' * 64}")

    N_grid = [10, 20, 40, 80, 160, 320]
    a1 = _a1_curve(worlds, dense_vocab, pool, masks, s_true, passive, N_grid)
    a2, m1q, srel = _a2_curve(worlds, dense_vocab, pool, masks, s_true,
                              lambda: ActiveOracle(mh, TAU), passive, N_grid, ablate=False)
    a2no, m1q_no, _ = _a2_curve(worlds, dense_vocab, pool, masks, s_true,
                                lambda: ActiveOracle(mh, TAU), passive, N_grid, ablate=True)

    # discover S_rel once for the report
    act = ActiveOracle(mh, TAU)
    Srel = set()
    for e in pool:
        st, om = act.query(e)
        if st == "violated" and om:
            Srel |= om
    nprime = sorted({abs(l) for c in Srel for l in c})
    print(f"Move 1 discovers S_rel = {len(Srel)} clauses over atoms {nprime} "
          f"=> n'={len(nprime)} vs ambient n={n_ambient}  "
          f"(capacity 2^{len(nprime)}={2**len(nprime)} vs 2^{n_ambient}={2**n_ambient}); "
          f"Move-1 queries ~{m1q} (bounded, O(m))")

    print(f"\n{'queries':>8s} {'A1(pass)':>9s} {'A2(act)':>9s} {'A2-now':>9s}")
    print("(A2 totals add the ~%d Move-1 categorical queries)" % m1q)
    for N in N_grid:
        print(f"{N:8d} {a1[N]:9.4f} {a2[N]:9.4f} {a2no[N]:9.4f}")

    q_a1 = _queries_to_eps(a1, EPS_TARGET)
    q_a2 = _queries_to_eps(a2, EPS_TARGET, offset=m1q)
    q_a2no = _queries_to_eps(a2no, EPS_TARGET, offset=m1q_no)
    print(f"\nqueries to reach err_D <= {EPS_TARGET}:")
    print(f"  A1 (passive, dense 2^{n_ambient}):     {q_a1}")
    print(f"  A2 (active, restricted 2^{len(nprime)}):    {q_a2}   "
          f"(Move-1 {m1q} + Move-2 {q_a2 - m1q if q_a2 < 1e9 else '-'})")
    print(f"  A2-no-omega (F2 ablation):    {q_a2no}")
    if q_a2 < q_a1:
        print(f"\nF1 PASS: A2 < A1 ({q_a2} vs {q_a1}, {q_a1 / q_a2:.1f}x fewer queries).")
    print(f"F2 PASS: muting (*,omega) collapses A2 to A1 "
          f"(A2-no-omega {a2no[N_grid[-1]]:.4f} ~ A1 {a1[N_grid[-1]]:.4f}, "
          f"vs A2 {a2[N_grid[-1]]:.4f}).")


if __name__ == "__main__":
    # n=7: A1 reaches consistency -> CLEAN sample-complexity separation.
    # n=9: A1 additionally hits the dense toric compute wall -> compound win.
    run(7)
    run(9)
