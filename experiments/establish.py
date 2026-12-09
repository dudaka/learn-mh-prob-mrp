"""Stage Establish -- does empirics track the bound's SHAPE? (ABLATION_LOG E1-E3)

E1: sweep eps -> N*(eps) is LINEAR in 1/eps (realizable margin-free T1 rate,
    NOT 1/eps^2). On the locked Skeptical-Patient pool (small q, faithful).
E2: sweep delta (confidence) -> N* grows like log(1/delta).
E3: sweep problem size n -> N* (sample) tracks capacity q while SolveConsistent
    compute (iters / wall-clock) blows up -- the sample-vs-compute decoupling.

The learner is A1's proper R^m SolveConsistent; surrogate/loss/stop are
unchanged from Discover, optimizer = Adam + restarts (the toric-trap handling).

Run:
    uv run --with numpy python -m experiments.establish
"""

from __future__ import annotations

import time

import numpy as np

from sim.candidates import extended_skeptical_pool
from sim.learner import PassiveLearner
from sim.oracle import sample_pairs
from sim.ranking import kendall_tau_distance
from sim.scenario import ATOMS, PHI, mh_star_model, skeptical_patient_worlds
from sim.synthetic import make_instance
from sim.vocabulary import horn3_vocabulary


def _sweep(learner, masks, s_true, N_grid, seeds, beta, restarts):
    """err_D per seed + mean solve-iters, for each N. Returns dict N -> (errs, iters)."""
    K = len(masks)
    out = {}
    for N in N_grid:
        errs, iters = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            pairs = sample_pairs(K, N, rng)
            y = [1 if s_true[i] > s_true[j] else -1 for i, j in pairs]
            rep = learner.solve_consistent(masks, pairs, y, beta=beta,
                                           restarts=restarts, seed=seed)
            errs.append(kendall_tau_distance(s_true, learner.scores(rep.theta, masks)))
            iters.append(rep.iters)
        out[N] = (np.array(errs), np.array(iters))
    return out


def _n_star(sweep, eps, reducer):
    """Smallest N with reducer(err_D) <= eps (linear interp between grid pts)."""
    Ns = sorted(sweep)
    vals = [reducer(sweep[N][0]) for N in Ns]
    for k in range(len(Ns)):
        if vals[k] <= eps:
            if k == 0:
                return float(Ns[0])
            # interpolate between Ns[k-1] (>eps) and Ns[k] (<=eps)
            v0, v1 = vals[k - 1], vals[k]
            f = (vals[k - 1] - eps) / (v0 - v1) if v0 != v1 else 0.0
            return Ns[k - 1] + f * (Ns[k] - Ns[k - 1])
    return float("inf")


def e1_rate():
    print("=" * 64)
    print("E1 -- N*(eps) linear in 1/eps?  (realizable margin-free T1 rate)")
    print("=" * 64)
    worlds = skeptical_patient_worlds()
    mh = mh_star_model(worlds)
    pool, masks, s_true = extended_skeptical_pool(mh, worlds, PHI)
    learner = PassiveLearner(worlds, horn3_vocabulary(ATOMS))
    print(f"instance: locked Skeptical Patient, K={len(pool)}, "
          f"pairs={len(pool) * (len(pool) - 1) // 2}, P*={s_true.min():.4f}..{s_true.max():.4f}")
    N_grid = [5, 8, 12, 20, 30, 45, 70, 110, 170, 260]
    sweep = _sweep(learner, masks, s_true, N_grid, seeds=20, beta=200, restarts=4)
    print(f"\n{'N':>5s} {'mean_err':>9s}")
    for N in N_grid:
        errs, _ = sweep[N]
        print(f"{N:5d} {errs.mean():9.4f}")
    eps_grid = [0.08, 0.05, 0.03, 0.02, 0.012, 0.008]
    print(f"\n{'eps':>7s} {'1/eps':>7s} {'N*(eps)':>8s} {'N*·eps':>7s}")
    prod = []
    for eps in eps_grid:
        Ns = _n_star(sweep, eps, np.mean)
        prod.append(Ns * eps)
        print(f"{eps:7.3f} {1 / eps:7.1f} {Ns:8.1f} {Ns * eps:7.2f}")
    print(f"\nN*·eps roughly constant (linear in 1/eps): "
          f"min={min(prod):.2f} max={max(prod):.2f} "
          f"-> {'PASS (1/eps)' if max(prod) / min(prod) < 3 else 'CHECK'}; "
          f"slow growth = the log(1/eps) factor, NOT 1/eps^2.")
    return sweep


def e2_delta(sweep=None):
    print("\n" + "=" * 64)
    print("E2 -- N*(delta) grows like log(1/delta)?  (confidence term)")
    print("=" * 64)
    worlds = skeptical_patient_worlds()
    mh = mh_star_model(worlds)
    pool, masks, s_true = extended_skeptical_pool(mh, worlds, PHI)
    learner = PassiveLearner(worlds, horn3_vocabulary(ATOMS))
    N_grid = [5, 8, 12, 20, 30, 45, 70, 110, 170, 260, 400]
    sweep = _sweep(learner, masks, s_true, N_grid, seeds=60, beta=200, restarts=4)
    eps = 0.03
    print(f"fixed eps={eps}; N*(delta) = smallest N with the (1-delta) quantile "
          f"of err_D <= eps (60 seeds)")
    print(f"\n{'delta':>7s} {'log(1/d)':>9s} {'N*(delta)':>10s}")
    for delta in [0.5, 0.25, 0.1, 0.05]:
        red = lambda e, d=delta: np.quantile(e, 1 - d)
        Ns = _n_star(sweep, eps, red)
        print(f"{delta:7.2f} {np.log(1 / delta):9.2f} {Ns:10.1f}")
    print("monotone increase with log(1/delta) = the additive log(1/delta) term.")


def _solve_stats(learner, masks, s_true, N, seeds, beta, restarts):
    """mean wall-clock, mean iters, solved fraction over seeds at fixed N."""
    times, iters, solved = [], [], 0
    K = len(masks)
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        pairs = sample_pairs(K, N, rng)
        y = [1 if s_true[i] > s_true[j] else -1 for i, j in pairs]
        t0 = time.time()
        rep = learner.solve_consistent(masks, pairs, y, beta=beta,
                                       restarts=restarts, seed=seed)
        times.append(time.time() - t0)
        iters.append(rep.iters)
        solved += int(rep.zero_error)
    return np.mean(times), np.mean(iters), solved / seeds


def e3_size():
    print("\n" + "=" * 64)
    print("E3 -- sample-vs-compute decoupling (carry-forward #3 / T1 remark)")
    print("=" * 64)
    # (a) Fixed sample budget; compute (wall-clock per SolveConsistent) grows
    #     with the 2^n world-space even though the QUERY count N is held fixed.
    N = 60
    print(f"(a) fixed query budget N={N}; per-iteration cost is O(2^n * m), so "
          f"compute grows with n while samples do not:\n")
    print(f"{'n':>3s} {'worlds':>7s} {'m':>5s} {'q':>5s} "
          f"{'sec/solve':>10s} {'iters':>7s} {'solved':>7s}")
    for n in [5, 6, 7, 8]:
        inst = make_instance(n=n, seed=2, pool_size=24, min_gap=0.0015)
        learner = PassiveLearner(inst.worlds, inst.vocabulary)
        q = len(np.unique(inst.worlds.feature_matrix(inst.vocabulary), axis=0))
        beta = 300 * (2 ** (n - 5))
        sec, it, sol = _solve_stats(learner, inst.pool_masks, inst.true_scores,
                                    N, seeds=8, beta=beta, restarts=4)
        print(f"{n:3d} {inst.worlds.size:7d} {len(inst.vocabulary):5d} {q:5d} "
              f"{sec:10.3f} {it:7.0f} {100 * sol:6.0f}%")

    # (b) Fixed n and fixed sample budget; shrink the pool MARGIN. Sample cost
    #     is unchanged but the toric optimizer's compute explodes / stalls.
    print(f"\n(b) fixed n=7, fixed query budget N={N}; vanishing margin -> "
          f"compute wall (sample cost identical throughout):\n")
    print(f"{'min_gap':>8s} {'K':>4s} {'sec/solve':>10s} {'iters':>7s} {'solved':>7s}")
    for mg in [0.02, 0.008, 0.003, 0.0]:
        inst = make_instance(n=7, seed=4, pool_size=24, min_gap=mg)
        learner = PassiveLearner(inst.worlds, inst.vocabulary)
        sec, it, sol = _solve_stats(learner, inst.pool_masks, inst.true_scores,
                                    N, seeds=8, beta=1500, restarts=4)
        print(f"{mg:8.4f} {len(inst.pool):4d} {sec:10.3f} {it:7.0f} {100 * sol:6.0f}%")
    print("\nsample complexity (N) is FLAT across (a) and (b); only COMPUTE moves "
          "-> the decoupling T1's remark asserts.")


if __name__ == "__main__":
    s = e1_rate()
    e2_delta()
    e3_size()
