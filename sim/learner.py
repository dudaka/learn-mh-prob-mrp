"""Passive learner A1: PassiveLearn + SolveConsistent (realizes T1).

SolveConsistent is a PROPER consistent ERM, native in R^m (dense Horn-3
vocabulary, A0.1): theta is a vector of clause weights, so g_{theta_hat}
stays in the class G that T1 bounds and the output is a real weighted
belief base. It minimizes a smooth logistic surrogate on the pairwise
power-gap and STOPS on zero empirical 0-1 pairwise error (consistency,
not loss == 0) -- a zero-error theta EXISTS by A1b (realizability).

The surrogate logit on a labeled pair (i, j) is
    z_ij = beta * (P_theta(eps_i) - P_theta(eps_j))
the RAW power-gap of Def 12 (not log P), sign-faithful to g_theta. beta is
the LEARNER temperature (a hyperparameter), not the human's Def-12 gamma.

The learner is parameterized only by (worlds, vocabulary); an EXPLANATION
SET is supplied per call as world-masks, so the same learner scores the
fixed Discover pool or a fresh generative train/test split (Establish).

Reaching the guaranteed zero-error theta is the decoupled non-convex
(toric) COMPUTE, not a sample cost (carry-forward #3); the solver reports
whether it got there (A4 #3, the toric-trap reality check).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SolveReport:
    theta: np.ndarray
    zero_error: bool      # reached 0 empirical 0-1 pairwise error?
    train_errors: int     # residual 0-1 errors on S at stop
    iters: int            # GD steps taken (compute, decoupled from N)


class PassiveLearner:
    """Dense log-linear learner over a fixed clause vocabulary (A1)."""

    def __init__(self, worlds, vocabulary):
        self.worlds = worlds
        self.vocabulary = [tuple(c) for c in vocabulary]
        self.F = worlds.feature_matrix(self.vocabulary)   # (2^n, m)
        self.m = self.F.shape[1]

    # --- log-linear marginals + their gradients (exact, dense) ---
    def _scores_grads(self, theta, masks):
        """P_theta(eps) and grad for each explanation mask. masks: (K, 2^n)."""
        lw = self.F @ theta
        lw -= lw.max()
        w = np.exp(lw)
        p = w / w.sum()                       # world distribution (2^n,)
        Ef = self.F.T @ p                     # global E[f]  (m,)
        scores = masks @ p                    # P_theta(eps_k)  (K,)
        masked = (masks * p) @ self.F         # (K, m): sum_{w in k} p_w f_w
        grads = masked - scores[:, None] * Ef[None, :]
        return scores, grads

    def scores(self, theta, masks) -> np.ndarray:
        s, _ = self._scores_grads(theta, masks)
        return s

    def solve_consistent(self, train_masks, pairs, y, beta=200.0, lr=0.05,
                         max_iters=8000, restarts=1, seed=0) -> SolveReport:
        """Logistic-surrogate optimization to zero 0-1 pairwise error.

        PROPER, R^m native; surrogate, loss, and stop rule are exactly A1's
        (raw power-gap logit, logistic CE, stop on 0-1 error == 0). The
        OPTIMIZER is Adam with optional random RESTARTS -- the decoupled,
        non-convex (toric) compute that A1b guarantees a zero-error target
        for. Restarts are the toric-local-optima remedy (A4 #3); `iters`
        accumulates across restarts as the reported compute cost.

        train_masks: (K, 2^n) bool, the explanations referenced by `pairs`.
        pairs: (N, 2) int indices into train_masks. y: (N,) in {+1, -1}.
        """
        pairs = np.asarray(pairs)
        y = np.asarray(y)
        best = None
        total_iters = 0
        for r in range(restarts):
            rep = self._adam_run(train_masks, pairs, y, beta, lr,
                                 max_iters, seed=1000 * seed + r)
            total_iters += rep.iters
            if best is None or rep.train_errors < best.train_errors:
                best = rep
            if rep.zero_error:
                break
        return SolveReport(best.theta, best.zero_error, best.train_errors,
                           total_iters)

    def _adam_run(self, train_masks, pairs, y, beta, lr, max_iters, seed):
        rng = np.random.default_rng(seed)
        theta = 0.01 * rng.standard_normal(self.m)
        t = (y > 0).astype(float)
        mt = np.zeros_like(theta)
        vt = np.zeros_like(theta)
        b1, b2, e_ = 0.9, 0.999, 1e-8
        last_err = len(y)
        for it in range(1, max_iters + 1):
            scores, grads = self._scores_grads(theta, train_masks)
            gap = scores[pairs[:, 0]] - scores[pairs[:, 1]]  # P_i - P_j
            pred_sign = np.where(gap > 0, 1, -1)             # L1 tie -> -1
            errs = int((pred_sign != y).sum())
            last_err = errs
            if errs == 0:
                return SolveReport(theta, True, 0, it)
            z = np.clip(beta * gap, -30, 30)                 # stable sigmoid
            dz = (1.0 / (1.0 + np.exp(-z))) - t              # dL/dz
            dpair = grads[pairs[:, 0]] - grads[pairs[:, 1]]
            g = beta * (dz[:, None] * dpair).sum(axis=0) / len(y)
            mt = b1 * mt + (1 - b1) * g
            vt = b2 * vt + (1 - b2) * g * g
            theta -= lr * (mt / (1 - b1 ** it)) / (np.sqrt(vt / (1 - b2 ** it)) + e_)
        return SolveReport(theta, False, last_err, max_iters)
