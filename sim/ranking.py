"""Induced ranking and Kendall-tau distance (D3).

The learning target is the RANKING induced by a model's plausibilities,
NOT the parameters (synthesis carry-forward: rank within Kendall-tau eps of
M_H*, not parameter recovery). Both the ground-truth and the learner induce
rankings from scalar scores (P_theta), so the Kendall-tau distance is the
fraction of candidate pairs the two scorings order differently -- exactly
the D-weighted pairwise disagreement of T1's transitivity identity.
"""

from __future__ import annotations

import numpy as np


def scores(model, pool) -> np.ndarray:
    """P_theta(eps) for each explanation in the pool."""
    return np.array([model.prob(eps) for eps in pool])


def kendall_tau_distance(s_true: np.ndarray, s_pred: np.ndarray,
                         tie_to: int = -1) -> float:
    """Fraction of distinct pairs ordered differently by the two scorings.

    Strict-order convention matches L1 Step 3: a tie (zero gap) is read as
    the `-1` branch, so a predicted tie against a strict true order counts
    as a disagreement. With distinct ground-truth scores this is the usual
    normalized Kendall-tau distance in [0, 1].
    """
    n = len(s_true)
    pairs = n * (n - 1) // 2
    if pairs == 0:
        return 0.0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            t = _order(s_true[i], s_true[j], tie_to)
            p = _order(s_pred[i], s_pred[j], tie_to)
            if t != p:
                disc += 1
    return disc / pairs


def _order(a: float, b: float, tie_to: int) -> int:
    if a > b:
        return +1
    if a < b:
        return -1
    return tie_to
