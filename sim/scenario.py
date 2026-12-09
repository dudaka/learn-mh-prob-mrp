"""The Skeptical Patient: the locked motivating-example scenario (M_H*).

Atoms: 1=bacterial(phi) 2=viral 3=fever 4=high_CRP 5=positive_culture.
M_H* is the patient's hidden weighted Horn-3 belief base (5 clauses);
its numbers are pinned in framework/verify_example.py and reproduced by
check_equiv.py. eps_fever / eps_culture are the two canonical explanations
(both entail phi, so on the entailer class EP ties and the ranking is by
raw P(eps) -- Corollary 1).
"""

from __future__ import annotations

import numpy as np

from .model import LogLinearModel
from .worlds import WorldSet

ATOMS = [1, 2, 3, 4, 5]
PHI = [[1]]  # bacterial

# (clause, weight) -- the hidden ground truth. h2 = [-3, 2] is the omega clause.
MH_STAR = [
    ((-5, 1), 2.0),    # h1 culture -> bacterial      (HIGH, trusts cultures)
    ((-3, 2), 1.5),    # h2 fever -> viral            (the omega clause)
    ((-2, -1), 2.0),   # h3 viral -> not bacterial    (HIGH, one-or-the-other)
    ((-3, -4, 1), 0.5),  # h4 fever & high_CRP -> bact (LOW)
    ((-1,), 1.0),      # h5 not bacterial prior       (MOD, skeptical default)
]

EPS_FEVER = [[3], [4], [-3, -4, 1]]   # fever, high_CRP, fever&high_CRP->bact
EPS_CULTURE = [[5], [-5, 1]]          # positive_culture, culture->bact


def skeptical_patient_worlds() -> WorldSet:
    return WorldSet(ATOMS)


def mh_star_model(worlds: WorldSet | None = None) -> LogLinearModel:
    """Ground-truth M_H* as a LogLinearModel over its 5 active clauses."""
    if worlds is None:
        worlds = skeptical_patient_worlds()
    clauses = [c for c, _ in MH_STAR]
    theta = np.array([w for _, w in MH_STAR], dtype=float)
    return LogLinearModel(worlds, clauses, theta)


def embedded_mh_star(n: int):
    """M_H* embedded in n >= 5 ambient atoms (atoms 6..n are free/uniform).

    The Differentiate witness: M_H*'s clauses (and the candidate pool) live on
    the core atoms 1..5, while the ambient vocabulary spans n atoms. The extra
    atoms are uniform-independent, so every candidate P* is UNCHANGED by the
    embedding -- but the dense passive learner (A1) must carry the full n-atom
    vocabulary (capacity ~2^n), whereas A2's omega-revealed S_rel stays on the
    core (n' small). Returns (worlds_n, mh_star_n).
    """
    worlds = WorldSet(list(range(1, n + 1)))
    clauses = [c for c, _ in MH_STAR]
    theta = np.array([w for _, w in MH_STAR], dtype=float)
    return worlds, LogLinearModel(worlds, clauses, theta)
