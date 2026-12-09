"""Verify the dense 2^n log-linear model matches Vasileiou's PLMRP code.

Mandate (FRAMEWORK_NOTES): verify weight->probability semantics FIRST.
This pins my LogLinearModel.prob against:
  (a) the numbers locked in verify_example.py (P(phi)=0.245, etc.), and
  (b) Vasileiou's utils_PLMRP.probability directly, if VASILEIOU_REPO is set.

Run (full cross-check):
    VASILEIOU_REPO=/tmp/crux-vasileiou \
        uv run --with python-sat --with numpy python check_equiv.py
Run (locked-numbers check only, no external dep):
    uv run --with numpy python check_equiv.py
"""

from __future__ import annotations

import os
import sys

from sim.scenario import EPS_CULTURE, EPS_FEVER, MH_STAR, PHI, mh_star_model

LOCKED = {  # from verify_example.py, 2026-06-03
    "phi": 0.2450,
    "eps_fever": 0.0294,
    "eps_culture": 0.1225,
}
TOL = 5e-4


def vasileiou_probs():
    """P(.) from Vasileiou's own code, or None if the repo is not on PATH."""
    repo = os.environ.get("VASILEIOU_REPO", "/tmp/crux-vasileiou")
    if not os.path.isdir(repo):
        return None
    sys.path.insert(0, repo)
    try:
        from utils_PLMRP import WeightedKB, probability
    except Exception:
        return None
    kb = WeightedKB()
    for clause, weight in MH_STAR:
        kb.add(list(clause), weight=weight)
    return {
        "phi": probability(kb, PHI),
        "eps_fever": probability(kb, EPS_FEVER),
        "eps_culture": probability(kb, EPS_CULTURE),
    }


def main() -> int:
    m = mh_star_model()
    mine = {
        "phi": m.prob(PHI),
        "eps_fever": m.prob(EPS_FEVER),
        "eps_culture": m.prob(EPS_CULTURE),
    }
    vas = vasileiou_probs()

    print(f"{'query':12s} {'mine':>10s} {'locked':>10s} {'vasileiou':>10s}")
    ok = True
    for k in ("phi", "eps_fever", "eps_culture"):
        v = f"{vas[k]:.4f}" if vas else "  (skip)"
        print(f"{k:12s} {mine[k]:10.4f} {LOCKED[k]:10.4f} {v:>10s}")
        if abs(mine[k] - LOCKED[k]) > TOL:
            ok = False
        if vas and abs(mine[k] - vas[k]) > TOL:
            ok = False

    print()
    print("PASS" if ok else "FAIL", "- dense model matches",
          "locked numbers + Vasileiou" if vas else "locked numbers (Vasileiou skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
