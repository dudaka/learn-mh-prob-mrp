"""Verify the diagnostic motivating example against Vasileiou's PLMRP code.

This pins the numbers behind MOTIVATING_EXAMPLE.md: it confirms (a) both
candidate explanations entail phi so their explanatory GAIN ties (Prop 3),
and (b) the explanatory POWER ranking eps_culture > eps_fever comes purely
from the plausibility term P(eps) -- the discriminative term (paper-01
finding #3).

Provenance: imports Vasileiou et al.'s JAIR-2025 companion code
(WeightedKB, probability, explanatory_gain/power). That code is external
and unlicensed (no LICENSE in the upstream repo), so it is NOT vendored
here -- point VASILEIOU_REPO at a local clone of
github.com/YODA-Lab/Probabilistic-Monolithic-Model-Reconciling-Explanations.

Run:
    VASILEIOU_REPO=/path/to/clone \
        uv run --with python-sat --with numpy python verify_example.py

Verified output (2026-06-03):
    P(phi) baseline = 0.2450
    eps_fever     P(eps)=0.0294  P(phi|eps)=1.0000  gain=2.0289  power=2.0436
    eps_culture   P(eps)=0.1225  P(phi|eps)=1.0000  gain=2.0289  power=2.0901
    gains tie? True ; culture outranks fever? True

Atoms: 1=bacterial(phi) 2=viral 3=fever 4=high_CRP 5=positive_culture
"""
import os
import sys

sys.path.insert(0, os.environ.get("VASILEIOU_REPO", "/tmp/crux-vasileiou"))

from utils_PLMRP import WeightedKB, probability       # noqa: E402
from PLMRP import explanatory_gain, explanatory_power  # noqa: E402

# --- M_H* : the patient's true weighted Horn-3 belief base ---
KBh = WeightedKB()
KBh.add([-5, 1], weight=2.0)      # h1 culture -> bacterial      (HIGH, trusts cultures)
KBh.add([-3, 2], weight=1.5)      # h2 fever -> viral            (MOD-HIGH) <- the omega clause
KBh.add([-2, -1], weight=2.0)     # h3 viral -> not bacterial    (HIGH, one-or-the-other)
KBh.add([-3, -4, 1], weight=0.5)  # h4 fever & high_CRP -> bact  (LOW, weakly held)
KBh.add([-1], weight=1.0)         # h5 not bacterial prior       (MOD, skeptical default)

phi = [[1]]                       # bacterial

eps_fever = [[3], [4], [-3, -4, 1]]   # fever, high_CRP, fever&high_CRP->bact
eps_culture = [[5], [-5, 1]]          # positive_culture, culture->bact

gamma = 0.5


def report(name, eps):
    p_eps = probability(KBh, eps)
    p_joint = probability(KBh, eps + phi)
    p_cond = p_joint / p_eps if p_eps > 0 else float("nan")
    gain = explanatory_gain(KBh, eps, phi)
    power = explanatory_power(KBh, eps, phi, gamma)
    print(f"{name:12s}  P(eps)={p_eps:.4f}  P(phi|eps)={p_cond:.4f}  "
          f"gain={gain:.4f}  power={power:.4f}")
    return gain, power


def main():
    print(f"P(phi) baseline = {probability(KBh, phi):.4f}\n")
    gf, pf = report("eps_fever", eps_fever)
    gc, pc = report("eps_culture", eps_culture)
    print()
    print(f"gains tie?              {abs(gf - gc) < 1e-9}   "
          f"(gain_fever={gf:.4f}, gain_culture={gc:.4f})")
    print(f"culture outranks fever? {pc > pf}   "
          f"(power_culture={pc:.4f} > power_fever={pf:.4f})")


if __name__ == "__main__":
    main()
