"""Generate the Differentiate money-plot (F2 ablation collapse, n=7) for Sec 5.

The simulator stays numpy-only; matplotlib is a one-off figure tool, not a
project dependency:

    uv run --with matplotlib python -m experiments.plot_differentiate

Writes ../paper/figures/differentiate.pdf. The plot reuses the LOCKED
simulation helpers in experiments.differentiate (no re-implementation): the
n=7 instance is the genuine sample edge (both learners converge), per the
binding caveats i/ii (the exponential 2^{n'} vs 2^n is theorem-carried; n=9 is
restart-sensitive compute, not a clean sample wall).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.differentiate import (
    N1,
    RESTARTS,
    SEEDS,
    TAU,
    _a1_curve,
    _a2_curve,
    _instance,
)
from sim.oracle import ActiveOracle, PassiveOracle

N_AMBIENT = 7
N_GRID = [10, 20, 40, 80, 160, 320]
EPS_TARGET = 0.02


def gather():
    worlds, mh, pool, masks, s_true, dense_vocab = _instance(N_AMBIENT)
    passive = PassiveOracle(mh, pool)
    a1 = _a1_curve(worlds, dense_vocab, pool, masks, s_true, passive, N_GRID)
    a2, m1q, _ = _a2_curve(worlds, dense_vocab, pool, masks, s_true,
                           lambda: ActiveOracle(mh, TAU), passive, N_GRID, ablate=False)
    a2no, m1q_no, _ = _a2_curve(worlds, dense_vocab, pool, masks, s_true,
                                lambda: ActiveOracle(mh, TAU), passive, N_GRID, ablate=True)
    return a1, a2, a2no, m1q, m1q_no


def main():
    a1, a2, a2no, m1q, m1q_no = gather()
    xs = np.array(N_GRID, dtype=float)
    y_a1 = np.array([a1[N] for N in N_GRID])
    y_a2 = np.array([a2[N] for N in N_GRID])
    y_a2no = np.array([a2no[N] for N in N_GRID])
    # Total human-query budget: the active learner pays the Move-1 categorical
    # offset on top of the Move-2 sampling budget; the ablated learner pays its
    # own (smaller) Move-1 offset.
    x_a2 = xs + m1q
    x_a2no = xs + m1q_no

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot(x_a2, y_a2, "-o", color="#0072b2", ms=4, lw=1.4,
            label=r"A2 (active, $2^{n'}$)")
    ax.plot(xs, y_a1, "--s", color="#d55e00", ms=4, lw=1.2,
            label=r"A1 (passive, $2^{n}$)")
    ax.plot(x_a2no, y_a2no, ":^", color="#555555", ms=4, lw=1.2,
            label=r"A2 no-$\omega$ (ablated)")
    ax.axhline(EPS_TARGET, color="k", lw=0.7, alpha=0.5)
    ax.text(330, EPS_TARGET + 0.0015, r"tolerance $\epsilon$", ha="right",
            va="bottom", fontsize=7, alpha=0.7)
    ax.set_xlabel("human queries")
    ax.set_ylabel(r"$\mathcal{D}$-weighted Kendall-$\tau$ error")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(pad=0.4)

    out_dir = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "paper", "figures"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "differentiate.pdf")
    fig.savefig(out)
    print(f"n={N_AMBIENT}, seeds={SEEDS}, restarts={RESTARTS}, N1={N1}, tau={TAU}")
    print(f"Move-1 offsets: A2={m1q}, A2-no-omega={m1q_no}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
