# learn-mh-prob-mrp

Simulator and experiments for the paper "Sample-Complexity Bounds for
Learning the Probabilistic Human Model in Model Reconciliation" by Ho Tuan
Dung and Tran Cao Son (AAAI 2027). Released under the MIT license (see
`LICENSE`).

## Contents

- `sim/` -- the simulator package: weighted Horn-3 belief bases under the
  log-linear semantics (`worlds.py`, `model.py`, `vocabulary.py`), the
  motivating-example instance (`scenario.py`, `candidates.py`), the passive
  and active four-response oracles (`oracle.py`), the passive learner
  (`learner.py`, Algorithm 1), the active learner (`active_learner.py`,
  Algorithm 2), the Kendall-tau ranking loss (`ranking.py`), and synthetic
  instances (`synthetic.py`).
- `experiments/` -- the three drivers behind Section 5 of the paper:
  `discover.py` (Q1), `establish.py` (Q2), `differentiate.py` (Q3), plus
  `plot_differentiate.py` (regenerates the ablation figure).
- `check_equiv.py`, `verify_example.py` -- optional cross-checks against an
  external reference implementation (see below).
- `pyproject.toml`, `uv.lock` -- pinned environment (Python >= 3.11; the
  simulator itself needs only NumPy).

## Running

With [uv](https://docs.astral.sh/uv/):

```sh
uv run python -m experiments.discover        # Section 5, Q1
uv run python -m experiments.establish       # Section 5, Q2
uv run python -m experiments.differentiate   # Section 5, Q3
```

Without uv, any Python >= 3.11 with `numpy >= 2.0` works: run
`python -m experiments.<name>` from this directory.

Runs are deterministic: each driver uses seeds `0..S-1` via
`np.random.default_rng(seed)`, with the seed count fixed at the top of the
file and matching the count stated in Section 5.

`uv run --with matplotlib python -m experiments.plot_differentiate`
regenerates the ablation figure; it writes `../paper/figures/differentiate.pdf`
relative to this directory (the directory is created if absent).

## Where the simulator differs from the paper

The simulator illustrates the mechanism of the paper's bounds; it is not a
line-by-line implementation of the algorithm boxes. Three differences:

- Phase 1 draws a fixed 8 explanations per round, not the `N_1` of Theorem 2.
- Phase 2 fits over the clauses returned in certificates. The paper's
  restricted class contains every Horn-k clause over the certified atoms. On
  the paper's instance the two classes contain the same projected model.
- Algorithm 1 in the paper computes its sample size from
  `CountDistinctPatterns`; the code does not implement that step. The
  experiments set the query budgets directly.

Shared with the paper: Phase 1 halts when a round adds no clause, the learner
uses no acceptance threshold, and with no certificates Phase 2 falls back to
the full vocabulary.

## Naming map (code docstrings vs. paper)

The docstrings predate the paper's final numbering and use the project's
internal names:

| In the code | In the paper |
| --- | --- |
| `T1`, `T2` | Theorems 1 and 2 |
| `L1` | Lemma 1 |
| `Lemma A`, `Lemma B` | Lemmas 2 and 3 |
| `Corollary T2.1` | Corollary 1 |
| `Move 1`, `Move 2` | Phase 1 and Phase 2 of Algorithm 2 |
| `A1a`, `A1b` | the clean-oracle and realizability halves of Assumption A1 |
| `A1`, `A2` (learner names) | Algorithms 1 and 2 (`PassiveLearn`, `ActiveLearn`) |
| `D1`, `E1`-`E3`, `F1`/`F2` | the Discover / Establish / Differentiate experiments of Section 5 |
| `ALGORITHMS.md`, `ABLATION_LOG`, `FORMAL_FRAMEWORK` | internal research-log documents; their content appears in the paper and its extended version |

## Optional cross-check (external code)

`check_equiv.py` pins this package's log-linear semantics to the JAIR-2025
reference implementation (Vasileiou et al. 2025), and `verify_example.py`
re-derives the motivating example's numbers with it. That repository has no
LICENSE file, so it is referenced rather than vendored: clone
<https://github.com/YODA-Lab/Probabilistic-Monolithic-Model-Reconciling-Explanations>
and point `VASILEIOU_REPO` at the clone:

```sh
VASILEIOU_REPO=/path/to/clone uv run --group crosscheck python check_equiv.py
VASILEIOU_REPO=/path/to/clone uv run --group crosscheck python verify_example.py
```

The simulator and all experiments above run without it.
