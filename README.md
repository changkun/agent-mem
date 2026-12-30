# agent-mem

How long can an agent run if its memory lives outside the context window?

**Read the paper: [`paper/main.pdf`](paper/main.pdf)**

The project tests this conjecture: agents forget more with every compaction, find the right memory less often,
and therefore have a limit on long horizons. Each claim holds for some harnesses and fails for others with the same model,
so every result is stated for a combination of model, harness and workload.
Section 6 of the paper lists which assumptions are realistic and which results follow from weaker ones.

| claim | verdict |
|---|---|
| C1 forgetting grows with the number of compactions | true only in some cases: compactions cost little while the summary has room. For Haiku they remove many facts from a full summary, even if no new facts arrive |
| C2 lookup success falls as the store grows | true only in some cases: true if the agent chooses from a flat index or if names collide, false for a search with a distinct name that the agent knows |
| C3 the failure rate keeps growing | true only in some cases: false in the model if lookups do not get worse, where it rises at first and then levels off. In longer runs of Haiku with a store it still rose up to step 68, but only about half as fast as at first. The runs do not show whether it ever becomes constant |
| C4 there is a finite limit | true, but any constant failure rate already causes it, also without forgetting |

## Layout

| path | content |
|---|---|
| `paper/` | LaTeX source, figures, PDF |
| `lean/` | Lean 4 proofs of the theorems, theorem table in `lean/README.md` |
| `sim/` | simulator that does not use the formulas, and tests of the theory |
| `exp/` | experiments on Claude models, data, predictions committed before the data (`exp/PREDICTIONS.md`) |
| `docs/` | theory specification and literature notes |

## Reproduce

```sh
cd lean && lake exe cache get && lake build      # Lean 4.37.1 and Mathlib
python3 -m pytest sim exp                        # tests
python3 sim/run_all.py                           # simulation results and figures
cd exp && ./run_calibration.sh                   # calls Claude models through the `claude` CLI, costs money
python3 exp/make_numbers.py                      # numbers used in the paper, from the stored data
python3 exp/figures.py                           # figures of the Claude section
python3 paper/theory_figures.py                  # figures of the theory section, computed from the formulas
cd paper && latexmk -pdf main.tex
```

The raw answers of the models are in `exp/data/`. The analysis scripts work on these files without new calls,
except `losses.py`, `loss_stages.py`, `long_checks.py`, `spend.py`, `effort.py` and `regrade.py`, which need the local call cache (their results are stored in `exp/results/` and `exp/data/`).
