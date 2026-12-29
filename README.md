# agent-mem

How long can an agent run if its memory lives outside the context window?

**Read the paper: [`paper/main.pdf`](paper/main.pdf)**

The project tests this conjecture: agents forget more with every compaction, find the right memory less often,
and therefore have a limit on long horizons. The unit of analysis is the pair (model, harness).

| claim | verdict |
|---|---|
| C1 forgetting grows with compactions | conditional: the driver is live information against summary capacity, not the count of compactions |
| C2 lookup success falls with store size | conditional: true for flat indexes and colliding names, false for search with a distinct key |
| C3 failures accelerate | mostly false: the failure rate levels off, except with unchecked write-back or decaying lookups |
| C4 finite limit | true, but any constant failure rate already causes it; it needs no forgetting |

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
cd paper && latexmk -pdf main.tex
```

The raw answers of the models are in `exp/data/`. The analysis scripts work on these files without new calls,
except `losses.py`, which needs the local call cache (its result is stored in `exp/results/losses.json`).
