"""Test of the capacity law across summary budgets.

python scaling.py predict   writes exp/pred/scaling.json from the 1500-character summaries only
python scaling.py check     compares it with the summaries of other budgets

Rule under test: the number of facts a summary holds is proportional to its budget, C(b) = C(1500) * b / 1500,
and the share of live facts held is min(1, C(b)/N). It does not mention the number of compactions.
"""
import glob, json, pathlib, sys
import numpy as np
import fit as F

HERE = pathlib.Path(__file__).parent
BUDGETS = [600, 3000]
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"]


def table(model, tag):
    """(seed, K) -> (live facts, facts held)"""
    g = {}
    for r in F.summary_rows(model, tag):
        a = g.setdefault((r["seed"], r["K"]), [r["n_live"], 0]); a[1] += r["in_state"]
    return g


def capacity(g):
    """Largest number of facts held per run, averaged over runs. A lower bound if a run never lost a fact."""
    seeds = sorted({s for s, _ in g})
    peak = [max(h for (s, _), (_, h) in g.items() if s == x) for x in seeds]
    full = [all(h >= 0.98 * n for (s, _), (n, h) in g.items() if s == x) for x in seeds]
    N, h = np.array([v[0] for v in g.values()]), np.array([v[1] for v in g.values()])
    cs = np.arange(5, 500, 0.5)
    ls = float(cs[np.argmin([((np.minimum(1, c / N) - h / N) ** 2).sum() for c in cs])])
    return dict(least_squares=ls, mean_peak=float(np.mean(peak)), never_full=bool(all(full)), n_runs=len(seeds))


def predict():
    out = {}
    for m in MODELS:
        g = table(m, "c1500")
        if g:
            c = capacity(g)
            out[m] = dict(c1500=c, C={str(b): c["least_squares"] * b / 1500 for b in BUDGETS}, lower_bound_only=c["never_full"])
    (HERE / "pred").mkdir(exist_ok=True)
    (HERE / "pred" / "scaling.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def check():
    pred, res = json.loads((HERE / "pred" / "scaling.json").read_text()), {}
    for m, p in pred.items():
        for b, C in p["C"].items():
            if not glob.glob(str(HERE / f"data/state_{m}_c{b}*.jsonl")):
                continue
            g = table(m, f"c{b}"); c = capacity(g)
            by = {}
            for (s, K), (n, h) in g.items():
                by.setdefault(K, []).append((n, h))
            res[f"{m} c{b}"] = dict(C_pred=C, lower_bound_only=p["lower_bound_only"], C_obs=c, recall={K: dict(N=float(np.mean([n for n, _ in v])), obs=float(np.mean([h / n for n, h in v])),
                                    pred=float(np.mean([min(1, C / n) for n, _ in v]))) for K, v in sorted(by.items())})
            print(m, b, f"C predicted {C:.0f}{'+' if p['lower_bound_only'] else ''}, observed {c['least_squares']:.0f}, runs {c['n_runs']}")
            print("   K: obs/pred  " + "  ".join(f"{K}: {x['obs']:.2f}/{x['pred']:.2f}" for K, x in res[f"{m} c{b}"]["recall"].items()))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scaling.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    dict(predict=predict, check=check)[sys.argv[1]]()
