"""Analysis of prediction 10 (PREDICTIONS.md): does the failure rate with a store level off? New seeds only.

Written before the runs were started. Reads data/e2e_*_repeat.jsonl -> results/repeat.json. No model calls."""
import json
import numpy as np
from scipy import stats
import long as L

FILES = "_repeat"
HALVES = ((49, 58), (59, 68))


def interval(v, n=100000):
    """Mean with two 95% intervals over runs: percentile bootstrap (as in prediction 7) and Student t."""
    v = np.array(v, float); v = v[~np.isnan(v)]
    rng = np.random.default_rng(10)
    b = np.concatenate([v[rng.integers(0, len(v), (n // 10, len(v)))].mean(1) for _ in range(10)])
    lo, hi = np.percentile(b, [2.5, 97.5]); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    r = lambda x: round(float(x), 4)
    return dict(mean=r(v.mean()), lo=r(lo), hi=r(hi), t_lo=r(v.mean() - h), t_hi=r(v.mean() + h), runs=len(v))


def verdict(d):
    """The rule of prediction 7. It has to hold with both intervals."""
    out = [n for n, a in (("levels off", max(d["hi"], d["t_hi"]) < 0.10), ("keeps rising", min(d["lo"], d["t_lo"]) > 0)) if a]
    return " and ".join(out) or "undecided"


def analyse(D):
    """D: harness -> seed -> step -> row, with the same seeds for both harnesses."""
    wrong = lambda r: [not r["ok"]]
    both = lambda f, wins=L.WIN: np.nanmean([L.by_window(D[a], f, wins) for a in ("IDX", "GREP")], axis=0)
    parts = dict(held=lambda r: [float(h) for h in r["held"]], right_if_held=lambda r: [L.right(r, i) for i in (0, 1) if r["held"][i]],
                 right_if_not_held=lambda r: [L.right(r, i) for i in (0, 1) if not r["held"][i]], wrong_without_wrong_input=lambda r: wrong(r) if not r["inherited"] else [])
    W = both(wrong); c = interval(W[:, 2] - W[:, 1])
    out = dict(seeds=sorted(D["IDX"]), wrong=[interval(x) for x in W.T], change=c, verdict=verdict(c), change_first=interval(W[:, 1] - W[:, 0]),
               halves=[interval(x) for x in both(wrong, HALVES).T], blocks=[interval(x) for x in both(wrong, L.BLOCKS).T])
    for a in ("IDX", "GREP"):
        w = L.by_window(D[a], wrong)
        out[a] = dict(wrong=[interval(x) for x in w.T], change=interval(w[:, 2] - w[:, 1]), change_first=interval(w[:, 1] - w[:, 0]), blocks=[interval(x) for x in L.by_window(D[a], wrong, L.BLOCKS).T])
        for n, f in parts.items():
            m = L.by_window(D[a], f)
            out[a][n] = dict(periods=[interval(x) for x in m.T], change=interval(m[:, 2] - m[:, 1]))
        out[a]["lookups"] = [round(float(np.mean([r["n_lookups"] for d in D[a].values() for t, r in d.items() if x <= t <= y])), 2) for x, y in L.WIN]
    return out


def load(files):
    D = {a: L.runs(a, files) for a in ("IDX", "GREP")}
    same = sorted(set(D["IDX"]) & set(D["GREP"]))          # a run counts only if both harnesses completed the seed
    return {a: {s: d[s] for s in same if len(d[s]) == L.LAST} for a, d in D.items()}


if __name__ == "__main__":
    new, old = load(FILES), load("_long*")
    if not new["IDX"]:
        new = old; print("TEST ON THE OLD RUNS, nothing is written")
    P = json.loads((L.HERE / "pred" / f"long_{L.M}_520-556.json").read_text())["arms"]
    fail = lambda a: [round(1 - float(np.mean(P[a]["step"][x - 1:y])), 3) for x, y in L.WIN]
    res = dict(new=analyse(new), predicted={a: fail(a) for a in ("IDX", "GREP", "IDX constant q", "GREP constant q")},
               pooled=analyse({a: {**old[a], **new[a]} for a in new}))
    assert not set(old["IDX"]) & set(new["IDX"]) or new is old
    if new is not old:
        (L.HERE / "results" / "repeat.json").write_text(json.dumps(res, indent=1))
    p = lambda d: f"{d['mean']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}; t {d['t_lo']:+.3f} to {d['t_hi']:+.3f}) n={d['runs']}"
    for k in ("new", "pooled"):
        r = res[k]; print(k, "| wrong", [round(x["mean"], 3) for x in r["wrong"]], "| change", p(r["change"]), "|", r["verdict"], "| first change", p(r["change_first"]))
        print("   halves of the last period", [p(x) for x in r["halves"]])
        for a in ("IDX", "GREP"):
            print("  ", a, "wrong", [round(x["mean"], 3) for x in r[a]["wrong"]], "change", p(r[a]["change"]), "lookups", r[a]["lookups"])
            for n in ("held", "right_if_held", "right_if_not_held", "wrong_without_wrong_input"):
                print("      ", n, [round(x["mean"], 3) for x in r[a][n]["periods"]], "change", p(r[a][n]["change"]))
    print("predicted", res["predicted"])
