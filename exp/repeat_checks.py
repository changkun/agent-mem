"""Checks of prediction 10 that were planned AFTER the result was read (post hoc). -> results/repeat_checks.json. No model calls."""
import json
import numpy as np
from scipy import stats
import long as L
import repeat as Q

MID = [(a + b) / 2 for a, b in L.WIN]                       # middle step of each period
wrong = lambda r: [not r["ok"]]


def slowdown(D):
    """Rise per 24 steps in the first and in the second interval between periods, and their difference per seed."""
    W = np.mean([L.by_window(D[a], wrong) for a in ("IDX", "GREP")], axis=0)
    r1, r2 = (24 * (W[:, i + 1] - W[:, i]) / (MID[i + 1] - MID[i]) for i in (0, 1))
    return dict(first=Q.interval(r1), second=Q.interval(r2), second_minus_first=Q.interval(r2 - r1))


def parts(D):
    """Splits the change of the share of wrong facts (periods 2 -> 3) into: fact no longer in the summary, and lower success in each case.

    P(right) = h * a + (1 - h) * b. The split uses the mean of both periods as weights, so the parts add up exactly."""
    out = {}
    for arm in ("IDX", "GREP"):
        def stat(seeds):
            p = []
            for a, b in L.WIN[1:]:
                x = [(r["held"][i], L.right(r, i)) for s in seeds for t in range(a, b + 1) for r in [D[arm][s][t]] for i in (0, 1)]
                h = np.array([bool(v[0]) for v in x]); ok = np.array([bool(v[1]) for v in x])
                p.append((h.mean(), ok[h].mean(), ok[~h].mean()))
            (h0, a0, b0), (h1, a1, b1) = p
            hm, am, bm = (h0 + h1) / 2, (a0 + a1) / 2, (b0 + b1) / 2
            v = (-(h1 - h0) * (am - bm), -hm * (a1 - a0), -(1 - hm) * (b1 - b0))
            return np.array(v + (sum(v),))
        S, rng = sorted(D[arm]), np.random.default_rng(11)
        B = np.array([stat([S[j] for j in rng.integers(0, len(S), len(S))]) for _ in range(1000)])
        m, (lo, hi) = stat(S), np.percentile(B, [2.5, 97.5], axis=0)
        out[arm] = {n: dict(mean=round(float(m[i]), 4), lo=round(float(lo[i]), 4), hi=round(float(hi[i]), 4))
                    for i, n in enumerate(("not_in_summary", "success_if_in_summary", "success_if_not_in_summary", "all"))}
    return out


def sumx(D):
    """SUMX (10 runs, seeds 500-509) minus the new runs of each harness with a store, wrong steps in the last period. Different seeds, so a Welch interval."""
    x, out = L.by_window(L.runs("SUMX"), wrong)[:, 2], {}
    for a in ("IDX", "GREP"):
        y = L.by_window(D[a], wrong)[:, 2]
        va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        h = stats.t.ppf(0.975, (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))) * (va + vb) ** 0.5
        d = x.mean() - y.mean()
        out[a] = dict(mean=round(float(d), 4), lo=round(float(d - h), 4), hi=round(float(d + h), 4), runs=[len(x), len(y)])
    return out


if __name__ == "__main__":
    new, old = Q.load(Q.FILES), Q.load("_long*")
    pool = {a: {**old[a], **new[a]} for a in new}
    W = {k: np.mean([L.by_window(D[a], wrong) for a in ("IDX", "GREP")], axis=0) for k, D in (("old", old), ("new", new))}
    agree = [dict(old=round(float(W["old"][:, i].mean()), 3), new=round(float(W["new"][:, i].mean()), 3),
                  p=round(float(stats.ttest_ind(W["old"][:, i], W["new"][:, i], equal_var=False).pvalue), 3)) for i in range(3)]
    fill = {k: Q.interval(np.nanmean([(lambda m: m[:, 2] - m[:, 1])(L.by_window(D[a], lambda r: [L.right(r, i) for i in (0, 1) if not r["held"][i]])) for a in ("IDX", "GREP")], axis=0)) for k, D in (("new", new), ("pooled", pool))}
    res = dict(slowdown=dict(new=slowdown(new), pooled=slowdown(pool)), parts=dict(new=parts(new), pooled=parts(pool)), old_against_new=agree, lookup_change=fill, sumx_minus_store=sumx(new),
               context={a: round(float(np.mean([d[L.LAST]["chars"] + d[L.LAST]["index_chars"] for d in new[a].values()]))) for a in new})
    (L.HERE / "results" / "repeat_checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1).replace("\n    ", " "))
