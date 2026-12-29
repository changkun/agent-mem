"""Fit and compare retention models on probe data (SUM arm), with leave-one-seed-out scoring.

Every model gives P(answer correct | age k, compactions K). Parameters are fitted by
maximum likelihood on all seeds but one, scored by mean log loss on the seed left out.
Lower is better. The ladder is the hill climb: each step fixes the main residual of the step before.
"""
import functools, glob, json, math, pathlib, re, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from harness import holds
from world import World

DATA = pathlib.Path(__file__).parent / "data"
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def load(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(DATA / pattern))) for l in open(f)]


_inflow = {}
def inflow(seed, kmax=32):
    """New-or-updated facts per segment and live facts after each segment."""
    if (seed, kmax) not in _inflow:
        w = World(seed, kmax)
        new = np.array([sum(1 for h in w.hist.values() for x in h if x["seg"] == j) for j in range(1, kmax + 1)], float)
        live = np.array([len(w.truth(j)) for j in range(1, kmax + 1)], float)
        _inflow[seed, kmax] = new, live
    return _inflow[seed, kmax]


KS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]


def summary_rows(model, tag, Ks=KS, field="summary"):
    """One row per live fact and checkpoint: is the current value in the summary? Uses every fact, not only the probed ones."""
    out = []
    for st in load(f"state_{model}_{tag}*.jsonl"):
        if st["K"] in Ks and st.get(field):
            w = _world(st["seed"])
            truth = w.truth(st["K"])
            for (svc, attr), f in truth.items():
                out.append(dict(model=model, seed=st["seed"], K=st["K"], k=st["K"] - f["seg"] + 1, n_live=len(truth), style=f["style"], svc=svc, attr=attr,
                                in_state=holds(st[field], f["value"]), chars=len(st[field])))
    return out


@functools.lru_cache(None)
def _world(seed, n=32):
    return World(seed, n)


# Each model: (names, start vector in unconstrained space, function(theta, rows) -> P(ok))
class Rows(list):
    """List of rows that remembers its columns."""
    def __init__(self, x):
        super().__init__(x); self.col = {}


def arr(rows, key):
    if not isinstance(rows, Rows):
        return np.array([r[key] for r in rows], float)
    if key not in rows.col:
        rows.col[key] = np.array([r[key] for r in rows], float)
    return rows.col[key]


def m0(t, rows):
    return sig(t[0]) ** arr(rows, "k")

def m1(t, rows):
    return sig(t[0]) * sig(t[1]) ** (arr(rows, "k") - 1)

def m2(t, rows):
    p = sig(t[2])
    return sig(t[0]) * (p + (1 - p) * sig(t[1]) ** (arr(rows, "k") - 1))

def m3(t, rows):
    a, b = np.exp(np.clip(t[1], -6, 8)), np.exp(np.clip(t[2], -6, 8))
    k = arr(rows, "k") - 1
    return sig(t[0]) * np.exp(betaln(a + k, b) - betaln(a, b))

def m4(t, rows):
    """Capacity only: every live fact has the same chance C/N, age is irrelevant."""
    C = np.exp(t[1])
    return sig(t[0]) * np.minimum(1, C / arr(rows, "n_live"))

def evict_growing(C, g, carry, rows, lam):
    return evict(C, carry, rows, lam, g)


@functools.lru_cache(256)
def _flows(seeds, kmax=32):
    """Per seed and compaction: new facts, live facts, share of older facts that this segment replaces."""
    f = [inflow(s, kmax) for s in seeds]
    new, live = np.array([x[0] for x in f]), np.array([x[1] for x in f])
    prev = np.concatenate([np.zeros((len(seeds), 1)), live[:, :-1]], 1)
    return new, live, np.where(prev > 0, (new - (live - prev)) / np.maximum(prev, 1), 0.0)


def evict(C, carry, rows, lam=0.0, g=0.0):
    """Expected-value recursion for all seeds at once. A summary holds at most C facts. If it is over-full,
    facts leave at random; new facts stay with odds exp(lam) relative to old ones. carry = survival when there is room."""
    seeds, si = np.unique(arr(rows, "seed").astype(int), return_inverse=True)
    n = max(32, int(arr(rows, "K").max()))
    new, live, repl = _flows(tuple(seeds.tolist()), n)
    C = np.broadcast_to(C, n + 1)                # one capacity, or one per compaction (index K)
    e, S = np.exp(np.clip(lam, -12, 12)), len(seeds)
    surv = np.zeros((S, n + 1, n + 1))                 # surv[s, j, K]: fact written in segment j, still held after K
    held = np.zeros(S)
    for K in range(1, n + 1):
        old, nw = held * carry * (1 - repl[:, K - 1]), new[:, K - 1]
        cap = np.maximum(C[K], C[K] ** (1 - g) * np.maximum(live[:, K - 1], 1) ** g) if g else C[K]
        # keep probabilities x/(1+x) for old and ex/(1+ex) for new facts with old*ko + new*kn = C: quadratic in x
        a = e * (old + nw - cap); b = old + e * nw - cap * (1 + e)
        with np.errstate(all="ignore"):
            x = np.where(a > 1e-9, (-b + np.sqrt(np.maximum(b * b + 4 * np.maximum(a, 1e-12) * cap, 0))) / (2 * np.maximum(a, 1e-12)), np.inf)
            ko = np.where(np.isfinite(x), x / (1 + x), 1.0); kn = np.where(np.isfinite(x), e * x / (1 + e * x), 1.0)
        surv[:, 1:K, K] = surv[:, 1:K, K - 1] * (carry * ko)[:, None]
        surv[:, K, K] = kn
        held = old * ko + nw * kn
    K, k = arr(rows, "K").astype(int), arr(rows, "k").astype(int)
    return surv[si, K - k + 1, K]

def m5(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), 1.0, rows)

def m6(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), sig(t[2]), rows)

def m7(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), sig(t[2]), rows, t[3])

def m8(t, rows):
    """Tight re-encoding: the summary first uses a loose notation and becomes denser only when it must.
    Capacity grows with demand from C to C*exp(t[4]) as live facts grow: C_eff = C * (N/C)^g, 0 <= g <= 1."""
    g = sig(t[4])
    return sig(t[0]) * evict_growing(np.exp(t[1]), g, sig(t[2]), rows, t[3])


MODELS = {
    "M0 geometric r^k": (m0, [2.0]),
    "M1 write loss + r^(k-1)": (m1, [2.0, 2.0]),
    "M2 protected class": (m2, [2.0, 1.0, 0.0]),
    "M3 Beta mixture": (m3, [2.0, 1.0, 0.0]),
    "M4 capacity C/N, no age": (m4, [2.0, 4.0]),
    "M5 capacity eviction": (m5, [2.0, 4.0]),
    "M6 M5 + carry loss": (m6, [2.0, 4.0, 4.0]),
    "M7 M6 + age preference": (m7, [2.0, 4.0, 4.0, 0.0]),
    "M8 M7 + density grows": (m8, [2.0, 4.0, 4.0, 0.0, 0.0]),
}

def nll(t, f, rows, y):
    p = np.clip(f(t, rows), 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 1e-4 * np.sum((np.asarray(t) / 10) ** 2)

def fit(name, rows):
    f, x0 = MODELS[name]
    rows = rows if isinstance(rows, Rows) else Rows(rows)
    y = np.array([r["grade"] == "ok" for r in rows], float)
    best = None
    starts = [np.array(x0)] + ([np.array(x0) + d for d in ([0, -0.7] + [0] * (len(x0) - 2), [0, 0.7] + [0] * (len(x0) - 2))] if len(x0) > 1 else [])
    for s in starts:
        r = minimize(nll, s, args=(f, rows, y), method="Nelder-Mead", options=dict(maxiter=400 * len(x0), xatol=1e-3, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    return best.x

def loso(name, rows):
    f, _ = MODELS[name]
    tot = n = 0
    per = []
    for s in sorted({r["seed"] for r in rows}):
        tr, te = [r for r in rows if r["seed"] != s], [r for r in rows if r["seed"] == s]
        y = np.array([r["grade"] == "ok" for r in te], float)
        v = nll(fit(name, tr), f, te, y)
        per.append(v); tot += v * len(te); n += len(te)
    return tot / n, per

def cap_only(rows):
    """One-parameter capacity c for min(1, c/N), least squares on seed-by-K means. Used for the figure."""
    g = {}
    for r in rows:
        g.setdefault((r["seed"], r["K"]), []).append((r["n_live"], r["in_state"]))
    N = np.array([np.mean([a for a, _ in v]) for v in g.values()]); y = np.array([np.mean([b for _, b in v]) for v in g.values()])
    cs = np.arange(2, 400, 0.5)
    return float(cs[np.argmin([((np.minimum(1, c / N) - y) ** 2).sum() for c in cs])])


def main():
    """python fit.py [TAG] [MODEL ...]   TAG is the budget name in the file names, default c1500."""
    args = sys.argv[1:]
    tag = args.pop(0) if args and re.fullmatch(r"[cw]\d+", args[0]) else "c1500"
    models = args or sorted({pathlib.Path(p).name.split("_")[1] for p in glob.glob(str(DATA / f"probe_*_{tag}*.jsonl"))})
    out = {}
    for m in models:
        rows = [dict(r, grade="ok" if r["in_state"] else "miss") for r in summary_rows(m, tag)]       # target: value present in the summary
        y = np.array([r["grade"] == "ok" for r in rows], float)
        null = float(-np.mean(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))) if 0 < y.mean() < 1 else 0.0
        cell = {}
        for r, v in zip(rows, y):
            cell.setdefault((r["seed"], r["K"]), []).append(v)
        # best possible for a model that knows how many facts each run holds at each K, but not which ones
        oracle = float(np.mean([-(v * np.log(max(np.mean(c), 1e-9)) + (1 - v) * np.log(max(1 - np.mean(c), 1e-9))) for c in cell.values() for v in c]))
        out[m] = dict(oracle=oracle, rows=len(rows), seeds=len({r["seed"] for r in rows}), null=null, capacity=cap_only(rows), models={})
        print(m, "rows", len(rows), "null", round(null, 4), "c", out[m]["capacity"])
        base = None
        for name in MODELS:
            v, per = loso(name, rows)
            t = fit(name, rows)
            base = base or per
            d = np.array(per) - np.array(base)
            out[m]["models"][name] = dict(loso=v, per_seed=per, theta=[float(x) for x in t], seeds_better_than_m0=int((d < 0).sum()))
            print(f"  {name:28s} LOSO log loss {v:.4f}  better than M0 on {(d < 0).sum()}/{len(d)} seeds  theta {np.round(t, 2)}")
    (DATA.parent / "results").mkdir(exist_ok=True)
    f = DATA.parent / "results" / ("ladder.json" if tag == "c1500" else f"ladder_{tag}.json")
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **out}, indent=1))


if __name__ == "__main__":
    main()
