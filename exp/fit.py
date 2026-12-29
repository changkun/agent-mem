"""Fit and compare retention models on probe data (SUM arm), with leave-one-seed-out scoring.

Every model gives P(answer correct | age k, compactions K). Parameters are fitted by
maximum likelihood on all seeds but one, scored by mean log loss on the seed left out.
Lower is better. The ladder is the hill climb: each step fixes the main residual of the step before.
"""
import glob, json, math, pathlib, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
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


# Each model: (names, start vector in unconstrained space, function(theta, rows) -> P(ok))
def arr(rows, key):
    return np.array([r[key] for r in rows], float)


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

def evict(C, carry, rows, lam=0.0):
    """Expected-value recursion. New facts are kept with odds exp(lam) relative to old ones."""
    out = np.zeros(len(rows))
    seeds = {}
    for i, r in enumerate(rows):
        seeds.setdefault(r["seed"], []).append(i)
    for s, idx in seeds.items():
        new, live = inflow(s)
        surv = np.zeros((33, 33))           # surv[j, K]: fact written in segment j still held after K
        held = 0.0
        for K in range(1, 33):
            old = held * carry
            old = min(old, live[K - 1] - 0.0) * (1 - max(0.0, new[K - 1] - (live[K - 1] - (live[K - 2] if K > 1 else 0))) / max(live[K - 2] if K > 1 else 1, 1))
            nw = new[K - 1]
            if old + nw <= C:
                ko = kn = 1.0
            else:                            # find survival with odds ratio exp(lam)
                lo, hi = -40.0, 40.0
                for _ in range(50):
                    mid = (lo + hi) / 2
                    if old * sig(mid) + nw * sig(mid + lam) > C: hi = mid
                    else: lo = mid
                ko, kn = sig(lo), sig(lo + lam)
            surv[1:K, K] = surv[1:K, K - 1] * carry * ko
            surv[K, K] = kn
            held = old * ko + nw * kn
        for i in idx:
            out[i] = surv[int(rows[i]["K"] - rows[i]["k"] + 1), int(rows[i]["K"])]
    return out

def m5(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), 1.0, rows)

def m6(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), sig(t[2]), rows)

def m7(t, rows):
    return sig(t[0]) * evict(np.exp(t[1]), sig(t[2]), rows, t[3])

MODELS = {
    "M0 geometric r^k": (m0, [2.0]),
    "M1 write loss + r^(k-1)": (m1, [2.0, 2.0]),
    "M2 protected class": (m2, [2.0, 1.0, 0.0]),
    "M3 Beta mixture": (m3, [2.0, 1.0, 0.0]),
    "M4 capacity C/N, no age": (m4, [2.0, 4.0]),
    "M5 capacity eviction": (m5, [2.0, 4.0]),
    "M6 M5 + carry loss": (m6, [2.0, 4.0, 4.0]),
    "M7 M6 + age preference": (m7, [2.0, 4.0, 4.0, 0.0]),
}

def nll(t, f, rows, y):
    p = np.clip(f(t, rows), 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 1e-4 * np.sum((np.asarray(t) / 10) ** 2)

def fit(name, rows):
    f, x0 = MODELS[name]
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

if __name__ == "__main__":
    models = sys.argv[1:] or sorted({pathlib.Path(p).name.split("_")[1] for p in glob.glob(str(DATA / "probe_*_w200.jsonl"))})
    for m in models:
        rows = [r for r in load(f"probe_{m}_w200.jsonl") if r["arm"] == "SUM"]
        y = np.array([r["grade"] == "ok" for r in rows], float)
        print(m, "rows", len(rows), "null", round(float(-np.mean(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))), 4))
        for name in MODELS:
            v, per = loso(name, rows)
            t = fit(name, rows)
            print(f"  {name:28s} LOSO log loss {v:.4f}   theta {np.round(t, 2)}")
