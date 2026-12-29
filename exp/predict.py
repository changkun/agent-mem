"""Predict the end-to-end runs from probe data only. No end-to-end outcome is read here.

python predict.py MODEL ARMS SEEDS [BUDGET]  ->  exp/pred/<model>[_c<budget>].json

Theory predictor for one needed fact with age k at step t:
  present  = P(fact intact in the summary)                 retention model chosen on probe data
  access   = present * read + (1 - present) * q_arm(t)     lookups only in arms with a store
             read = success when the value is in the summary (arms with a store, probe data)
  step     = both(t) * access(fact 1) * access(fact 2), and a needed release code must itself be right
             both(t) = success of a two-value question when both values are in the summary, as a function of t
             (run_extra.py base). It replaces read in the arm without a store.
For another summary budget the capacity is scaled in proportion; nothing is refitted.
Baselines fitted on the same probe data:
  const    every access has the pooled success rate of the arm
  geom     present = r^k, no capacity term
"""
import json, math, pathlib, sys
import numpy as np
from scipy.optimize import minimize
import fit as F
from run_e2e import plan
from world import World

HERE = pathlib.Path(__file__).parent
TAG = "c1500"


def lookup_curve(rows):
    """q(n) = sigmoid(a + b ln n) for facts absent from the state, with a weak prior on b."""
    rows = [r for r in rows if not r["in_state"]]
    if not rows:
        return (3.0, 0.0), 0
    y = np.array([r["grade"] == "ok" for r in rows], float)
    x = np.log([r["K"] for r in rows])
    f = lambda t: -np.sum(y * np.log(F.sig(t[0] + t[1] * x) + 1e-9) + (1 - y) * np.log(1 - F.sig(t[0] + t[1] * x) + 1e-9)) + 0.5 * t[1] ** 2 + 0.02 * t[0] ** 2
    r = minimize(f, [1.0, 0.0], method="Nelder-Mead")
    return tuple(float(v) for v in r.x), len(rows)


def present_curve(model_name, theta, seed, steps):
    """P(intact | k, K) for the end-to-end world, which carries one extra fact (the release code) per segment."""
    F._inflow.clear()
    w = World(seed, steps)
    new = np.array([sum(1 for h in w.hist.values() for x in h if x["seg"] == j) + (j > 1) for j in range(1, steps + 1)], float)
    live = np.array([len(w.truth(j)) + j - 1 for j in range(1, steps + 1)], float)
    n = max(32, steps); pad = n - steps
    F._inflow[seed, n] = np.concatenate([new, np.zeros(pad)]), np.concatenate([live, np.repeat(live[-1], pad)])
    rows = [dict(seed=seed, K=K, k=k, n_live=live[K - 1]) for K in range(1, steps + 1) for k in range(1, K + 1)]
    p = F.MODELS[model_name][0](theta, rows)
    return {(r["k"], r["K"]): float(v) for r, v in zip(rows, p)}


def survival(access, plans, both=lambda t: 1.0, mc=2000, seed=0):
    """Monte Carlo over runs. A code is right only if the step that produced it was right."""
    rng = np.random.default_rng(seed)
    out_step, first = {}, []
    for s, st in plans.items():
        ok = np.ones((mc, len(st) + 1), bool)
        for x in st:
            t = x["t"]
            o = rng.random(mc) < both(t)
            for it, k in zip(x["items"], x["k"]):
                o &= rng.random(mc) < access(s, k, t)
                if it[0] == "code":
                    o &= ok[:, it[1]]
            ok[:, t] = o
        out_step[s] = ok[:, 1:].mean(0).tolist()
        first.append(np.logical_and.accumulate(ok[:, 1:], axis=1).mean(0))
    return out_step, np.mean(first, 0).tolist()


def components(model, tag=TAG, base="M8 M7 + density grows", budget=1500):
    probe = F.load(f"probe_{model}_{tag}*.jsonl")
    summ = [dict(r, grade="ok" if r["in_state"] else "miss") for r in F.summary_rows(model, tag)]
    single = [r for r in probe if r["arm"] in ("IDX", "GREP") and r["in_state"]]
    read = (sum(r["grade"] == "ok" for r in single) + 1) / (len(single) + 2)
    q = {a: lookup_curve([r for r in probe if r["arm"] == a]) for a in ("IDX", "GREP")}
    full = [r for r in probe if r["arm"] == "FULL"]
    fr = {K: np.mean([r["grade"] == "ok" for r in full if r["K"] == K]) for K in sorted({r["K"] for r in full})}
    pooled = {a: float(np.mean([r["grade"] == "ok" for r in probe if r["arm"] == a])) for a in ("SUM", "IDX", "GREP", "FULL")}
    ar = F.load(f"base_{model}.jsonl")
    both = lookup_curve([dict(r, in_state=False, grade="ok" if r["ok"] else "miss") for r in ar])[0]
    theta = F.fit(base, summ)
    theta[1] += math.log(budget / 1500)          # capacity proportional to the budget
    return dict(theta=theta.tolist(), name=base, budget=budget, geom=F.fit("M0 geometric r^k", summ).tolist(), read=read, both=both,
                n_read=len(single), q={a: v[0] for a, v in q.items()}, n_q={a: v[1] for a, v in q.items()}, full={int(k): float(v) for k, v in fr.items()}, pooled=pooled)


def main():
    model, arms, seeds = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
    base = "M8 M7 + density grows"
    name = model if budget == 1500 else f"{model}_c{budget}"
    lo, hi = map(int, seeds.split("-"))
    steps = 24
    plans = {s: plan(s, steps)[1] for s in range(lo, hi + 1)}
    c = components(model, base=base, budget=budget)
    theta, geom = np.array(c["theta"]), np.array(c["geom"])
    pres = {s: present_curve(c["name"], theta, s, steps) for s in plans}
    Ks = sorted(c["full"])
    res = dict(model=model, seeds=[lo, hi], steps=steps, components=c, arms={})
    both = lambda t: float(F.sig(c["both"][0] + c["both"][1] * math.log(t)))
    for arm in arms:
        q = c["q"].get(arm)
        look = (lambda t: float(F.sig(q[0] + q[1] * math.log(t)))) if q else (lambda t: 0.0)
        if arm == "FULL":
            theory = lambda s, k, t: float(np.interp(math.log(t), np.log(Ks), [c["full"][K] for K in Ks]))
            geo = theory
        else:
            rd = c["read"] if q else 1.0
            theory = lambda s, k, t: pres[s][k, t] * rd + (1 - pres[s][k, t]) * look(t)
            geo = lambda s, k, t: (lambda p: p * rd + (1 - p) * look(t))(float(F.sig(geom[0])) ** k)
        const = lambda s, k, t: c["pooled"][arm]
        res["arms"][arm] = {n: dict(zip(("step", "survival"), survival(f, plans, both if arm == "SUM" and n != "const" else lambda t: 1.0))) for n, f in (("theory", theory), ("geom", geo), ("const", const))}
        res["arms"][arm]["lookup_at"] = {str(t): look(t) for t in (1, 8, 24)}
    (HERE / "pred").mkdir(exist_ok=True)
    (HERE / "pred" / f"{name}.json").write_text(json.dumps(res))
    print(name, "components", {k: v for k, v in c.items() if k not in ("full",)})
    for arm in arms:
        print(" ", arm, {n: [round(res["arms"][arm][n]["survival"][T - 1], 3) for T in (4, 8, 16, 24)] for n in ("theory", "geom", "const")})


if __name__ == "__main__":
    main()
