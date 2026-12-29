"""How well do the assumptions of the theory hold for the Claude runs? -> results/assumptions.json
  rate       share of older facts lost per compaction, early and late: a constant r needs them equal
  dispersion variance of the number of facts lost in one compaction over the binomial variance: independence needs 1
  unnoticed  failures of the summary alone in which the agent gives a wrong value instead of "unknown" (beta = unnoticed / fail)
  IDX, GREP  gaps that the harness with a store fills (q = filled / gaps), and the prediction S = A + q (1 - beta) (1 - A),
             where A is the success of the summary alone on the same questions, and q and beta come from the other seeds
  steps      complete runs: observed share of runs without error against the product of the step success rates
"""
import json, pathlib
import numpy as np
import fit as F
import harness as H
from world import World

HERE = pathlib.Path(__file__).parent
M = {"Haiku": "claude-haiku-5-5", "Sonnet": "claude-sonnet-5-6", "Opus": "claude-opus-5-6"}
out = {}


def losses(model):
    """(run, compaction, facts at risk, facts lost) of the summary alone with 1500 characters."""
    v = []
    S = {(r["seed"], r["K"]): r["summary"] for r in F.load(f"state_{model}_c1500*.jsonl") if r.get("summary")}
    for s in sorted({a for a, _ in S}):
        w = World(s, 32)
        for k in range(2, 33):
            if (s, k) in S and (s, k - 1) in S:
                old = [f["value"] for f in w.truth(k).values() if f["seg"] < k and H.holds(S[s, k - 1], f["value"])]
                v.append((s, k, len(old), sum(not H.holds(S[s, k], x) for x in old)))
    return v


for name, m in M.items():
    v = losses(m); o = out[name] = {}
    per = lambda a, b: sum(l for _, k, n, l in v if a <= k <= b) / max(1, sum(n for _, k, n, l in v if a <= k <= b))
    o["rate"] = {"2-8": per(2, 8), "9-16": per(9, 16), "17-32": per(17, 32)}
    num = den = 0
    for a, b in ((2, 8), (9, 16), (17, 32)):          # rate may differ between periods, so only the excess within a period counts
        p = per(a, b)
        num += sum((l - n * p) ** 2 for _, k, n, l in v if a <= k <= b); den += sum(n * p * (1 - p) for _, k, n, l in v if a <= k <= b)
    o["dispersion"], o["compactions"], o["lost"] = num / den if den else None, len(v), sum(l for *_, l in v)
    # weak model: S = A + q (1 - beta) (1 - A)
    P = F.load(f"probe_{m}_c1500*.jsonl"); key = lambda r: (r["seed"], r["K"], r["svc"], r["attr"])
    alone = {key(r): r["grade"] for r in P if r["arm"] == "SUM"}
    fail = [(k[0], g in ("wrong", "stale")) for k, g in alone.items() if g != "ok"]
    o["fail"], o["unnoticed"] = len(fail), sum(b for _, b in fail)
    for arm in ("IDX", "GREP"):
        R = [r for r in P if r["arm"] == arm and key(r) in alone]; seeds = sorted({r["seed"] for r in R})
        gap = [(r["seed"], r["grade"] == "ok") for r in R if alone[key(r)] == "miss"]
        o[arm] = dict(gaps=len(gap), filled=sum(b for _, b in gap), cells={})
        for K in sorted({r["K"] for r in R}):
            x = [r for r in R if r["K"] == K]; pred = []
            for s in seeds:                            # q and beta come from the other seeds
                q = [b for t, b in gap if t != s]; be = [b for t, b in fail if t != s]; y = [alone[key(r)] == "ok" for r in x if r["seed"] == s]
                if q and be and y:
                    A = np.mean(y); pred.append(A + np.mean(q) * (1 - np.mean(be)) * (1 - A))
            if pred:
                o[arm]["cells"][K] = dict(A=np.mean([alone[key(r)] == "ok" for r in x]), observed=np.mean([r["grade"] == "ok" for r in x]), predicted=np.mean(pred))

for name, arm in (("Haiku", "SUM"), ("Haiku", "IDX"), ("Haiku", "GREP"), ("Haiku", "FULL"), ("Sonnet", "SUM"), ("Sonnet", "GREP")):
    R = F.load(f"e2e_{M[name]}_{arm}.jsonl"); seeds = sorted({r["seed"] for r in R}); T = max(r["t"] for r in R)
    ok = np.array([[next(r["ok"] for r in R if r["seed"] == s and r["t"] == t) for t in range(1, T + 1)] for s in seeds], float)
    u = 1 - ok.mean(0); prod = np.cumprod(1 - u); obs = np.cumprod(ok, 1).mean(0)
    per_run = ok.mean(1); p = ok.mean()
    rng = np.random.default_rng(0)                    # null: steps of different runs exchanged, which keeps the rate of each step
    null = np.array([np.stack([rng.permutation(c) for c in ok.T], 1).mean(1).var(ddof=1) for _ in range(4000)])
    out.setdefault("steps", {})[f"{name} {arm}"] = dict(runs=len(seeds), union_bound_4=float(max(0, 1 - u[:4].sum())), product_4=float(prod[3]), observed_4=float(obs[3]), upper_4=float(1 - u[:4].max()),
        product_8=float(prod[7]), observed_8=float(obs[7]), run_var_ratio=float(per_run.var(ddof=1) / null.mean()), p_value=float((null >= per_run.var(ddof=1)).mean()))
(HERE / "results" / "assumptions.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=None, default=lambda v: round(float(v), 3))[:3500])
