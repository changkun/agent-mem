"""Main experiment (SUM, 1500 characters) at each effort level: facts held, summary length, losses by cause, output tokens.
Replays the compactions from the local call cache -> results/effort.json."""
import json, hashlib, pathlib, sys
import numpy as np
import harness as H
from llm import CACHE
from world import World

LEVELS = ("low", "medium", "high", "xhigh")


def cached(m, p, e, tag):
    f = hashlib.sha256(json.dumps([m, H.SYS_COMPACT, p, e, tag]).encode()).hexdigest()
    f = CACHE / f[:2] / f"{f}.json"
    return json.loads(f.read_text()) if f.exists() else None


def replay(m, e, s):
    w = World(s, 32); st = ""; rows = []; prev = {}; old_missing = set()
    for j in range(32):
        r = cached(m, H.p_sum(st, w.segments[j], H.Budget(1500)), e, str(s))
        if r is None or r.get("refusal"):
            return rows, "refused" if r else "missing"
        raw = H.tag(r["text"], "summary"); st = new = H.Budget(1500).cut(raw); K = j + 1
        t = {k: f["value"] for k, f in w.truth(K).items()}
        inraw = {k for k, v in t.items() if H.holds(raw, v)}; held = {k for k, v in t.items() if H.holds(new, v)}
        kept = {k for k in prev if k in t and prev[k] == t[k]}          # held before and still valid
        fresh = {k for k in t if k not in prev or prev[k] != t[k]} - old_missing
        rows.append(dict(seed=s, K=K, N=len(t), held=len(held), raw=len(raw), kept=len(new), out=r["out"],
                         by_model=len((kept | fresh) - inraw), by_harness=len(((kept | fresh) & inraw) - held)))
        prev = {k: t[k] for k in held}; old_missing = {k for k in t if k not in held}
    return rows, "complete"


if __name__ == "__main__":
    res = {}
    for m, seeds in (("claude-haiku-5-5", 5), ("claude-sonnet-5-6", 3)):
        for e in LEVELS:
            R, end = zip(*(replay(m, e, s) for s in range(seeds)))
            rows = [r for x in R for r in x]
            if not rows:
                continue
            at = lambda K, f: [f(r) for r in rows if r["K"] == K]
            res[f"{m}_{e}"] = dict(end=list(end), reached=[len(x) for x in R], out_mean=float(np.mean([r["out"] for r in rows])),
                over=float(np.mean([r["raw"] > 1500 for r in rows])), by_model=sum(r["by_model"] for r in rows), by_harness=sum(r["by_harness"] for r in rows),
                share={K: [round(v, 3) for v in at(K, lambda r: r["held"] / r["N"])] for K in (8, 16, 24, 28, 32)},
                held={K: at(K, lambda r: r["held"]) for K in (8, 16, 24, 28, 32)}, length={K: at(K, lambda r: r["kept"]) for K in (8, 16, 24, 28, 32)},
                worst=sorted(((r["by_model"] + r["by_harness"], r["seed"], r["K"], r["by_model"], r["raw"]) for r in rows), reverse=True)[:6])
    (pathlib.Path(__file__).parent / "results" / "effort.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v["end"], v["reached"], f"out {v['out_mean']:.0f} over {v['over']:.2f} model {v['by_model']} harness {v['by_harness']}")
        for K in (16, 24, 28, 32):
            print("   ", K, "held", v["held"][K], "share", v["share"][K], "len", v["length"][K])
        print("    worst (lost, seed, K, by model, raw length)", v["worst"])
