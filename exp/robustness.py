"""Checks added after an adversarial review: accuracy at other summary limits, context size of the index, failure rate over
time in complete runs, losses below the capacity reached so far, and what drives the choice from an index.
Reads data/*.jsonl -> results/robustness.json. Intervals are bootstraps over runs."""
import json, pathlib, random
from collections import defaultdict
import numpy as np
import fit as F
import harness as H
from world import World

M = {"Haiku": "claude-haiku-5-5", "Sonnet": "claude-sonnet-5-6", "Opus": "claude-opus-5-6"}
RNG = np.random.default_rng(1)


def ci(v, n=4000):
    v = np.array(v, float)
    return [round(float(x), 3) for x in np.percentile(v[RNG.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])]


def per_run(R, arm, K):
    d = defaultdict(list)
    for r in R:
        if r["arm"] == arm and r["K"] == K:
            d[r["seed"]].append(r["grade"] == "ok")
    return [float(np.mean(v)) for v in d.values()]


def paired(A, a, B, b, K=32):
    key = lambda R, arm: {(r["seed"], r["svc"], r["attr"]): r["grade"] == "ok" for r in R if r["arm"] == arm and r["K"] == K}
    x, y = key(A, a), key(B, b); q = sorted(set(x) & set(y)); d = defaultdict(list)
    for k in q:
        d[k[0]].append(float(x[k]) - float(y[k]))
    v = [np.mean(z) for z in d.values()]
    return dict(n=len(q), a=round(float(np.mean([x[k] for k in q])), 3), b=round(float(np.mean([y[k] for k in q])), 3), diff=round(float(np.mean(v)), 3), ci=ci(v))


def accuracy():
    out = {}
    for name, m in M.items():
        for b in ("c600", "c1500*", "c3000", "w200"):
            R = F.load(f"probe_{m}_{b}.jsonl")
            for arm in ("SUM",) if b == "c3000" and R else sorted({r["arm"] for r in R}):       # the other harnesses at 3000 characters: long.py
                out[f"{name} {b.strip('*')} {arm}"] = {K: dict(mean=round(float(np.mean(v)), 3), runs=len(v), ci=ci(v)) for K in (8, 16, 32) if (v := per_run(R, arm, K))}
    return out


def length():
    out = {}
    for name, m in M.items():
        for b in ("c1500*", "c3000", "w200"):
            S = [r for r in F.load(f"state_{m}_{b}.jsonl")]
            s = [len(r["summary"]) for r in S if r["K"] == 32 and r.get("summary")]
            idx = defaultdict(int)
            for r in S:
                if r.get("annotation"):
                    idx[r["seed"]] += len(r["annotation"]) + 15          # file name and separator
            if s:
                out[f"{name} {b.strip('*')}"] = dict(summary=round(float(np.mean(s))), index=round(float(np.mean(list(idx.values())))) if idx else None)
    return out


def hazard():
    out = {}
    for name, arms in (("Haiku", ("SUM", "IDX", "GREP", "FULL")), ("Sonnet", ("SUM", "GREP"))):
        for a in arms:
            R = F.load(f"e2e_{M[name]}_{a}.jsonl"); T = defaultdict(dict)
            for r in R:
                T[r["seed"]][r["t"]] = not r["ok"]
            X = np.array([[t[k] for k in sorted(t)] for t in T.values()], float); q = X.reshape(len(X), 4, 6).mean(2)
            out[f"{name} {a}"] = dict(runs=len(X), quarters=[round(float(v), 3) for v in q.mean(0)], rise=round(float((q[:, 3] - q[:, 2]).mean()), 3), ci=ci(q[:, 3] - q[:, 2]))
    return out


def losses():
    """Facts lost while the facts to keep were no more than the run had already held in an earlier summary."""
    out = {}
    for name in ("Haiku", "Sonnet"):
        by = defaultdict(dict); tot = below = 0
        for r in F.load(f"state_{M[name]}_c1500*.jsonl"):
            if r.get("summary"):
                by[r["seed"]][r["K"]] = r["summary"]
        peaks = []
        for s, st in by.items():
            w = World(s, 32); held = set(); old = set(); peak = 0
            for K in sorted(st):
                cur = {(k, f["value"]) for k, f in w.truth(K).items()}
                need = (held & cur) | (cur - old); now = {x for x in cur if H.holds(st[K], x[1])}
                tot += len(need - now); below += len(need - now) if len(need) <= peak else 0
                peak = max(peak, len(now)); held, old = now, cur
            peaks.append(peak)
        out[name] = dict(lost=tot, below_earlier_peak=below, mean_peak=round(float(np.mean(peaks))), max_peak=max(peaks))
    return out


def choice():
    out = {}
    for name, m in M.items():
        for rp in ("name", "quote"):
            R = F.load(f"routing_{m}_{rp}.jsonl"); x = [r for r in R if r["n"] == 128]; one = [r for r in x if r["files_with_service"] == 1]
            bad = [r for r in x if not r["idx_ok"]]
            out[f"{name} {rp}"] = dict(n=len(x), ok=round(float(np.mean([r["idx_ok"] for r in x])), 3), names_setting=round(float(np.mean([bool(r["attr_in_index"]) for r in x])), 3),
                one_file=[sum(r["idx_ok"] for r in one), len(one)], wrong=len(bad), wrong_first3_or_last=sum(r["pick"] in ("seg_001.log", "seg_002.log", "seg_003.log", "seg_128.log") for r in bad))
    W, rule = {}, defaultdict(list)                                       # rule: open the newest file that mentions the service
    for r in F.load(f"routing_{M['Haiku']}_quote.jsonl"):
        w = W.setdefault(r["seed"], World(r["seed"], 128)); j = int(r["src"][4:7]) - 1; k = (r["svc"], r["attr"])
        others = [i for i in range(128) if i != j]; random.Random(f"{r['seed']}-{k}").shuffle(others)
        sub = [j] + others[:r["n"] - 1]; hit = [i for i in sub if k[0] in w.segments[i]]
        assert len(hit) == r["files_with_service"]
        rule[r["n"]].append((max(hit) == j, r["idx_ok"]))
    out["rule"] = {n: [round(float(np.mean([a for a, _ in v])), 2), round(float(np.mean([b for _, b in v])), 2)] for n, v in sorted(rule.items())}
    return out


if __name__ == "__main__":
    h = lambda b: F.load(f"probe_{M['Haiku']}_{b}.jsonl")
    c15, c30, w = h("c1500*"), h("c3000"), h("w200")
    res = dict(accuracy=accuracy(), length=length(), hazard=hazard(), losses=losses(), choice=choice(), paired={
        "IDX1500-SUM3000": paired(c15, "IDX", c30, "SUM"), "GREP1500-SUM3000": paired(c15, "GREP", c30, "SUM"),
        "IDX-FULL": paired(c15, "IDX", c15, "FULL"), "GREP-FULL": paired(c15, "GREP", c15, "FULL"),
        "w200 IDX-SUM": paired(w, "IDX", w, "SUM"), "w200 GREP-SUM": paired(w, "GREP", w, "SUM")})
    (pathlib.Path(__file__).parent / "results" / "robustness.json").write_text(json.dumps(res, indent=1))
    for k in ("length", "hazard", "losses", "choice", "paired"):
        print(k); [print("  ", a, b) for a, b in res[k].items()]
