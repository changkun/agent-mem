"""Analysis of predictions 7 to 9 (PREDICTIONS.md): longer runs, equal context, compactions without new facts.

Written while the runs were in progress and before any result was read. Reads data/*.jsonl -> results/long.json.
All intervals are 95% bootstrap intervals over runs (seeds)."""
import json, pathlib
from collections import defaultdict
import numpy as np
import fit as F
import harness as H
from world import World

HERE, M = pathlib.Path(__file__).parent, "claude-haiku-5-5"
LAST = 68                       # last step that all runs with a store reached within the spending limit; see the change log in PREDICTIONS.md
WIN = ((1, 24), (25, 48), (49, LAST))
BLOCKS = [(a, min(a + 11, LAST)) for a in range(1, LAST, 12)]
RNG = np.random.default_rng(7)


def ci(v, n=10000):
    v = np.array(v, float)
    v = v[~np.isnan(v)]
    lo, hi = np.percentile(v[RNG.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])
    return dict(mean=round(float(v.mean()), 3), lo=round(float(lo), 3), hi=round(float(hi), 3), runs=len(v))


def verdict(d):
    """Rule of prediction 7."""
    return " and ".join([x for x, c in (("levels off", d["hi"] < 0.10), ("keeps rising", d["lo"] > 0)) if c]) or "undecided"


# ---- 7: longer runs -------------------------------------------------------------------------------------------------
def runs(arm, files="_long*"):
    d = defaultdict(dict)
    for r in F.load(f"e2e_{M}_{arm}{files}.jsonl"):
        if r["t"] <= LAST:
            d[r["seed"]][r["t"]] = r
    return d


def by_window(D, f, wins=WIN):
    """f(row) -> list of 0/1. Returns runs x windows of means (nan if a run has no case)."""
    out = []
    for s in sorted(D):
        out.append([np.mean(v) if (v := [x for t in range(a, b + 1) for x in f(D[s][t])]) else np.nan for a, b in wins])
    return np.array(out, float)


def right(r, i):
    return r["got"][i] is not None and r["got"][i] == r["truth"][i]


def longer():
    pred = json.loads((HERE / "pred" / f"long_{M}.json").read_text())["arms"]
    out, W = {}, {}
    for arm in ("SUM", "SUMX", "IDX", "GREP"):
        D = runs(arm)
        if not D:
            continue
        ok = lambda r: not r.get("refused")
        W[arm] = w = by_window(D, lambda r: [not r["ok"]])
        blocks = by_window(D, lambda r: [not r["ok"]], BLOCKS)
        clean = by_window(D, lambda r: [not r["ok"]] if not r["inherited"] else [])
        held = by_window(D, lambda r: [float(h) for h in r["held"]] if ok(r) else [])
        inside = by_window(D, lambda r: [right(r, i) for i in (0, 1) if r["held"][i]] if ok(r) else [])
        out_ = by_window(D, lambda r: [right(r, i) for i in (0, 1) if not r["held"][i]] if ok(r) else [])
        out[arm] = dict(runs=len(w), seeds=sorted(D), wrong=[ci(x) for x in w.T], predicted=[round(1 - float(np.mean(pred[arm]["step"][a - 1:b])), 3) for a, b in WIN], change=(c := ci(w[:, 2] - w[:, 1])), verdict=verdict(c),
                        blocks=[ci(x) for x in blocks.T], wrong_without_wrong_input=[ci(x) for x in clean.T], held=[ci(x) for x in held.T], right_if_held=[ci(x) for x in inside.T],
                        right_if_not_held=[ci(x) for x in out_.T], refused=sum(bool(r.get("refused")) for d in D.values() for r in d.values()),
                        unknown_among_wrong=[ci(x) for x in by_window(D, lambda r: [r["detected"]] if not r["ok"] else []).T],
                        lookups=[round(float(np.mean([r["n_lookups"] for d in D.values() for t, r in d.items() if a <= t <= b])), 2) for a, b in WIN],
                        context=[round(float(np.mean([r["chars"] + r["index_chars"] for d in D.values() for t, r in d.items() if t == b and ok(r)]))) for _, b in WIN])
    if {"IDX", "GREP"} <= set(W):
        n = min(len(W["IDX"]), len(W["GREP"])); assert out["IDX"]["seeds"][:n] == out["GREP"]["seeds"][:n]
        both = (W["IDX"][:n] + W["GREP"][:n]) / 2
        out["IDX and GREP"] = dict(wrong=[ci(x) for x in both.T], change=(c := ci(both[:, 2] - both[:, 1])), change_first=ci(both[:, 1] - both[:, 0]), verdict=verdict(c))
    if {"IDX", "SUMX"} <= set(W):
        n = len(W["SUMX"]); assert out["IDX"]["seeds"][:n] == out["SUMX"]["seeds"]
        out["SUMX minus IDX"] = [ci(x) for x in (W["SUMX"] - W["IDX"][:n]).T]
        out["SUM minus SUMX"] = [ci(x) for x in (W["SUM"][:n] - W["SUMX"]).T]
    return out


# ---- 8: equal context -----------------------------------------------------------------------------------------------
def answers(pattern, arm, K):
    return {(r["seed"], r["svc"], r["attr"]): r["grade"] == "ok" for r in F.load(pattern) if r["arm"] == arm and r["K"] == K}


def paired(a, b):
    d = defaultdict(list)
    for k in sorted(set(a) & set(b)):
        d[k[0]].append(float(a[k]) - float(b[k]))
    n = sum(map(len, d.values()))
    return dict(ci([np.mean(v) for v in d.values()]), n=n, a=round(float(np.mean([a[k] for k in a if k in b])), 3), b=round(float(np.mean([b[k] for k in b if k in a])), 3))


def equal_context():
    c15, single, c30, c78 = (f"{x}.jsonl" for x in (f"probe_{M}_c1500*", f"single_{M}_c1500", f"probe_{M}_c3000", f"probe_{M}_c7800"))
    acc = {}
    for name, f, arm in (("SUM 1500", c15, "SUM"), ("SUM1 1500", single, "SUM1"), ("GREP 1500", c15, "GREP"), ("IDX 1500", c15, "IDX"), ("SUM 3000", c30, "SUM"), ("SUM1 3000", c30, "SUM1"), ("GREP 3000", c30, "GREP"),
                         ("SUM 7800", c78, "SUM"), ("SUM1 7800", c78, "SUM1"), ("GREP 7800", c78, "GREP")):
        for K in (8, 16, 32):
            d = defaultdict(list)
            for k, v in answers(f, arm, K).items():
                d[k[0]].append(v)
            if d:
                acc.setdefault(name, {})[K] = ci([np.mean(v) for v in d.values()])
    A = lambda f, arm: answers(f, arm, 32)
    pairs = {"IDX 1500 - SUM 7800": (A(c15, "IDX"), A(c78, "SUM")), "IDX 1500 - SUM1 7800": (A(c15, "IDX"), A(c78, "SUM1")), "GREP 7800 - SUM 7800": (A(c78, "GREP"), A(c78, "SUM")),
             "GREP 7800 - SUM1 7800": (A(c78, "GREP"), A(c78, "SUM1")), "GREP 3000 - SUM 3000": (A(c30, "GREP"), A(c30, "SUM")), "GREP 3000 - SUM1 3000": (A(c30, "GREP"), A(c30, "SUM1")),
             "GREP 1500 - SUM1 1500": (A(c15, "GREP"), A(single, "SUM1")), "IDX 1500 - SUM1 1500": (A(c15, "IDX"), A(single, "SUM1")),
             "SUM1 - SUM 1500": (A(single, "SUM1"), A(single, "SUM")), "SUM1 - SUM 3000": (A(c30, "SUM1"), A(c30, "SUM")), "SUM1 - SUM 7800": (A(c78, "SUM1"), A(c78, "SUM"))}
    size = {}
    for b in ("c1500*", "c3000", "c7800"):
        s, h = [], []
        for r in F.load(f"state_{M}_{b}.jsonl"):
            if r["K"] == 32 and r.get("summary"):
                t = World(r["seed"], 32).truth(32)
                s.append(len(r["summary"])); h.append(np.mean([H.holds(r["summary"], x["value"]) for x in t.values()]))
        size[b.strip("*")] = dict(chars=round(float(np.mean(s))), held=ci(h))
    return dict(accuracy=acc, paired={k: paired(*v) for k, v in pairs.items()}, summary=size)


# ---- 9: compactions without new facts --------------------------------------------------------------------------------
def quiet():
    out, with_new = {}, defaultdict(dict)
    for r in F.load(f"state_{M}_c1500*.jsonl"):
        if r.get("summary"):
            with_new[r["seed"]][r["K"]] = r["summary"]
    for f0 in (4, 8, 16, 32):
        st = defaultdict(dict)
        for r in F.load(f"idle_state_{M}_fill{f0}.jsonl"):
            st[r["seed"]][r["K"] - f0] = r
        if not st:
            continue
        surv, share, big, pair, start, a, b = [], [], [], [], [], [], []
        for s in sorted(st):
            h = np.array([st[s][d]["held"] for d in range(29)], bool); base = h[0]
            assert st[s][0]["summary"] == with_new[s][f0]                      # the same start summary as the chain with new facts
            surv.append(h[:, base].mean(1)); share.append(h.mean(1)); start.append((int(base.sum()), len(base)))
            n = h.sum(1); big.append(max((n[:-1] - n[1:]).max(), 0) / max(n[0], 1))
            D = min(28, 32 - f0)
            if D:
                w = World(s, 32); keys = sorted(w.truth(f0)); later = w.truth(f0 + D)
                keep = [i for i, k in enumerate(keys) if base[i] and later[k]["seg"] <= f0]
                now = [H.holds(with_new[s][f0 + D], w.truth(f0)[keys[i]]["value"]) for i in keep]
                a.append(h[D][keep].mean()); b.append(np.mean(now)); pair.append(a[-1] - b[-1])
        S = np.array(surv)
        out[f0] = dict(start=start, curve=[ci(x) for x in S.T], survival=ci(S[:, -1]), per_run=S[:, -1].round(2).tolist(), share_held=[ci(np.array(share)[:, i]) for i in (0, 28)],
                       largest_loss=np.round(big, 2).tolist(), per_compaction=round(float(np.mean(S[:, -1]) ** (1 / 28)), 4))
        if pair:
            out[f0]["with_new_facts"] = dict(compactions=D, without=ci(a), with_new=ci(b), difference=ci(pair))
        R = [r for r in F.load(f"idle_{M}_fill{f0}.jsonl")]
        out[f0]["answers"] = {d: ci([np.mean([r["grade"] == "ok" for r in R if r["seed"] == s and r["K"] == f0 + d]) for s in sorted(st)]) for d in (0, 4, 12, 28) if any(r["K"] == f0 + d for r in R)}
    return out


if __name__ == "__main__":
    res = dict(longer=longer(), equal_context=equal_context(), quiet=quiet())
    (HERE / "results" / "long.json").write_text(json.dumps(res, indent=1))
    p = lambda d: f"{d['mean']:.2f} ({d['lo']:.2f} to {d['hi']:.2f})"
    for k, v in res["longer"].items():
        if isinstance(v, list):
            print(f"{k:16s}", [p(x) for x in v]); continue
        print(f"{k:16s} wrong", [p(x) for x in v["wrong"]], "predicted", v.get("predicted"), "| change", p(v["change"]), v["verdict"])
        for x in ("held", "right_if_held", "right_if_not_held", "wrong_without_wrong_input"):
            if x in v:
                print("    ", x, [p(y) for y in v[x]])
        print("    ", {x: v[x] for x in ("runs", "lookups", "context", "refused") if x in v})
    for k, v in res["equal_context"]["accuracy"].items():
        print(f"{k:12s}", {K: p(x) for K, x in v.items()})
    for k, v in res["equal_context"]["paired"].items():
        print(f"{k:24s} {v['a']:.2f} {v['b']:.2f} diff {p(v)} n={v['n']}")
    print(res["equal_context"]["summary"])
    for k, v in res["quiet"].items():
        print("start after", k, "survival", p(v["survival"]), v["per_run"], "largest", v["largest_loss"], "start", v["start"], "\n    ", {a: {x: p(y) if isinstance(y, dict) else y for x, y in b.items()} for a, b in v.items() if a in ("with_new_facts", "answers")})
