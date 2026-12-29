"""Write paper/numbers.tex: every Claude number in the paper as a macro, computed from exp/data and exp/results."""
import collections, json, math, pathlib
import numpy as np
import fit as F
from figures import cluster_ci

HERE = pathlib.Path(__file__).parent
R = lambda n: json.loads((HERE / "results" / n).read_text())
H, SO, OP = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
SHORT = {H: "Haiku", SO: "Sonnet", OP: "Opus"}
out = {}
ok = lambda r: r["grade"] == "ok"
pct = lambda x: f"{100 * x:.0f}\\%"
f2 = lambda x: f"{x:.2f}"


def ci(rows, f, fmt=f2):
    e, lo, hi = cluster_ci(rows, f)
    return fmt(e), f"{fmt(e)} ({fmt(lo)}--{fmt(hi)})"


for m in (H, SO, OP):
    p = F.load(f"probe_{m}_c1500*.jsonl")
    out[f"n{SHORT[m]}Seeds"] = str(len({r["seed"] for r in p}))
    for a in ("SUM", "IDX", "GREP", "BIDX", "REBUILD", "FULL"):
        x = [r for r in p if r["arm"] == a and r["K"] == 32]
        out[f"r{SHORT[m]}{a}"], out[f"r{SHORT[m]}{a}ci"] = ci(x, ok) if x else ("--", "--")
        if x:
            out[f"r{SHORT[m]}{a}"] = pct(sum(map(ok, x)) / len(x))
    s = F.summary_rows(m, "c1500")
    for K in (8, 16, 24):
        x = [r for r in s if r["K"] == K]
        out[f"hold{SHORT[m]}{dict([(8, 'Eight'), (16, 'Sixteen'), (24, 'Twentyfour')])[K]}"] = ci(x, lambda r: r["in_state"])[1]

idle = F.load(f"idle_{H}.jsonl")
a, b = (np.mean([r["in_state"] for r in idle if r["K"] == K]) for K in (4, 32))
out.update(rIdleStart=f2(a), rIdleEnd=f2(b), rIdleDrop=f"{100 * (a - b):.0f}", rIdleRate=f"{100 * (1 - (b / a) ** (1 / 28)):.1f}\\%")

for m in (H, SO):
    c = F.load(f"cadence_{m}*.jsonl")
    for n, w in ((1, "One"), (2, "Two"), (4, "Four"), (8, "Eight"), (16, "Sixteen"), (32, "Thirtytwo")):
        x = [r for r in c if r["compactions"] == n]
        out[f"cad{SHORT[m]}{w}"] = ci(x, lambda r: r["in_state"])[1] if x else "--"
        out[f"cad{SHORT[m]}{w}n"] = str(len({r["seed"] for r in x}))

rot = F.load(f"rot_{H}.jsonl")
g = collections.defaultdict(list)
for r in rot:
    g[r["filler"]].append(r)
k = sorted(g)
tok = lambda rows: f"{np.mean([r['tokens_in'] for r in rows]) / 1000:.0f}"
out.update(rRotLow=pct(np.mean([ok(r) for r in g[k[0]]])), rRotLowTok=tok(g[k[0]]), rRotMid=pct(np.mean([ok(r) for r in g[k[1]]])), rRotMidTok=tok(g[k[1]]),
           rRotHigh=pct(np.mean([ok(r) for r in g[k[2]]])), rRotHighTok=tok(g[k[2]]))

for m in (H, SO):
    for s, w in (("name", "Name"), ("quote", "Quote")):
        r = F.load(f"routing_{m}_{s}.jsonl")
        for n, z in ((4, "First"), (16, "Mid"), (128, "Last")):
            out[f"r{SHORT[m]}{w}{z}"] = f2(np.mean([x["idx_ok"] for x in r if x["n"] == n]))
            out[f"r{SHORT[m]}Grep{z}"] = f2(np.mean([x["grep_ok"] for x in r if x["n"] == n]))
        out[f"n{SHORT[m]}Route"] = str(len([x for x in r if x["n"] == 4]))
    out[f"r{SHORT[m]}StaleLast"] = f2(np.mean([x["grep_stale"] for x in r if x["n"] == 128]))

L = R("losses.json")
for m in (H, SO, OP):
    t = L[f"{m} c1500"]
    cut, drop = t["cut"] + t["new_cut"], t["dropped"] + t["new_dropped"]
    out[f"r{SHORT[m]}CutShare"] = pct(cut / max(1, cut + drop)); out[f"n{SHORT[m]}Lost"] = str(cut + drop)
    out[f"r{SHORT[m]}Over"] = pct(t["over"] / t["compactions"]); out[f"r{SHORT[m]}Burst"] = pct(t["share_of_losses_in_worst_tenth"])
    out[f"r{SHORT[m]}Lossless"] = pct(t["share_lossless"]); out[f"r{SHORT[m]}LossRate"] = f"{100 * (t['cut'] + t['dropped']) / t['old_risk']:.1f}\\%"
    out[f"r{SHORT[m]}NewLossRate"] = f"{100 * (t['new_cut'] + t['new_dropped']) / t['new_risk']:.1f}\\%"
if f"{H} a1500" in L:
    t = L[f"{H} a1500"]
    out["rAskBurst"] = pct(t["share_of_losses_in_worst_tenth"])
    out["rAskLossRate"] = f"{100 * (t['cut'] + t['dropped']) / t['old_risk']:.1f}\\%"
a, c = F.summary_rows(H, "a1500"), F.summary_rows(H, "c1500")
for w, K in (("Twelve", 12), ("Sixteen", 16), ("Thirtytwo", 32)):
    for z, rows in (("Ask", a), ("Cut", c)):
        x = [r for r in rows if r["K"] == K]
        if x:
            out[f"r{z}{w}"] = ci(x, lambda r: r["in_state"])[0]
pa = [r for r in F.load(f"probe_{H}_a1500*.jsonl") if r["arm"] == "SUM" and r["K"] == 32]
if pa:
    out["rAskAnswer"], out["rAskAnswerci"] = ci(pa, ok)
    out["nAskSeeds"] = str(len({r["seed"] for r in pa}))

# reading a value that is in the summary; and with a shortened service name
for m in (H, SO, OP):
    S = {(x["seed"], x["K"]): x["summary"] for x in F.load(f"state_{m}_c1500*.jsonl") if x.get("summary")}
    p = [r for r in F.load(f"probe_{m}_c1500*.jsonl") if r["arm"] == "SUM" and r["in_state"]]
    for K, w in ((1, "First"), (16, "Mid"), (32, "Last")):
        x = [r for r in p if r["K"] == K]
        out[f"read{SHORT[m]}{w}"] = pct(np.mean([ok(r) for r in x]))
    un = [r for r in p if r["svc"] not in S[r["seed"], r["K"]]]
    out[f"n{SHORT[m]}Unnamed"] = str(len(un)); out[f"n{SHORT[m]}UnnamedOk"] = str(sum(map(ok, un)))
for m in (H, SO, OP):
    p = [r for r in F.load(f"probe_{m}_c600*.jsonl") if r["arm"] == "SUM" and r["K"] == 16]
    if p:
        out[f"tight{SHORT[m]}Held"], out[f"tight{SHORT[m]}Ok"] = pct(np.mean([r["in_state"] for r in p])), pct(np.mean([ok(r) for r in p]))
b = F.load(f"base_{H}.jsonl")
out["rBaseEarly"] = pct(np.mean([r["ok"] for r in b if r["K"] <= 12])); out["rBaseLate"] = pct(np.mean([r["ok"] for r in b if r["K"] == 24]))

Z, P = R("scaling.json"), json.loads((HERE / "pred" / "scaling.json").read_text())
for m in (H, SO, OP):
    out[f"c{SHORT[m]}"] = f"{P[m]['c1500']['least_squares']:.0f}"
    out[f"peak{SHORT[m]}"] = f"{P[m]['c1500']['mean_peak']:.0f}"
    for b, w in ((600, "Six"), (3000, "Three")):
        if f"{m} c{b}" in Z:
            z = Z[f"{m} c{b}"]
            out[f"cPred{SHORT[m]}{w}"] = f"{z['C_pred']:.0f}"; out[f"cObs{SHORT[m]}{w}"] = f"{z['C_obs']['least_squares']:.0f}"
            out[f"errScale{SHORT[m]}{w}"] = f2(np.mean([abs(v["obs"] - v["pred"]) for v in z["recall"].values()]))

ref = tot = 0
for m in (SO, OP):
    for tag in ("c1500", "c600"):
        last = {}
        for x in F.load(f"state_{m}_{tag}*.jsonl"):
            last[x["seed"]] = max(last.get(x["seed"], 0), x["K"] if x.get("summary") else 0)
        tot += len(last); ref += sum(v < 32 for v in last.values())
out["refusedChains"], out["refusedTotal"] = str(ref), str(tot)

D = R("ladder.json")
rows = []
for name in D[H]["models"]:
    lab = name.split(" ", 1)
    rows.append(f"{lab[0]} & {lab[1].replace('^', chr(94)).replace('r^k', '$r^k$').replace('r^(k-1)', '$r^{k-1}$')} & " + " & ".join(f"{D[m]['models'][name]['loso']:.3f}" for m in (H, SO, OP)) + r" \\")
rows.append(r"\midrule constant & no predictor & " + " & ".join(f"{D[m]['null']:.3f}" for m in (H, SO, OP)) + r" \\")
rows.append("reference & share held is known per run & " + " & ".join(f"{D[m]['oracle']:.3f}" for m in (H, SO, OP)) + r" \\")
for m in (H, SO):
    out[f"ladder{SHORT[m]}Null"], out[f"ladder{SHORT[m]}Oracle"] = f"{D[m]['null']:.3f}", f"{D[m]['oracle']:.3f}"
v = {n[:2]: x["loso"] for n, x in D[H]["models"].items()}
out["ladderHaikuGeom"], out["ladderHaikuBest"] = f"{v['M0']:.3f}", f"{v['M8']:.3f}"
out["ladderShare"] = pct((D[H]["null"] - v["M8"]) / (D[H]["null"] - D[H]["oracle"]))
out["ladderRows"] = "\n".join(rows)

for m in (H, SO):
    f = HERE / "results" / f"e2e_{m}.json"
    if f.exists():
        for a, x in json.loads(f.read_text()).items():
            k = f"{SHORT[m]}{a}"
            out[f"ee{k}Ok"], out[f"ee{k}Med"], out[f"ee{k}N"] = pct(x["steps_ok"]), f"{x['median_first']:.0f}", str(x["n_runs"])
            for n, w in (("theory", "T"), ("geom", "G"), ("const", "C")):
                y = x["models"][n]
                out[f"ee{k}{w}ll"], out[f"ee{k}{w}gap"], out[f"ee{k}{w}med"], out[f"ee{k}{w}ok"] = f2(y["logloss"]), f2(y["max_gap"]), str(y["median_first"]), pct(y["mean_pred"])
if (HERE / "results" / "spend.json").exists():
    s = R("spend.json"); out["usd"] = f"{s['usd']:.0f}"; out["calls"] = f"{s['calls']:,}".replace(",", "\\,")

txt = "% generated by exp/make_numbers.py, do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
assert all(k.isalpha() for k in out), [k for k in out if not k.isalpha()]
(HERE.parent / "paper" / "numbers.tex").write_text(txt)
print(len(out), "macros")
