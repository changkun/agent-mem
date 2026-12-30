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

for m in (H, SO, OP):
    idle = F.load(f"idle_{m}.jsonl")
    if idle:
        a, b = (np.mean([r["in_state"] for r in idle if r["K"] == K]) for K in (4, 32))
        x = dict(rIdleStart=f2(a), rIdleEnd=f2(b), rIdleDrop=f"{100 * (a - b):.0f}", rIdleRate=f"{100 * (1 - (b / a) ** (1 / 28)):.1f}\\%", nIdle=str(len({r["seed"] for r in idle})))
        out.update({k + ("" if m == H else SHORT[m]): v for k, v in x.items()})

for m in (H, SO):
    c = F.load(f"cadence_{m}*.jsonl")
    for n, w in ((1, "One"), (2, "Two"), (4, "Four"), (8, "Eight"), (16, "Sixteen"), (32, "Thirtytwo")):
        x = [r for r in c if r["compactions"] == n]
        out[f"cad{SHORT[m]}{w}"] = ci(x, lambda r: r["in_state"])[1] if x else "--"
        out[f"cad{SHORT[m]}{w}n"] = str(len({r["seed"] for r in x}))

for m in (H, SO, OP):
    g = collections.defaultdict(list)
    for r in F.load(f"rot_{m}.jsonl"):
        g[r["filler"]].append(r)
    for w, k in zip(("Low", "Mid", "High"), sorted(g)):
        z = "" if m == H else SHORT[m]
        out[f"rRot{z}{w}"], out[f"rRot{z}{w}Tok"] = pct(np.mean([ok(r) for r in g[k]])), f"{np.mean([r['tokens_in'] for r in g[k]]) / 1000:.0f}"

for m in (H, SO, OP):
    for s, w in (("name", "Name"), ("quote", "Quote")):
        r = F.load(f"routing_{m}_{s}.jsonl")
        if not r:
            continue
        for n, z in ((4, "First"), (16, "Mid"), (128, "Last")):
            out[f"r{SHORT[m]}{w}{z}"] = f2(np.mean([x["idx_ok"] for x in r if x["n"] == n]))
            out[f"r{SHORT[m]}Grep{z}"] = f2(np.mean([x["grep_ok"] for x in r if x["n"] == n]))
        out[f"n{SHORT[m]}Route"] = str(len([x for x in r if x["n"] == 4]))
    if r:
        out[f"r{SHORT[m]}StaleLast"] = f2(np.mean([x["grep_stale"] for x in r if x["n"] == 128]))

L = R("losses.json")
t = L[f"{H} c1500"]
out.update(nCutNew=str(t["new_cut"]), nCutOld=str(t["cut"]), rCutNew=pct(t["new_cut"] / t["new_risk"]), rCutOld=pct(t["cut"] / t["old_risk"]))
gaps = [r for r in F.load(f"probe_{H}_c1500*.jsonl") if r["arm"] in ("IDX", "GREP") and not r["in_state"]]
none = [r for r in gaps if not r["trace"]]
assert all(r["answer"] == "UNKNOWN" for r in none)
out.update(nGaps=str(len(gaps)), nNoTool=str(len(none)))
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
if f"{SO} a1500" in L:
    t, c = L[f"{SO} a1500"], L[f"{SO} c1500"]
    lr = lambda t: f"{100 * (t['cut'] + t['dropped']) / t['old_risk']:.1f}\\%"
    out.update(sAskLossRate=lr(t), sCutLossRate=lr(c), sAskBurst=pct(t["share_of_losses_in_worst_tenth"]))
    a, c = F.summary_rows(SO, "a1500"), F.summary_rows(SO, "c1500")
    for K, w in ((12, "Twelve"), (16, "Sixteen"), (24, "Twentyfour"), (32, "Thirtytwo")):
        for z, rows in (("Ask", a), ("Cut", c)):
            x = [r for r in rows if r["K"] == K]
            if x:
                out[f"s{z}{w}"], out[f"s{z}{w}n"] = f2(np.mean([r["in_state"] for r in x])), str(len({r["seed"] for r in x}))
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

b2 = b + F.load(f"base_{H}_post.jsonl")
out["rBaseAll"] = pct(np.mean([r["ok"] for r in b2 if r["K"] == 24]))
p = [r for r in F.load(f"probe_{H}_c1500*.jsonl") if r["arm"] == "SUM" and r["in_state"] and r["K"] in (16, 32)]
out["readYoung"], out["readOld"] = pct(np.mean([ok(r) for r in p if r["k"] <= 3])), pct(np.mean([ok(r) for r in p if r["k"] >= 9]))
g = collections.defaultdict(list)
for r in p:
    g[r["seed"]].append(ok(r))
g = sorted(np.mean(v) for v in g.values())
out["readLowRun"], out["readHighRun"] = pct(g[0]), pct(g[-1])

Z, P = R("scaling.json"), json.loads((HERE / "pred" / "scaling.json").read_text())
for m in (H, SO, OP):
    out[f"c{SHORT[m]}"] = f"{P[m]['c1500']['least_squares']:.0f}"
    out[f"peak{SHORT[m]}"] = f"{P[m]['c1500']['mean_peak']:.0f}"
    for b, w in ((600, "Six"), (3000, "Three")):
        if f"{m} c{b}" in Z:
            z = Z[f"{m} c{b}"]
            out[f"cPred{SHORT[m]}{w}"] = f"{z['C_pred']:.0f}"; out[f"cObs{SHORT[m]}{w}"] = f"{z['C_obs']['least_squares']:.0f}"
            out[f"maxScale{SHORT[m]}{w}"] = f2(max(abs(v["obs"] - v["pred"]) for v in z["recall"].values()))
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

for m in (H, SO, OP):
    f = HERE / "results" / f"e2e_{m}.json"
    if f.exists():
        for a, x in json.loads(f.read_text()).items():
            k = f"{SHORT[m]}{a}"
            out[f"ee{k}Ok"], out[f"ee{k}Med"], out[f"ee{k}N"] = pct(x["steps_ok"]), f"{x['median_first']:g}", str(x["n_runs"])
            for n, w in (("theory", "T"), ("geom", "G"), ("const", "C")):
                y = x["models"][n]
                out[f"ee{k}{w}ll"], out[f"ee{k}{w}gap"], out[f"ee{k}{w}med"], out[f"ee{k}{w}ok"] = f2(y["logloss"]), f2(y["max_gap"]), str(y["median_first"]), pct(y["mean_pred"])
if (HERE / "results" / "diagnose.json").exists():
    for k, t in R("diagnose.json").items():
        m, arm = k.split()
        for (_, v), w in zip(t.items(), ("A", "B", "C")):
            for a in ("held_obs", "held_pred", "both_obs", "both_pred", "right_if_not_held"):
                if v[a] is not None:
                    out[f"dg{SHORT[m]}{arm}{a.title().replace('_', '')}{w}"] = f2(v[a])
for m, arm in ((H, "SUM"), (H, "IDX"), (H, "GREP"), (H, "FULL"), (SO, "SUM"), (SO, "GREP"), (OP, "SUM"), (OP, "GREP")):
    r = F.load(f"e2e_{m}_{arm}.jsonl")
    if r:
        seeds = sorted({x["seed"] for x in r})
        out[f"alive{SHORT[m]}{arm}"] = str(sum(all(x["ok"] for x in r if x["seed"] == s) for s in seeds))
        out[f"refus{SHORT[m]}{arm}"] = str(len({x["seed"] for x in r if x.get("refused")}))

# simulation
import csv
SIM = HERE.parent / "sim" / "results"
sim = json.loads((SIM / "summary.json").read_text())
ck = [c for e in sim.values() for c in e["checks"] if c["held"] is not None]
bad = [c for c in ck if not c["held"]]
v = sim["E9"]["variance_share"]["eps <= 0.002"]
out.update(simChecks=str(len(ck)), simHeld=str(len(ck) - len(bad)), simFailed=str(len(bad)), simFailedUse=str(sum(c["source"] == "use" for c in bad)), simDirect=str(sum(bool(c.get("direct")) and c["held"] for c in ck)),
           simVarHarness=pct(v["harness"]), simVarLoss=pct(v["loss"]))
kn = list(csv.DictReader(open(SIM / "e9_knobs.csv")))
for w, c in (("Free", "harness: 3 attempts, 90% checks"), ("One", "same, a check costs 1 step of tokens"), ("Four", "same, a check costs 4 steps of tokens")):
    x = sorted(float(r["factor"]) for r in kn if r["change"] == c)
    out[f"simGain{w}"] = f"{x[0]:.1f} to {x[-1]:.1f}"
for m in (H, SO, OP):
    P3 = json.loads((HERE / "pred" / f"{m}.json").read_text())["arms"]
    for a, x in P3.items():
        out[f"palive{SHORT[m]}{a}"] = pct(x["theory"]["survival"][-1])
f = HERE / "results" / f"e2e_{H}.json"
if f.exists():
    x = json.loads(f.read_text())["FULL"]
    for w, i in (("A", 0), ("B", 1), ("C", 2)):
        out[f"fullObs{w}"], out[f"fullPred{w}"] = f2(x["ok_by_third"][i]), f2(x["models"]["theory"]["ok_by_third"][i])
r = [x for x in F.load(f"routing_{H}_quote.jsonl") if x["style"] in ("plain", "salient")]
out["grepNamedFirst"], out["grepNamedLast"] = (pct(np.mean([x["grep_ok"] for x in r if x["n"] == n])) for n in (4, 128))
r = F.load(f"e2e_{H}_GREP.jsonl")
v = [(g == t, x["n_lookups"] > 0) for x in r for g, t, h in zip(x["got"], x["truth"], x["held"]) if not h]
out["grepMissing"], out["grepRecovered"] = str(len(v)), pct(np.mean([a for a, _ in v]))
v = [g == t for x in F.load(f"e2e_{H}_IDX.jsonl") for g, t, h in zip(x["got"], x["truth"], x["held"]) if not h]
out["idxMissing"], out["idxRecovered"] = str(len(v)), pct(np.mean(v))
a = R("assumptions.json"); z = a["Haiku"]; cells = [c for x in ("IDX", "GREP") for c in z[x]["cells"].values()]
out.update(asDisp=f"{z['dispersion']:.0f}", asDispSonnet=f"{a['Sonnet']['dispersion']:.0f}", asComp=str(z["compactions"]), asFail=str(z["fail"]), asUnnoticed=str(z["unnoticed"]), asBeta=pct(z["unnoticed"] / z["fail"]),
           asErr=f"{100 * max(abs(c['observed'] - c['predicted']) for c in cells):.0f}", asRateA=f"{100 * z['rate']['2-8']:.1f}\\%", asRateB=f"{100 * z['rate']['9-16']:.1f}\\%", asRateC=f"{100 * z['rate']['17-32']:.1f}\\%")
for x, n in (("IDX", "Idx"), ("GREP", "Grep")):
    out[f"asQ{n}"], out[f"asGaps"] = pct(z[x]["filled"] / z[x]["gaps"]), str(z[x]["gaps"])
    out[f"asObs{n}"], out[f"asPred{n}"] = pct(z[x]["cells"]["32"]["observed"]), pct(z[x]["cells"]["32"]["predicted"])
for x, n in (("SUM", "Sum"), ("IDX", "Idx"), ("GREP", "Grep"), ("FULL", "Full")):
    v = a["steps"][f"Haiku {x}"]; out[f"asProd{n}"], out[f"asSurv{n}"] = pct(v["product_8"]), pct(v["observed_8"])
out["fullPredFixed"] = f2(R("full_corrected.json")["corrected"][2])
ls = R("loss_stages.json"); z, zs, cm = ls["claude-haiku-5-5 a1500"], ls["claude-sonnet-5-6 c1500"], ls["compare"]
lost = z["draft"] + z["shorten"] + z["declined"] + z["cut"]
out.update(lsCalls=str(z["short_calls"]), lsCallsOk=str(z["short_calls_without_loss"]), lsDeclined=str(len(z["declined_runs"])), lsLost=str(lost), lsDraft=pct(z["draft"] / lost), lsDeclinedLost=str(z["declined"]),
           lsSonnetLost=str(zs["draft"] + zs["cut"]), lsSonnetCut=str(zs["cut"]), lsSonnetEvent=str(zs["events"][0][0]), lsSonnetEventSize=str(zs["events"][0][1]))
for K, w in (("24", "TwentyFour"), ("32", "ThirtyTwo")):
    out[f"lsAsk{w}"], out[f"lsCut{w}"] = f2(cm[K]["all"]["shorten"]), f2(cm[K]["all"]["delete"])
for n, w in (("no_declined", "NoDecl"), ("no_client", "NoClient")):
    out[f"lsAsk{w}"], out[f"lsCut{w}"] = f2(cm["32"][n]["shorten"]), f2(cm["32"][n]["delete"])
cf = R("check_facts.json"); rd = cf["read"]; nm = cf["read_by_name"]; bx = cf["bidx"]; ca = cf["cadence_answers"]
for k, v in cf["probe"].items():
    m, arm = k.split()
    for K, w in (("4", "Four"), ("8", "Eight"), ("16", "Sixteen"), ("32", "Thirtytwo")):
        if K in v:
            out[f"cf{m}{arm}{w}"] = pct(v[K][0])
rot = [v for v in cf["rot"].values() if v > 0]
out.update(cfReadFailed=str(rd["failed"]), cfReadUnknown=str(rd["unknown"]), cfReadWrong=str(rd["wrong"]), cfNameExact=pct(nm["exact setting name"][0] / nm["exact setting name"][1]), cfNameShort=pct(nm["setting name shortened"][0] / nm["setting name shortened"][1]),
           cfBidxMissing=str(bx["missing"]), cfBidxNoLookup=str(bx["no_lookup"]), cfBidxWrong=str(bx["wrong_without_lookup"]), cfCadSixteen=pct(ca["16"]), cfCadThirtytwo=pct(ca["32"]), cfCadSingle={4: "four"}[int(cf["cadence_single_lowest"])],
           cfSixHeld=pct(cf["c600_k8"]["held"]), cfSixOk=pct(cf["c600_k8"]["ok"]), cfRotRest=pct(sum(rot) / len(rot)))
et = R("env_text.json"); z = et["claude-haiku-5-5_a1500"]
out.update(envAsk=str(z["with_setup_text"]), envAskAll=str(z["summaries"]), envAskRuns=str(len(z["runs_affected"])), envAskHeld=f2(z["unaffected_runs"]["held_32"]),
           envAskLoss=f"{100 * z['unaffected_runs']['loss_per_compaction']:.1f}\\%", envOther=str(sum(v["with_setup_text"] for k, v in et.items() if k != "claude-haiku-5-5_a1500")),
           envOtherAll=str(sum(v["summaries"] for k, v in et.items() if k != "claude-haiku-5-5_a1500")))
from figures import effort_rows
rows = []
for m, seeds in ((H, range(5)), (SO, range(3))):
    for e in ("low", "medium", "high", "xhigh"):
        s = effort_rows(m, e, seeds)
        if not s:
            continue
        mm = m if e == "low" else f"{m}_{e}"
        p = [r for r in F.load(f"probe_{mm}_c1500*.jsonl") if r["seed"] in seeds]
        held = lambda K: [r["in_state"] for r in s if r["K"] == K]
        ans = lambda a, f=lambda r: True: [ok(r) for r in p if r["arm"] == a and r["K"] == 32 and f(r)]
        rt = F.load(f"routing_{m}_name.jsonl" if e == "low" else f"routing_{m}_{e}_name.jsonl")
        cell = lambda v, n=3: f2(np.mean(v)) if len(v) >= n else "--"
        k32 = len({r["seed"] for r in s if r["K"] == 32})
        rows.append(" & ".join(["Haiku 5.5" if m == H else "Sonnet 5.6", e, cell(held(16)), cell(held(32)), cell(ans("SUM", lambda r: r["in_state"])), cell(ans("SUM")), cell(ans("IDX")), cell(ans("GREP")),
                                cell([r["idx_ok"] for r in rt if r["n"] == 128]), f"{k32} of {len(seeds)}"]) + r" \\")
        z = SHORT[m] + e.title()
        out[f"ef{z}Held"], out[f"ef{z}HeldMid"] = cell(held(32)), cell(held(16))
        out[f"ef{z}Sum"], out[f"ef{z}Idx"], out[f"ef{z}Grep"], out[f"ef{z}Read"] = cell(ans("SUM")), cell(ans("IDX")), cell(ans("GREP")), cell(ans("SUM", lambda r: r["in_state"]))
        out[f"ef{z}Route"] = cell([r["idx_ok"] for r in rt if r["n"] == 128])
        rq = F.load(f"routing_{m}_quote.jsonl" if e == "low" else f"routing_{m}_{e}_quote.jsonl")
        out[f"ef{z}RouteQuote"] = cell([r["idx_ok"] for r in rq if r["n"] == 128])
out["effortRows"] = "\n".join(rows)
for e in ("low", "medium", "high", "xhigh"):
    rt = F.load(f"routing_{H}_name.jsonl" if e == "low" else f"routing_{H}_{e}_name.jsonl")
    out[f"efHaiku{e.title()}Route"] = f2(np.mean([r["idx_ok"] for r in rt if r["n"] == 128]))
# checks added after the adversarial review
rb = json.loads((HERE / "results" / "robustness.json").read_text())
KW = {"8": "Eight", "16": "Sixteen", "32": "Thirtytwo"}
for k, v in rb["accuracy"].items():
    m, b, a = k.split()
    for K, w in KW.items():
        if K in v:
            out[f"ba{m}{ {'c600': 'Six', 'c1500': 'Fifteen', 'c3000': 'Thirty', 'w200': 'Words'}[b]}{a}{w}"] = f2(v[K]["mean"])
LIM = {"c600": "600 characters", "c1500": "1500 characters", "c3000": "3000 characters", "w200": "200 words"}
tb = []
for m, b, arms in (("Haiku", "c600", ("SUM",)), ("Haiku", "c1500", ("SUM", "IDX", "GREP", "BIDX", "REBUILD")), ("Haiku", "c3000", ("SUM",)), ("Haiku", "w200", ("SUM", "IDX", "GREP", "BIDX", "REBUILD")),
                   ("Sonnet", "c1500", ("SUM", "IDX", "GREP", "BIDX", "REBUILD")), ("Sonnet", "w200", ("SUM", "IDX", "GREP", "BIDX", "REBUILD"))):
    for a in arms:
        v = rb["accuracy"][f"{m} {b} {a}"]
        cell2 = lambda K: f"{v[K]['mean']:.2f} ({v[K]['runs']})" if K in v else "--"
        tb.append(f"{m} & {LIM[b]} & \\harness{{{a.title()}}} & " + " & ".join(cell2(K) for K in KW) + r" \\")
out["budgetRows"] = "\n".join(tb)
for k, t in (("IDX1500-SUM3000", "Idx"), ("GREP1500-SUM3000", "Grep"), ("GREP-FULL", "GrepFull"), ("IDX-FULL", "IdxFull"), ("w200 IDX-SUM", "WordsIdx"), ("w200 GREP-SUM", "WordsGrep")):
    v = rb["paired"][k]
    out[f"bp{t}A"], out[f"bp{t}B"], out[f"bp{t}Ci"] = f2(v["a"]), f2(v["b"]), f"${v['ci'][0]:.2f}$ to ${v['ci'][1]:.2f}$"
for a in ("IDX", "GREP"):
    t_ = [r for r in F.load(f"probe_{H}_c1500*.jsonl") if r["arm"] == a and r["K"] == 32]
    out[f"tu{a.title()}"], out["tuAll"] = str(sum(len(r["trace"] or []) > 0 for r in t_)), str(len(t_))
L = rb["length"]
out["blIndex"], out["blHaikuWords"], out["blSonnetWords"], out["blOpusWords"] = (str(round(x, -2)) for x in (L["Haiku c1500"]["index"], L["Haiku w200"]["summary"], L["Sonnet w200"]["summary"], L["Opus w200"]["summary"]))
for k, v in rb["hazard"].items():
    m, a = k.split(); z = f"hz{m}{a.title()}"
    for w, x in zip(("A", "B", "C", "D"), v["quarters"]):
        out[z + w] = f2(x)
    out[z + "Rise"], out[z + "Ci"] = f"{v['rise']:+.2f}", f"${v['ci'][0]:.2f}$ to ${v['ci'][1]:.2f}$"
q = rb["losses"]["Haiku"]
out["blLost"], out["blBelow"], out["blBelowPct"], out["blMaxPeak"] = str(q["lost"]), str(q["below_earlier_peak"]), pct(q["below_earlier_peak"] / q["lost"]), str(q["max_peak"])
c = rb["choice"]
for m in ("Haiku", "Sonnet", "Opus"):
    out[f"ch{m}Names"] = pct(c[f"{m} name"]["names_setting"])
out["chGuess"], out["chWrong"] = str(c["Haiku name"]["wrong_first3_or_last"]), str(c["Haiku name"]["wrong"])
out["chOneName"], out["chOneQuote"], out["chOneAll"] = str(c["Haiku name"]["one_file"][0]), str(c["Haiku quote"]["one_file"][0]), str(c["Haiku quote"]["one_file"][1])
out["chRuleFirst"], out["chRuleLast"] = f2(c["rule"]["4"][0]), f2(c["rule"]["128"][0])
eff = json.loads((HERE / "results" / "effort.json").read_text())
# per-run comparisons for Haiku (5 runs with the same logs at every level)
EL = ("low", "medium", "high", "xhigh")
def run_means(e, arm, K):
    p = [r for r in F.load(f"probe_{H if e == 'low' else f'{H}_{e}'}_c1500*.jsonl") if r["seed"] < 5 and r["arm"] == arm and r["K"] == K]
    return [np.mean([ok(r) for r in p if r["seed"] == s]) for s in range(5)]
def run_held(e, K):
    r_ = [r for r in effort_rows(H, e, range(5)) if r["K"] == K]
    return [np.mean([r["in_state"] for r in r_ if r["seed"] == s]) for s in range(5)]
wins = lambda x, y: str(sum(a > b + 1e-9 for a, b in zip(x, y)))
out["ewHeldMid"] = wins(run_held("high", 16), run_held("low", 16))
for e in ("Medium", "High", "Xhigh"):
    out[f"ewHeld{e}"], out[f"ewSum{e}"] = wins(run_held(e.lower(), 32), run_held("low", 32)), wins(run_means(e.lower(), "SUM", 32), run_means("low", "SUM", 32))
for a in ("IDX", "GREP"):
    out[f"ewStore{a}"] = str(sum(int(wins(run_means(e, a, 32), run_means(e, "SUM", 32))) for e in EL))
out["ewAll"] = str(5 * len(EL))
for k, v in eff.items():
    m, e = k.rsplit("_", 1); z = SHORT[m] + e.title()
    out[f"ef{z}Over"], out[f"ef{z}Tok"] = f"{100 * v['over']:.0f}\\%", f"{v['out_mean'] / 1000:.1f}"
    out[f"ef{z}ByModel"], out[f"ef{z}ByHarness"], out[f"ef{z}Worst"] = str(v["by_model"]), str(v["by_harness"]), str(v["worst"][0][0])
rt = json.loads((HERE / "results" / "routing_tokens.json").read_text())
for e in ("low", "medium", "high", "xhigh"):
    v = rt[f"name_{e}"]
    out[f"er{e.title()}Long"], out[f"er{e.title()}Right"], out[f"er{e.title()}ShortRight"], out[f"er{e.title()}Short"] = str(v["n_long"]), str(v["right_long"]), str(v["right_short"]), str(v["n_short"])
out["erTokXhigh"], out["erTokQuote"], out["erAll"] = f"{rt['name_xhigh']['median_tokens']:.0f}", f"{rt['quote_low']['median_tokens']:.0f}", str(rt["name_low"]["n"])
ee = []
for m in (H, SO, OP):
    f = HERE / "results" / f"e2e_{m}.json"
    for a, x in (json.loads(f.read_text()).items() if f.exists() else ()):
        t = x["models"]["theory"]
        simple = min(x["models"][n]["logloss"] for n in (("const",) if a == "FULL" else ("geom", "const")))
        tag = SHORT[m] + a
        out["ok" + tag], out["pok" + tag] = pct(x["steps_ok"]), pct(t["mean_pred"])
        out["first" + tag], out["pfirst" + tag] = f"{x['median_first']:g}", str(t["median_first"])
        name = {"SUM": "Sum", "IDX": "Idx", "GREP": "Grep", "FULL": "Full"}[a]
        ee.append(f"{ {H: 'Haiku 5.5', SO: 'Sonnet 5.6', OP: 'Opus 5.6'}[m] } & \\harness{{{name}}} ({x['n_runs']}) & {pct(x['steps_ok'])} & {pct(t['mean_pred'])} & {x['median_first']:g} & {t['median_first']} & {f2(t['logloss'])} & {f2(simple)} \\\\")
out["eeRows"] = "\n".join(ee)
# longer runs, equal context, compactions without new facts (predictions 7 to 9)
lg, lc, lp = R("long.json"), R("long_checks.json"), json.loads((HERE / "pred" / f"long_{H}.json").read_text())["arms"]
rng = lambda v: f"${v['lo']:.2f}$ to ${v['hi']:.2f}$"
sg = lambda x: f"${x:+.2f}$"
full = lambda v: f"{v['mean']:.2f} ({v['lo']:.2f}--{v['hi']:.2f})"
WIN3 = ((1, 24), (25, 48), (49, 68)); rows = []
for a, n in (("SUM", "Sum"), ("SUMX", "Sumx"), ("IDX", "Idx"), ("GREP", "Grep")):
    v = lg["longer"][a]
    for i, w in enumerate("ABC"):
        out[f"lg{n}{w}"], out[f"lgp{n}{w}"] = f2(v["wrong"][i]["mean"]), f2(v["predicted"][i])
        out[f"lgHeld{n}{w}"] = f2(v["held"][i]["mean"])
        if a in ("IDX", "GREP"):
            out[f"lgFlat{n}{w}"] = f2(1 - np.mean(lp[f"{a} constant q"]["step"][WIN3[i][0] - 1:WIN3[i][1]])); out[f"lgFill{n}{w}"] = f2(v["right_if_not_held"][i]["mean"])
    ctx = f"{round(v['context'][2], -2):,}".replace(",", "\\,"); out[f"lgCtx{n}"] = ctx
    rows.append(f"\\harness{{{n}}} ({v['runs']}) & " + " & ".join(f"{full(x)} & {p:.2f}" for x, p in zip(v["wrong"], v["predicted"])) + f" & {ctx} \\\\")
out["lgRows"] = "\n".join(rows)
b = lg["longer"]["IDX and GREP"]
out.update(lgChange=f2(b["change"]["mean"]), lgChangeCi=rng(b["change"]), lgChangeHi=f"{b['change']['hi']:.3f}", lgFirst=f2(b["change_first"]["mean"]), lgFirstCi=rng(b["change_first"]), lgFirstRuns=str(b["change"]["runs"]), lgMid=f2(np.mean([lg["longer"][a]["wrong"][1]["mean"] for a in ("IDX", "GREP")])))
x = lg["longer"]["SUMX minus IDX"][2]; y = lc["growing"]["wrong_minus_GREP"][2]
out.update(lgXIdx=f2(-x["mean"]), lgXIdxCi=f"${-x['hi']:.2f}$ to ${-x['lo']:.2f}$", lgXGrep=f2(-y["mean"]), lgXGrepCi=f"${-y['hi']:.2f}$ to ${-y['lo']:.2f}$",
           lgXHeld=f2(lc["growing"]["held"]["68"]["mean"]), lgXHeldMid=f2(lc["growing"]["held"]["32"]["mean"]), lgXPer=str(lc["growing"]["characters_per_fact_8"]), lgFixPer=str(lc["fixed"]["characters_per_fact_8"]))
# repetition with new runs (prediction 10)
rp = R("repeat.json"); full4 = lambda v: f"${v['mean']:+.2f}$ (${v['lo']:+.2f}$ to ${v['hi']:+.2f}$)"
for k, n in (("new", "rp"), ("pooled", "rq")):
    v = rp[k]; c = v["change"]
    out.update({f"{n}Change": f2(c["mean"]), f"{n}ChangeCi": f"${min(c['lo'], c['t_lo']):.2f}$ to ${max(c['hi'], c['t_hi']):.2f}$", f"{n}ChangeHi": f"{max(c['hi'], c['t_hi']):.3f}", f"{n}First": f2(v["change_first"]["mean"]), f"{n}FirstCi": rng(v["change_first"]), f"{n}Runs": str(c["runs"])})
    for i, w in enumerate("ABC"):
        out[f"{n}{w}"] = f2(v["wrong"][i]["mean"])
        for a, z in (("IDX", "Idx"), ("GREP", "Grep")):
            out[f"{n}{z}{w}"] = f2(v[a]["wrong"][i]["mean"])
            for m, q_ in (("held", "Held"), ("right_if_held", "Read"), ("right_if_not_held", "Fill")):
                out[f"{n}{z}{q_}{w}"] = f2(v[a][m]["periods"][i]["mean"])
    for a, z in (("IDX", "Idx"), ("GREP", "Grep")):
        out[f"{n}{z}Change"], out[f"{n}{z}ChangeCi"] = f2(v[a]["change"]["mean"]), f"${min(v[a]['change']['lo'], v[a]['change']['t_lo']):.2f}$ to ${max(v[a]['change']['hi'], v[a]['change']['t_hi']):.2f}$"
    out[f"{n}LateA"], out[f"{n}LateB"] = (f2(x["mean"]) for x in v["halves"])
out["rpRows"] = "\n".join(f"\\harness{{{z}}} ({rp['new'][a]['wrong'][0]['runs']}, new) & " + " & ".join(f"{full(x)} & {p:.2f}" for x, p in zip(rp["new"][a]["wrong"], rp["predicted"][a])) + f" & {round(R('repeat_checks.json')['context'][a], -2):,}".replace(",", "\\,") + " \\\\" for a, z in (("IDX", "Idx"), ("GREP", "Grep")))
rc = R("repeat_checks.json"); ci = lambda v: f"${min(v['lo'], v.get('t_lo', v['lo'])):.2f}$ to ${max(v['hi'], v.get('t_hi', v['hi'])):.2f}$"
s_ = rc["slowdown"]["new"]; pr = rp["predicted"]; pm = lambda x, i: (pr["IDX" + x][i] + pr["GREP" + x][i]) / 2
out.update(rpSlowA=f2(s_["first"]["mean"]), rpSlowB=f2(s_["second"]["mean"]), rpSlowD=sg(s_["second_minus_first"]["mean"]), rpSlowCi=f"${s_['second_minus_first']['t_lo']:.3f}$ to ${s_['second_minus_first']['t_hi']:.3f}$", rpHeldPB=f2(json.loads((HERE / "pred" / f"long_{H}_520-556.json").read_text())["arms"]["IDX"]["held"][1]), rpHeldPC=f2(json.loads((HERE / "pred" / f"long_{H}_520-556.json").read_text())["arms"]["IDX"]["held"][2]),
           rpTheory=sg(pm("", 2) - pm("", 1)), rpFlat=sg(pm(" constant q", 2) - pm(" constant q", 1)),
           rpFillD=sg(rc["lookup_change"]["new"]["mean"]), rpFillCi=ci(rc["lookup_change"]["new"]))
for a, z in (("IDX", "Idx"), ("GREP", "Grep")):
    v, w = rc["parts"]["new"][a], rc["sumx_minus_store"][a]
    out.update({f"rp{z}PartAll": f2(v["all"]["mean"]), f"rp{z}PartHeld": f2(v["not_in_summary"]["mean"]), f"rp{z}PartFill": f2(v["success_if_not_in_summary"]["mean"]), f"rp{z}PartFillCi": ci(v["success_if_not_in_summary"]),
                f"rpX{z}": f2(-w["mean"]), f"rpX{z}Ci": f"${-w['hi']:.2f}$ to ${-w['lo']:.2f}$"})
A, SZ = lg["equal_context"]["accuracy"], lg["equal_context"]["summary"]; rows = []
for key, n, lim, note in (("SUM 1500", "Sum", "1500", "40"), ("SUM 3000", "Sum", "3000", "40"), ("SUM 7800", "Sum", "7800", "40"), ("SUM1 1500", "Sum", "1500", "1"), ("SUM1 3000", "Sum", "3000", "1"), ("SUM1 7800", "Sum", "7800", "1"),
                          ("GREP 1500", "Grep", "1500", "1"), ("GREP 3000", "Grep", "3000", "1"), ("GREP 7800", "Grep", "7800", "1"), ("IDX 1500", "Idx", "1500, index 6300", "1")):
    rows.append(f"\\harness{{{n}}} & {lim} & {note} & " + " & ".join(full(A[key][K]) for K in ("8", "16", "32")) + r" \\" + (r" \addlinespace" if key in ("SUM 7800", "SUM1 7800") else ""))
out["lgEqualRows"] = "\n".join(rows)
for key, n in (("IDX 1500 - SUM 7800", "IdxSum"), ("GREP 7800 - SUM 7800", "GrepSum"), ("GREP 3000 - SUM 3000", "GrepSumThree"), ("SUM1 - SUM 1500", "OneA"), ("SUM1 - SUM 3000", "OneB"), ("SUM1 - SUM 7800", "OneC")):
    v = lg["equal_context"]["paired"][key]
    out[f"le{n}"], out[f"le{n}Ci"], out[f"le{n}A"], out[f"le{n}B"] = f2(abs(v["mean"])) if n[:3] != "One" else sg(v["mean"]), rng(v), f2(v["a"]), f2(v["b"])
z = lc["setup"]["without_affected_at_32"]; fx = lc["fixed"]
out.update(leClean=f2(z["mean"]), leCleanCi=rng(z), leSetupRuns=str(len(lc["setup"]["summaries_with_setup_text"])), leSetupSums=str(sum(lc["setup"]["summaries_with_setup_text"].values())), leHeldThree=f2(SZ["c3000"]["held"]["mean"]), leHeldFixed=f2(SZ["c7800"]["held"]["mean"]),
           leHeldFixedMid=f2(fx["held"]["16"]["mean"]), leLow=str(sum(x < 0.5 for x in fx["per_run_32"])), leLarge=str(fx["large"]), leLargeShare=pct(fx["large_share"]), leLargeCut=str(fx["large_by"][0]), leLargeModel=str(fx["large_by"][1]))
q, qc = lg["quiet"], lc["quiet"]; rows = []
for f0, w in (("4", "Four"), ("8", "Eight"), ("16", "Sixteen"), ("32", "Thirtytwo")):
    v = q[f0]; pr = v["per_run"]
    out[f"lq{w}"], out[f"lq{w}Ci"] = f2(v["survival"]["mean"]), rng(v["survival"])
    rows.append(f"{f0} & {len(pr)} & {np.mean([a for a, _ in v['start']]):.0f} of {np.mean([b for _, b in v['start']]):.0f} & {full(v['survival'])} & {sum(x == 1 for x in pr)} & {sum(x < 0.5 for x in pr)} & {full(v['answers']['0'])} & {full(v['answers']['28'])} \\\\")
out["lqRows"] = "\n".join(rows)
v = q["4"]["with_new_facts"]; out.update(lqFourWithout=f2(v["without"]["mean"]), lqFourWith=f2(v["with_new"]["mean"]), lqFourDiff=f2(v["difference"]["mean"]), lqFourDiffCi=rng(v["difference"]))
v = q["16"]["with_new_facts"]; z = qc["all"]
out["lqThirtytwoPct"] = pct(q["32"]["survival"]["mean"])
out.update(lqWithout=f2(v["without"]["mean"]), lqWith=f2(v["with_new"]["mean"]), lqDiff=f2(v["difference"]["mean"]), lqDiffCi=rng(v["difference"]), lqAnsA=f2(q["32"]["answers"]["0"]["mean"]), lqAnsB=f2(q["32"]["answers"]["28"]["mean"]),
           lqComp=str(z["compactions"]), lqNoLoss=str(z["no_loss"]), lqLarge=str(z["large"]), lqLargeShare=pct(z["large_share"]), lqLost=str(z["left_out"] + z["deleted"]), lqModel=str(z["left_out"]), lqCut=str(z["deleted"]),
           lqKeepAll=str(sum(x == 1 for x in q["32"]["per_run"])), lqLoseMost=str(sum(x < 0.3 for x in q["32"]["per_run"])))
if (HERE / "results" / "spend.json").exists():
    s = R("spend.json"); out["usd"] = f"{s['usd']:.0f}"; out["calls"] = f"{s['calls']:,}".replace(",", "\\,")

txt = "% generated by exp/make_numbers.py, do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
assert all(k.isalpha() for k in out), [k for k in out if not k.isalpha()]
(HERE.parent / "paper" / "numbers.tex").write_text(txt)
print(len(out), "macros")
