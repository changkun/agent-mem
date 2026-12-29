"""Numbers for statements in the Claude section that were corrected after a check against the raw data. Writes results/check_facts.json."""
import json, pathlib, re
from collections import Counter, defaultdict
import numpy as np
import fit as F, harness as H
from world import World
HERE = pathlib.Path(__file__).parent
M = dict(Haiku="claude-haiku-5-5", Sonnet="claude-sonnet-5-6", Opus="claude-opus-5-6")
ok = lambda R: float(np.mean([r["grade"] == "ok" for r in R])) if R else None
o = {}

# 1. styles of the recorded values
st = Counter(f["style"] for s in range(10) for f in [x for h in World(s, 32).hist.values() for x in h]); n = sum(st.values())
o["styles"] = {k: v / n for k, v in st.items()}

# 2. shares of correct answers by checkpoint
o["probe"] = {}
for m, mm in M.items():
    P = [r for r in F.load(f"probe_{mm}_c1500*.jsonl")]
    for arm in ("FULL", "SUM", "IDX", "GREP", "BIDX", "REBUILD"):
        o["probe"][f"{m} {arm}"] = {K: (round(ok([r for r in P if r["arm"] == arm and r["K"] == K]), 3), len({r["seed"] for r in P if r["arm"] == arm and r["K"] == K})) for K in (1, 2, 4, 8, 16, 32) if any(r["arm"] == arm and r["K"] == K for r in P)}

# 3. reading: failures although the value is in the summary, and the form of the setting name before the value
P = [r for r in F.load("probe_claude-haiku-5-5_c1500*.jsonl") if r["arm"] == "SUM" and r["in_state"]]
S = {(x["seed"], x["K"]): x["summary"] for x in F.load("state_claude-haiku-5-5_c1500*.jsonl") if x.get("summary")}
bad = [r for r in P if r["grade"] != "ok"]; o["read"] = dict(n=len(P), failed=len(bad), unknown=sum(r["grade"] == "miss" for r in bad), wrong=sum(r["grade"] == "wrong" for r in bad), stale=sum(r["grade"] == "stale" for r in bad))
g = defaultdict(list)
for r in P:
    s = S[r["seed"], r["K"]]; v = re.search(rf"(?<!\d){r['truth']}(?!\d)", s).start(); before = s[max(0, v - 40):v]
    full = re.search(rf"{r['attr']}\W{{0,4}}$", before) is not None
    g["service incomplete" if r["svc"] not in s else "exact setting name" if full else "setting name shortened"].append(r["grade"] == "ok")
o["read_by_name"] = {k: (sum(v), len(v)) for k, v in g.items()}

# 4. complete log in the context
R = F.load("rot_claude-haiku-5-5.jsonl"); top = max(r["filler"] for r in R)
o["rot"] = {s: ok([r for r in R if r["filler"] == top and r["seed"] == s]) for s in sorted({r["seed"] for r in R})}

# 5. number of compactions for the same information: correct answers and facts held, by run
R = F.load("cadence_claude-haiku-5-5.jsonl"); Cs = sorted({r["compactions"] for r in R}); seeds = sorted({r["seed"] for r in R})
o["cadence_answers"] = {c: ok([r for r in R if r["compactions"] == c]) for c in Cs}
o["cadence_lower_32_than_16"] = sum(ok([r for r in R if r["compactions"] == 32 and r["seed"] == s]) < ok([r for r in R if r["compactions"] == 16 and r["seed"] == s]) for s in seeds)
hl = {(s, c): np.mean([r["in_state"] for r in R if r["seed"] == s and r["compactions"] == c]) for s in seeds for c in Cs}
o["cadence_single_lowest"] = sum(hl[s, 1] < min(hl[s, c] for c in Cs if c > 1) for s in seeds); o["cadence_runs"] = len(seeds)

# 6. compactions without new facts
R = F.load("idle_claude-haiku-5-5.jsonl"); hi = max(r["K"] for r in R)
o["idle_held"] = {s: float(np.mean([r["in_state"] for r in R if r["K"] == hi and r["seed"] == s])) for s in sorted({r["seed"] for r in R})}

# 7. notes with pointers (BIDX)
P = [r for r in F.load("probe_claude-haiku-5-5_c1500*.jsonl") if r["arm"] == "BIDX" and not r["in_state"]]
no = [r for r in P if not r["trace"]]; o["bidx"] = dict(missing=len(P), no_lookup=len(no), wrong_without_lookup=sum(r["grade"] in ("wrong", "stale") for r in no))
N = {(x["seed"], x["K"]): x["note"] for x in F.load("state_claude-haiku-5-5_c1500*.jsonl") if x.get("note")}
o["bidx"]["files_named"] = sorted(len(set(re.findall(r"seg_\d+", N[s, 32]))) for s in range(10) if (s, 32) in N)

# 8. 600 characters, 8 compactions
P = [r for r in F.load("probe_claude-haiku-5-5_c600.jsonl") if r["arm"] == "SUM" and r["K"] == 8]
o["c600_k8"] = dict(held=float(np.mean([r["in_state"] for r in P])), ok=ok(P), by_run={s: (round(float(np.mean([r["in_state"] for r in P if r["seed"] == s])), 2), ok([r for r in P if r["seed"] == s])) for s in sorted({r["seed"] for r in P})})

# 9. two values at once, all ten runs
B = [r for f in ("base_claude-haiku-5-5.jsonl", "base_claude-haiku-5-5_post.jsonl") for r in F.load(f)]; o["base_fields"] = list(B[0])

# 10. wrong steps of Sonnet and Opus in complete runs
for m in ("sonnet-5-6_SUM", "sonnet-5-6_GREP", "opus-5-6_SUM", "opus-5-6_GREP"):
    E = F.load(f"e2e_claude-{m}.jsonl"); c = Counter(); ex = []
    for r in E:
        if r["ok"]:
            continue
        if "held" not in r:
            kind = "refused or no answer"
        else:
            bad = [i for i in range(len(r["truth"])) if r["got"][i] != r["truth"][i]]
            kind = "held" if bad and all(r["held"][i] for i in bad) else "missing" if bad else "other"
        c[kind] += 1; ex.append((r["seed"], r["t"], r.get("got"), r.get("truth"), r.get("held"), r.get("n_lookups"), r.get("detected"), r.get("inherited")))
    o[f"wrong {m}"] = dict(c); print(m, dict(c), len(E), {len([1 for r in E if r['seed'] == s]) for s in {r['seed'] for r in E}}); [print("   ", e) for e in ex[:24]]
for k, v in o.items():
    print(k, v)
(HERE / "results" / "check_facts.json").write_text(json.dumps(o, indent=1, default=float))
