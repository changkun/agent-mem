"""At which stage facts are lost, for summaries of 1500 characters (no model calls, needs the call cache).
  draft     missing in the first draft of the model
  shorten   removed by a request to shorten the text (rule a1500 only)
  declined  removed because the model declined to write a summary and the harness stored that reply as the summary
  cut       deleted by the harness at the character limit
Also compares the two rules at several numbers of compactions with and without the runs that contain such a reply.
Writes results/loss_stages.json."""
import json, pathlib, re
import numpy as np
import fit as F, harness as H
from losses import cached
from world import World
HERE = pathlib.Path(__file__).parent
DECLINE = re.compile(r"I can.t (?:re)?produce|I cannot|I'm not going to|I'm unable")
out = {}
for model, seeds in (("claude-haiku-5-5", 10), ("claude-sonnet-5-6", 3)):
    for rule in ("c", "a"):
        b = H.Budget(1500, over="ask" if rule == "a" else "cut")
        t = dict(draft=0, shorten=0, declined=0, cut=0, compactions=0, short_calls=0, short_calls_without_loss=0, declined_runs=[], events=[], cut_by_run={})
        for s in range(seeds):
            w, st = World(s, 32), ""
            for j in range(1, 33):
                r = cached(model, H.p_sum(st, w.segments[j - 1], b), str(s))
                if r is None:
                    break
                raw = H.tag(r["text"], "summary"); t["compactions"] += 1
                risk = [f["value"] for f in w.truth(j).values() if f["seg"] == j or H.holds(st, f["value"])]
                have = {v for v in risk if H.holds(raw, v)}; first = len(risk) - len(have); t["draft"] += first; size = len(raw)
                for i in range(3 if rule == "a" else 0):
                    if len(raw) <= 1500:
                        break
                    r = cached(model, H.p_shorten(raw, b), f"{s}-{i}")
                    if r is None:
                        break
                    raw = H.tag(r["text"], "summary"); left = {v for v in have if H.holds(raw, v)}
                    t["short_calls"] += 1; t["short_calls_without_loss"] += left == have
                    dec = bool(DECLINE.search(raw)); t["declined" if dec else "shorten"] += len(have) - len(left)
                    if dec:
                        t["declined_runs"].append((s, j, len(have) - len(left)))
                    have = left
                st = b.cut(raw); left = {v for v in have if H.holds(st, v)}; c = len(have) - len(left)
                t["cut"] += c; t["cut_by_run"][s] = t["cut_by_run"].get(s, 0) + c
                t["events"].append((first, size, s, j))
        t["events"] = sorted(t["events"], reverse=True)[:6]       # facts missing in the draft, characters of the draft, run, compaction
        out[f"{model} {rule}1500"] = t; print(model, rule, t)

S = {r: {(x["seed"], x["K"]): x["summary"] for x in F.load(f"state_claude-haiku-5-5_{r}1500*.jsonl") if x.get("summary") is not None} for r in "ac"}
held = lambda r, s, K: np.mean([H.holds(S[r][s, K], f["value"]) for f in World(s, 32).truth(K).values()])
bad = {s for s, _, _ in out["claude-haiku-5-5 a1500"]["declined_runs"]}; client = set(json.load(open(HERE / "results" / "env_text.json"))["claude-haiku-5-5_a1500"]["runs_affected"])
out["compare"] = {}
for K in (12, 16, 20, 24, 28, 32):
    a, c = (np.array([held(r, s, K) for s in range(10)]) for r in "ac"); d = a - c; o = {}
    for n, ex in (("all", set()), ("no_declined", bad), ("no_client", client), ("neither", bad | client)):
        i = [s for s in range(10) if s not in ex]; o[n] = dict(runs=len(i), shorten=a[i].mean(), delete=c[i].mean(), se=(d[i].std(ddof=1) / len(i) ** .5))
    out["compare"][K] = o; print(K, {n: {k: round(float(x), 2) for k, x in v.items()} for n, v in o.items()})
(HERE / "results" / "loss_stages.json").write_text(json.dumps(out, indent=1, default=float))
