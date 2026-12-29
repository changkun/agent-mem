"""Parse and grade all batch answers of the probe files again from the cached replies (no model calls) and rewrite rows that changed."""
import glob, hashlib, json, pathlib, random
import harness as H
from llm import CACHE
from world import World
HERE = pathlib.Path(__file__).parent


def reply(model, prompt, effort):
    k = hashlib.sha256(json.dumps([model, H.SYS_AGENT, prompt, effort, ""]).encode()).hexdigest()
    f = CACHE / k[:2] / f"{k}.json"
    return json.loads(f.read_text()) if f.exists() else None


total = missing = changed = 0
for f in sorted(glob.glob(str(HERE / "data" / "probe_*.jsonl"))):
    stem = pathlib.Path(f).stem[6:]
    effort = next((e for e in ("medium", "xhigh", "high") if f"_{e}_" in stem), "low")
    rows = [json.loads(l) for l in open(f)]
    states = [json.loads(l) for l in open(f.replace("probe_", "state_"))]
    S = {(s["seed"], s["K"], "SUM"): s["summary"] for s in states if s.get("summary")}
    S.update({(s["seed"], s["K"], "REBUILD"): s["rebuild"] for s in states if "rebuild" in s})
    n = 0
    for seed, K, arm in sorted({(r["seed"], r["K"], r["arm"]) for r in rows if r["arm"] in ("FULL", "SUM", "REBUILD")}):
        w = World(seed, 32); truth = w.truth(K); keys = sorted(truth); random.Random(f"{seed}-{K}").shuffle(keys)
        mine = {(r["svc"], r["attr"]): r for r in rows if (r["seed"], r["K"], r["arm"]) == (seed, K, arm)}
        ks = keys[:len(mine)]
        text = "\n".join(w.segments[:K]) if arm == "FULL" else S.get((seed, K, arm))
        d = text and reply(rows[0]["model"], H.p_batch(text, ks, "transcript" if arm == "FULL" else "memory"), effort)
        if not d or d.get("refusal"):
            missing += 1; continue
        for k, a in zip(ks, H.parse_batch(d["text"], len(ks))):
            total += 1; r = mine[k]; g = H.grade(a, truth[k])
            if g != r["grade"]:
                n += 1; print(stem, arm, "run", seed, "K", K, r["answer"], "->", a, r["grade"], "->", g) if n <= 3 else None
            r["answer"], r["grade"] = a[:60], g
    changed += n
    if n:
        pathlib.Path(f).write_text("".join(json.dumps(r) + "\n" for r in rows)); print(stem, "rows with a new grade:", n)
print(f"checked {total} answers, no cached reply for {missing} batches, grade changed for {changed}")
