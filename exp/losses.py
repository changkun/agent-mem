"""How facts leave a summary. For every compaction, each fact that was in the previous summary (or is new in this
segment), is still valid, and is missing from the new summary is counted once:
  cut      the model wrote it, but after the character limit, so the harness removed it
  dropped  the model did not write it
Needs the call cache, because the state files hold only the text after the cut. Writes exp/results/losses.json.
"""
import hashlib, json, pathlib
import harness as H
from world import World

HERE = pathlib.Path(__file__).parent


SETTINGS = [("c", 600), ("c", 1500), ("c", 3000), ("a", 1500)]      # a = text over the limit goes back to the model


def cached(model, prompt, tag):
    k = hashlib.sha256(json.dumps([model, H.SYS_COMPACT, prompt, "low", tag]).encode()).hexdigest()
    f = HERE / ".cache" / k[:2] / f"{k}.json"
    d = json.loads(f.read_text()) if f.exists() else None
    return None if d is None or d.get("refusal") else d


def main():
    out = {}
    for model, seeds in (("claude-haiku-5-5", 30), ("claude-sonnet-5-6", 6), ("claude-opus-5-6", 4)):
        for rule, size in SETTINGS[:4 if "haiku" in model else 3]:
            b, t = H.Budget(size, over="ask" if rule == "a" else "cut"), dict(old_risk=0, new_risk=0, cut=0, dropped=0, new_cut=0, new_dropped=0, compactions=0, over=0, returned=0, bursts=[])
            for s in range(seeds):
                w, st = World(s, 32), ""
                for j in range(1, 33):
                    r = cached(model, H.p_sum(st, w.segments[j - 1], b), str(s))
                    if r is None:
                        break
                    raw = H.tag(r["text"], "summary")
                    t["compactions"] += 1; t["over"] += len(raw) > size
                    for i in range(3 if rule == "a" else 0):
                        if len(raw) <= size:
                            break
                        r = cached(model, H.p_shorten(raw, b), f"{s}-{i}")
                        if r is None:
                            break
                        t["returned"] += 1; raw = H.tag(r["text"], "summary")
                    new = b.cut(raw)
                    lost = 0
                    for f in w.truth(j).values():
                        fresh = f["seg"] == j
                        if not fresh and not H.holds(st, f["value"]):
                            continue
                        p = "new_" if fresh else ""
                        t["new_risk" if fresh else "old_risk"] += 1
                        if not H.holds(new, f["value"]):
                            t[p + ("cut" if H.holds(raw, f["value"]) else "dropped")] += 1; lost += 1
                    t["bursts"].append(lost); st = new
            if t["compactions"]:
                x = sorted(t.pop("bursts"), reverse=True)
                t["share_of_losses_in_worst_tenth"] = sum(x[:max(1, len(x) // 10)]) / max(1, sum(x)); t["share_lossless"] = sum(v == 0 for v in x) / len(x)
                out[f"{model} {rule}{size}"] = t
                print(model, rule, size, t)
    (HERE / "results" / "losses.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
