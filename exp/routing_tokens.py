"""Choice from an index of 128 files (Haiku): how often the model writes more than the answer, and how often it is right in each case.
Reads output tokens from the local call cache -> results/routing_tokens.json."""
import hashlib, json, pathlib, random
import harness as H, run_extra as X
from llm import CACHE
from world import World
M, N, SHORT = "claude-haiku-5-5", 128, 20   # a file name alone takes about 8 tokens


def get(sys_, prompt, effort):
    k = hashlib.sha256(json.dumps([M, sys_, prompt, effort, ""]).encode()).hexdigest()
    f = CACHE / k[:2] / f"{k}.json"
    return json.loads(f.read_text()) if f.exists() else None


out = {}
for rep in ("name", "quote"):
    for e in ("low", "medium", "high", "xhigh"):
        v = []
        for s in range(3):
            w = World(s, N); fn = [w.fname(j + 1) for j in range(N)]
            ann = [H.cut(H.tag(get(H.SYS_COMPACT, H.p_annot(w.segments[j], fn[j]), "low")["text"], "annotation"), 30).replace("\n", " ") for j in range(N)]
            idx = "\n".join(f"{f}: {a}" for f, a in zip(fn, ann))
            truth = w.truth(N); rng = random.Random(s); keys = sorted(truth); rng.shuffle(keys)
            for k in keys[:30]:
                r = get(H.SYS_AGENT, X.P_ROUTE.format(index=idx, q=H.question(k), reply=X.REPLY[rep]), e)
                if r and r["text"].strip():
                    v.append((r["out"], fn[truth[k]["seg"] - 1] in r["text"].strip().splitlines()[-1]))
        if len(v) < 90:
            continue
        lo, sh = [b for a, b in v if a > SHORT], [b for a, b in v if a <= SHORT]
        toks = sorted(a for a, _ in v)
        out[f"{rep}_{e}"] = dict(n=len(v), median_tokens=toks[len(v) // 2], n_long=len(lo), right_long=sum(lo), n_short=len(sh), right_short=sum(sh))
        print(rep, e, out[f"{rep}_{e}"])
(pathlib.Path(__file__).parent / "results" / "routing_tokens.json").write_text(json.dumps(out, indent=1))
