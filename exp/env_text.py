"""The `claude` CLI adds about 1200 tokens of its own setup text to every call. Counts the summaries that copied it, and
recomputes the loss rates without the affected runs. Reads data/state_*.jsonl -> results/env_text.json."""
import glob, json, pathlib, re
import harness as H
from world import World
HERE = pathlib.Path(__file__).parent
PAT = re.compile(r"\.ccr|form-string|HTTPS_PROXY|proxy CA|disable TLS|agentmem_empty", re.I)


def loss(rows, seeds):
    """Share of older facts, present in the previous summary and still valid, that the next summary lacks; share held at K=32."""
    risk = lost = 0; end = []
    for s in seeds:
        w = World(s, 32); S = {r["K"]: r["summary"] for r in rows if r["seed"] == s}
        for k in range(2, 33):
            if k in S and k - 1 in S:
                for f in w.truth(k).values():
                    if f["seg"] < k and H.holds(S[k - 1], f["value"]):
                        risk += 1; lost += not H.holds(S[k], f["value"])
        if 32 in S:
            t = w.truth(32); end.append(sum(H.holds(S[32], f["value"]) for f in t.values()) / len(t))
    return dict(runs=len(seeds), loss_per_compaction=lost / max(1, risk), held_32=sum(end) / max(1, len(end)), n_32=len(end))


if __name__ == "__main__":
    out = {}
    for f in sorted(glob.glob(str(HERE / "data" / "state_*.jsonl"))):
        R = [json.loads(l) for l in open(f)]; name = pathlib.Path(f).stem[6:]
        hit = [r for r in R if PAT.search(r.get("summary") or "")]
        bad = sorted({r["seed"] for r in hit}); every = sorted({r["seed"] for r in R})
        out[name] = dict(summaries=sum(bool(r.get("summary")) for r in R), with_setup_text=len(hit), runs_affected=bad)
        if name.endswith("a1500") and bad:
            out[name].update(all_runs=loss(R, every), unaffected_runs=loss(R, [s for s in every if s not in bad]))
        print(name, out[name])
    (HERE / "results" / "env_text.json").write_text(json.dumps(out, indent=1))
