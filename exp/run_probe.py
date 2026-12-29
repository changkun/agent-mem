"""Probe experiment: build one compaction chain per seed, probe recall at checkpoints.

Usage: python run_probe.py --model M --seeds 0-9 --budget 1500 --arms FULL,SUM,...
Writes exp/data/probe_<model>_<budget>.jsonl (one row per probed fact) and
exp/data/state_<model>_<budget>.jsonl (every summary, note and annotation).
"""
import argparse, asyncio, json, pathlib, random, re
from llm import LLM, Refused
from world import World
import harness as H

OUT = pathlib.Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
CKPT = [1, 2, 4, 8, 16, 32]


async def chain(llm, model, seed, words, arms, kmax, n_batch, n_tool, effort):
    w = World(seed, kmax)
    segs, fn = w.segments, [w.fname(j) for j in range(1, kmax + 1)]
    ck = [k for k in CKPT if k <= kmax]
    rows, states = [], []

    async def recursive(kind):
        s, hist = "", []
        for j in range(kmax):
            if kind == "SUM":
                p = H.p_sum(s, segs[j], words)
            else:
                p = H.p_bidx(s, segs[j], fn[j], words)
            try:
                r = await llm(model, H.SYS_COMPACT, p, effort, tag=f"{seed}")
            except Refused:               # the chain ends here; later checkpoints do not exist
                print(f"refused: {model} seed {seed} {kind} compaction {j + 1}")
                return hist + [None] * (kmax - j)
            raw = H.tag(r["text"], "summary")
            for i in range(3 if words.over == "ask" else 0):      # return it to the model instead of cutting it
                if len(raw) <= words.size:
                    break
                r = await llm(model, H.SYS_COMPACT, H.p_shorten(raw, words), effort, tag=f"{seed}-{i}")
                raw = H.tag(r["text"], "summary")
            s = words.cut(raw)
            hist.append(s)
        return hist

    async def annot():
        rs = await asyncio.gather(*[llm(model, H.SYS_COMPACT, H.p_annot(segs[j], fn[j]), effort) for j in range(kmax)])
        return [H.cut(H.tag(r["text"], "annotation"), 30).replace("\n", " ") for r in rs]

    need_sum = bool({"SUM", "SUM1", "IDX", "GREP"} & set(arms))
    S, N, A = await asyncio.gather(
        recursive("SUM") if need_sum else asyncio.sleep(0),
        recursive("BIDX") if "BIDX" in arms else asyncio.sleep(0),
        annot() if "IDX" in arms else asyncio.sleep(0))
    for j in range(kmax):
        states.append(dict(model=model, seed=seed, words=words.name, K=j + 1, summary=S and S[j], note=N and N[j], annotation=A and A[j]))

    async def probe(K, arm):
        truth = w.truth(K)
        keys = sorted(truth)
        rng = random.Random(f"{seed}-{K}")
        rng.shuffle(keys)
        text = None
        if (arm in ("SUM", "SUM1", "IDX", "GREP") and S[K - 1] is None) or (arm == "BIDX" and N[K - 1] is None):
            return
        if arm in ("FULL", "SUM", "REBUILD"):
            ks = keys[:n_batch]
            if arm == "FULL":
                state, label = "\n".join(segs[:K]), "transcript"
            elif arm == "SUM":
                state, label = S[K - 1], "memory"
            else:
                r = await llm(model, H.SYS_COMPACT, H.p_rebuild(segs[:K], words), effort, tag=f"{seed}")
                state, label = words.cut(H.tag(r["text"], "summary")), "memory"
                states.append(dict(model=model, seed=seed, words=words.name, K=K, rebuild=state))
            r = await llm(model, H.SYS_AGENT, H.p_batch(state, ks, label), effort)
            ans = H.parse_batch(r["text"], len(ks))
            traces = [[] for _ in ks]
            text = state
        elif arm == "SUM1":                       # SUM on the questions of the harnesses with a store, one question per call
            ks, text = keys[:n_tool], S[K - 1]
            rs = await asyncio.gather(*[llm(model, H.SYS_AGENT, H.p_batch(text, [k], "memory"), effort) for k in ks])
            ans, traces = [H.parse_batch(r["text"], 1)[0] for r in rs], [[] for _ in ks]
        else:
            ks = keys[:n_tool]
            if arm == "BIDX":
                state, index, tool = N[K - 1], None, "OPEN"
            elif arm == "IDX":
                state, tool = S[K - 1], "OPEN"
                index = "\n".join(f"{f}: {a}" for f, a in zip(fn[:K], A[:K]))
            else:
                state, index, tool = S[K - 1], None, "GREP"
            text = state
            res = await asyncio.gather(*[H.ask_tool(llm, model, state, index, tool, k, segs[:K], fn[:K], effort=effort) for k in ks])
            ans, traces = [r[0] for r in res], [r[1] for r in res]
        for k, a, tr in zip(ks, ans, traces):
            f = truth[k]
            rows.append(dict(model=model, arm=arm, words=words.name, seed=seed, K=K, k=K - f["seg"] + 1, svc=k[0], attr=k[1],
                             style=f["style"], updated=len(f["old"]), truth=f["value"], answer=a[:60], grade=H.grade(a, f),
                             in_state=H.holds(text, f["value"]), n_live=len(truth), trace=tr, src=w.fname(f["seg"])))

    async def guarded(K, arm):
        try:
            await probe(K, arm)
        except Refused:
            print(f"refused: {model} seed {seed} {arm} probe K={K}")

    await asyncio.gather(*[guarded(K, a) for K in ck for a in arms])
    return rows, states


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="0-1")
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--unit", default="chars", choices=["chars", "words"])
    ap.add_argument("--over", default="cut", choices=["cut", "ask"])
    ap.add_argument("--arms", default="FULL,SUM,IDX,GREP,BIDX,REBUILD")
    ap.add_argument("--kmax", type=int, default=32)
    ap.add_argument("--n-batch", type=int, default=40)
    ap.add_argument("--n-tool", type=int, default=8)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    llm = LLM(a.concurrency, a.max_usd)
    res = await asyncio.gather(*[chain(llm, a.model, s, H.Budget(a.budget, a.unit, a.over), a.arms.split(","), a.kmax, a.n_batch, a.n_tool, a.effort) for s in seeds])
    stem = f"{a.model}{'' if a.effort == 'low' else '_' + a.effort}_{H.Budget(a.budget, a.unit, a.over).name}{a.suffix}"
    rows = [r for x in res for r in x[0]]
    rows.sort(key=lambda r: (r["seed"], r["K"], r["arm"], r["svc"], r["attr"]))
    st = sorted((r for x in res for r in x[1]), key=lambda r: (r["seed"], r["K"], "rebuild" in r))
    (OUT / f"probe_{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / f"state_{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in st))
    print(stem, "rows", len(rows), "calls", llm.calls, "cached", llm.hits, f"new spend {llm.spent:.2f} total {llm.total:.2f} USD")
    tab = {}
    for r in rows:
        tab.setdefault((r["arm"], r["K"]), []).append(r["grade"])
    ks = sorted({r["K"] for r in rows})
    print("arm      " + "".join(f"K={k:<14d}" for k in ks) + "  (ok/miss/silent)")
    for arm in a.arms.split(","):
        line = f"{arm:8s} "
        for k in ks:
            g = tab.get((arm, k), [])
            n = len(g) or 1
            line += f"{g.count('ok')/n:.2f}/{g.count('miss')/n:.2f}/{(g.count('stale')+g.count('wrong'))/n:.2f}  "
        print(line)


if __name__ == "__main__":
    asyncio.run(main())
