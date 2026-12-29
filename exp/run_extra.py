"""Isolation experiments. Each one varies a single factor.

cadence  same 32 segments, same summary budget, compaction every c segments.
         Separates "number of compactions" from "amount of information".
idle     facts only in the first --fill segments, then 28 segments without any fact.
         Measures loss from re-summarising alone, without new information.
routing  one lookup against a store of n files, by index line or by search pattern.
base     two values that are both in the summary: error that is not memory loss.
rot      full context, same facts, more filler. Reading errors versus context size.

Usage: python run_extra.py cadence --model M --seeds 0-3
Writes exp/data/<experiment>_<model><suffix>.jsonl
"""
import argparse, asyncio, json, random, re
from llm import LLM, Refused
from world import World
import harness as H
from run_probe import OUT


def row(f, key, ans, **kw):
    return dict(kw, svc=key[0], attr=key[1], style=f["style"], updated=len(f["old"]), seg=f["seg"], truth=f["value"],
                answer=str(ans)[:60], grade=H.grade(ans, f))


async def ask(llm, a, state, label, w, K, tagrow):
    truth = w.truth(K)
    keys = sorted(truth)
    random.Random(f"{w.seed}-{K}").shuffle(keys)
    keys = keys[:a.n_batch]
    r = await llm(a.model, H.SYS_AGENT, H.p_batch(state, keys, label), a.effort)
    ans = H.parse_batch(r["text"], len(keys))
    return [row(truth[k], k, x, in_state=H.holds(state, truth[k]["value"]), n_live=len(truth),
                tokens_in=r["in"], **tagrow) for k, x in zip(keys, ans)]


async def recursive(llm, a, chunks, tag):
    s, hist = "", []
    for c in chunks:
        r = await llm(a.model, H.SYS_COMPACT, H.p_sum(s, c, H.Budget(a.budget)), a.effort, tag=tag)
        s = H.Budget(a.budget).cut(H.tag(r["text"], "summary"))
        hist.append(s)
    return hist


async def cadence(llm, a, seed):
    w = World(seed, 32); w.seed = seed
    async def one(c):
        chunks = ["\n".join(w.segments[i:i + c]) for i in range(0, 32, c)]
        try:
            s = (await recursive(llm, a, chunks, str(seed)))[-1]
        except Refused:
            print(f"refused: {a.model} seed {seed} c={c}")
            return []
        return await ask(llm, a, s, "memory", w, 32, dict(exp="cadence", model=a.model, seed=seed, c=c, compactions=32 // c, words=H.Budget(a.budget).name))
    return sum(await asyncio.gather(*[one(c) for c in (1, 2, 4, 8, 16, 32)]), [])


async def idle(llm, a, seed):
    F0 = a.fill                                  # segments with facts; 28 segments without any fact follow
    w = World(seed, F0); w.seed = seed
    rng = random.Random(seed + 777)
    blank = World(seed, F0)
    quiet = []
    for j in range(F0 + 1, F0 + 29):
        svcs = [rng.choice(blank.used), rng.choice(blank.used)]
        t, lines = 9 * 3600 + j * 60, []
        for _ in range(24):
            t += rng.randint(5, 90)
            lines.append(blank._fill(svcs).replace("{t}", f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"))
        quiet.append(f"=== {w.fname(j)} ===\n" + "\n".join(lines))
    hist = await recursive(llm, a, w.segments + quiet, str(seed))
    truth = w.truth(F0)
    a.states += [dict(model=a.model, seed=seed, fill=F0, K=K, chars=len(hist[K - 1]), n_live=len(truth), summary=hist[K - 1],
                      held=[H.holds(hist[K - 1], truth[k]["value"]) for k in sorted(truth)]) for K in range(F0, F0 + 29)]
    return sum(await asyncio.gather(*[ask(llm, a, hist[K - 1], "memory", w, F0, dict(exp="idle", model=a.model, seed=seed, K=K, fill=F0, words=H.Budget(a.budget).name))
                                      for K in [F0 + d for d in a.checks]]), [])


P_ROUTE = """<file_index>
{index}
</file_index>

The index lists files with transcripts of earlier work. A higher file number is later. Settings can change over time; the latest value counts.

Question: {q}

Name the one file that you would open first to find the answer. {reply}"""
REPLY = {"name": "Reply with the file name and nothing else.",
         "quote": "First copy the index line that fits best, then write the file name on the last line."}
P_GREP = """Transcripts of earlier work are stored as text files, one event per line. A search tool shows lines that match a regular expression (case-insensitive), oldest first, at most 20 lines per search. Settings can change over time; the latest value counts.

Question: {q}

Give the one regular expression that you would search for first. Reply with the pattern and nothing else."""


async def routing(llm, a, seed):
    """Paired design: each question keeps its target file while the store around it grows.

    The search pattern is asked once per question and evaluated on every store size,
    so differences between sizes come from the store and not from the wording."""
    N, sizes = a.nmax, [n for n in (4, 8, 16, 32, 64, 128) if n <= a.nmax]
    w = World(seed, N); w.seed = seed
    fn = [w.fname(j + 1) for j in range(N)]
    rs = await asyncio.gather(*[llm(a.model, H.SYS_COMPACT, H.p_annot(w.segments[j], fn[j]), "low") for j in range(N)])      # same index at every effort level
    ann = [H.cut(H.tag(r["text"], "annotation"), 30).replace("\n", " ") for r in rs]
    truth = w.truth(N)
    rng = random.Random(seed)
    keys = sorted(truth); rng.shuffle(keys); keys = keys[:a.n_batch]

    async def one(k):
        f = truth[k]
        j = f["seg"] - 1
        others = [i for i in range(N) if i != j]
        random.Random(f"{seed}-{k}").shuffle(others)
        g = await llm(a.model, H.SYS_AGENT, P_GREP.format(q=H.question(k)), a.effort)
        pat = g["text"].strip().split("\n")[0].strip().strip("`\"'")
        async def size(n):
            sub = sorted([j] + others[:n - 1])
            r = await llm(a.model, H.SYS_AGENT, P_ROUTE.format(index="\n".join(f"{fn[i]}: {ann[i]}" for i in sub), q=H.question(k), reply=REPLY[a.reply]), a.effort)
            pick = (re.findall(r"seg_\d+\.log", r["text"]) or [""])[-1]
            txt, hits = H.do_grep(pat, [w.segments[i] for i in sub], [fn[i] for i in sub])
            has = lambda v: H.holds(txt, v)
            svc_files = sum(k[0] in w.segments[i] for i in sub)
            return dict(exp="routing", model=a.model, reply=a.reply, seed=seed, n=n, svc=k[0], attr=k[1], style=f["style"], updated=len(f["old"]),
                        src=fn[j], pick=pick, idx_ok=pick == fn[j], pattern=pat, hits=hits, grep_ok=has(f["value"]),
                        grep_stale=not has(f["value"]) and any(has(o) for o in f["old"]), files_with_service=svc_files,
                        attr_in_index=k[1] in ann[j], index_tokens=r["in"])
        return await asyncio.gather(*[size(n) for n in sizes])
    return sum(await asyncio.gather(*[one(k) for k in keys]), [])


async def base(llm, a, seed):
    """Baseline error of one work item: two values that are both in the summary (calibration summaries, no memory loss)."""
    from run_e2e import p_step, pair, q_item
    states = {}
    for f in sorted(OUT.glob(f"state_{a.model}_c{a.budget}*.jsonl")):
        for l in open(f):
            d = json.loads(l)
            if d["seed"] == seed and d.get("summary"):
                states[d["K"]] = d["summary"]
    w = World(seed, 32)
    async def one(K, i):
        truth = w.truth(K)
        inside = [x for x in sorted(truth) if H.holds(states[K], truth[x]["value"])]
        if len(inside) < 2:
            return None
        it = random.Random(f"{seed}-{K}-{i}").sample(inside, 2)
        r = await llm(a.model, H.SYS_AGENT, p_step(states[K], "memory", q_item(K, *it)), a.effort, tag=f"base{i}")
        return dict(exp="base", model=a.model, seed=seed, K=K, n_live=len(truth), n_held=len(inside), ok=list(pair(r["text"])) == [int(truth[x]["value"]) for x in it], text=r["text"][:80])
    return [x for x in await asyncio.gather(*[one(K, i) for K in (2, 4, 8, 12, 16, 24) if K in states for i in range(5)]) if x]


async def rot(llm, a, seed):
    async def one(fill):
        w = World(seed, 16, filler=fill); w.seed = seed
        return await ask(llm, a, "\n".join(w.segments), "transcript", w, 16, dict(exp="rot", model=a.model, seed=seed, filler=fill))
    return sum(await asyncio.gather(*[one(f) for f in a.fills]), [])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["cadence", "idle", "routing", "rot", "base"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--fill", type=int, default=4)
    ap.add_argument("--checks", type=lambda s: [int(x) for x in s.split(",")], default=[0, 2, 4, 8, 12, 20, 28])
    ap.add_argument("--n-batch", type=int, default=40)
    ap.add_argument("--nmax", type=int, default=128)
    ap.add_argument("--fills", type=lambda s: [int(x) for x in s.split(",")], default=[16, 64, 256])
    ap.add_argument("--reply", default="name", choices=["name", "quote"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    a.states = []
    lo, _, hi = a.seeds.partition("-")
    llm = LLM(a.concurrency, a.max_usd)
    res = await asyncio.gather(*[globals()[a.exp](llm, a, s) for s in range(int(lo), int(hi or lo) + 1)])
    rows = [r for x in res for r in x]
    (OUT / f"{a.exp}_{a.model}{a.suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.states:
        a.states.sort(key=lambda r: (r["seed"], r["K"]))
        (OUT / f"{a.exp}_state_{a.model}{a.suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in a.states))
    print(a.exp, a.model, "rows", len(rows), "calls", llm.calls, "cached", llm.hits, f"new {llm.spent:.2f} total {llm.total:.2f} USD")
    if a.exp == "base":
        for K in sorted({r["K"] for r in rows}):
            print("  K", K, "ok", sum(r["ok"] for r in rows if r["K"] == K), "of", sum(r["K"] == K for r in rows))
        return
    key = {"cadence": "c", "idle": "K", "routing": "n", "rot": "filler"}[a.exp]
    for v in sorted({r[key] for r in rows}):
        s = [r for r in rows if r[key] == v]
        if a.exp == "routing":
            m = lambda f: sum(r[f] for r in s) / len(s)
            print(f"  n={v:4d} idx_ok={m('idx_ok'):.2f} files_with_service={m('files_with_service'):.1f} grep_ok={m('grep_ok'):.2f} grep_stale={m('grep_stale'):.2f}")
        else:
            m = lambda g: sum(r["grade"] == g for r in s) / len(s)
            print(f"  {key}={v:4d} ok={m('ok'):.2f} miss={m('miss'):.2f} stale={m('stale'):.2f} wrong={m('wrong'):.2f} in_state={sum(r['in_state'] for r in s)/len(s):.2f} tok={s[0]['tokens_in']}")


if __name__ == "__main__":
    asyncio.run(main())
