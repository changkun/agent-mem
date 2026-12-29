"""Isolation experiments. Each one varies a single factor.

cadence  same 32 segments, same summary budget, compaction every c segments.
         Separates "number of compactions" from "amount of information".
idle     facts only in the first 4 segments, then segments without any fact.
         Measures loss from re-summarising alone, without new information.
routing  one lookup against a store of n files, by index line or by search pattern.
rot      full context, same facts, more filler. Reading errors versus context size.

Usage: python run_extra.py cadence --model M --seeds 0-3
Writes exp/data/<experiment>_<model><suffix>.jsonl
"""
import argparse, asyncio, json, random, re
from llm import LLM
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
    return [row(truth[k], k, x, in_state=bool(re.search(rf"\b{truth[k]['value']}\b", state)), n_live=len(truth),
                tokens_in=r["in"], **tagrow) for k, x in zip(keys, ans)]


async def recursive(llm, a, chunks):
    s, hist = "", []
    for c in chunks:
        r = await llm(a.model, H.SYS_COMPACT, H.p_sum(s, c, a.budget_words), a.effort, tag=f"{a.seed_tag}")
        s = H.cut(H.tag(r["text"], "summary"), a.budget_words)
        hist.append(s)
    return hist


async def cadence(llm, a, seed):
    w = World(seed, 32); w.seed = seed
    async def one(c):
        chunks = ["\n".join(w.segments[i:i + c]) for i in range(0, 32, c)]
        s = (await recursive(llm, a, chunks))[-1]
        return await ask(llm, a, s, "memory", w, 32, dict(exp="cadence", model=a.model, seed=seed, c=c, compactions=32 // c, words=a.budget_words))
    return sum(await asyncio.gather(*[one(c) for c in (1, 2, 4, 8, 16, 32)]), [])


async def idle(llm, a, seed):
    w = World(seed, 4); w.seed = seed
    rng = random.Random(seed + 777)
    blank = World(seed, 4)
    quiet = []
    for j in range(5, 33):
        svcs = [rng.choice(blank.used), rng.choice(blank.used)]
        t, lines = 9 * 3600 + j * 60, []
        for _ in range(24):
            t += rng.randint(5, 90)
            lines.append(blank._fill(svcs).replace("{t}", f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"))
        quiet.append(f"=== {w.fname(j)} ===\n" + "\n".join(lines))
    hist = await recursive(llm, a, w.segments + quiet)
    return sum(await asyncio.gather(*[ask(llm, a, hist[K - 1], "memory", w, 4, dict(exp="idle", model=a.model, seed=seed, K=K, words=a.budget_words))
                                      for K in (4, 6, 8, 12, 16, 24, 32)]), [])


P_ROUTE = """<file_index>
{index}
</file_index>

Each question asks for the current value of a setting. The values are in the files, not in the index. A higher file number is later, and the latest value counts. For each question name the one file that you would open first.

{qs}

Reply with one line per question in the form "number: file name", nothing else."""
P_GREP = """The transcripts of {n} earlier sessions are stored as text files, one event per line. A search tool shows lines that match a regular expression (case-insensitive), oldest first, at most 20 lines per search. Example line: "[10:42:07] orders-relay-us: heap_mb is now 1234."

For each question give the one regular expression that you would search for first.

{qs}

Reply with one line per question in the form "number: pattern", nothing else."""


async def routing(llm, a, seed):
    N = a.nmax
    w = World(seed, N); w.seed = seed
    fn = [w.fname(j + 1) for j in range(N)]
    rs = await asyncio.gather(*[llm(a.model, H.SYS_COMPACT, H.p_annot(w.segments[j], fn[j]), a.effort) for j in range(N)])
    ann = [H.cut(H.tag(r["text"], "annotation"), 30).replace("\n", " ") for r in rs]
    async def one(n):
        truth = w.truth(n)
        keys = sorted(truth); random.Random(f"{seed}-{n}").shuffle(keys); keys = keys[:a.n_batch]
        qs = "\n".join(f"{i + 1}. {H.question(k)}" for i, k in enumerate(keys))
        r1, r2 = await asyncio.gather(
            llm(a.model, H.SYS_AGENT, P_ROUTE.format(index="\n".join(f"{f}: {x}" for f, x in zip(fn[:n], ann[:n])), qs=qs), a.effort),
            llm(a.model, H.SYS_AGENT, P_GREP.format(n=n, qs=qs), a.effort))
        out = []
        for i, k in enumerate(keys):
            f = truth[k]
            m = re.search(rf"^\s*{i + 1}\s*[:.]\s*(.+)$", r1["text"], re.M)
            g = re.search(rf"^\s*{i + 1}\s*[:.]\s*(.+)$", r2["text"], re.M)
            pick = re.search(r"seg_\d+\.log", m.group(1)).group(0) if m and re.search(r"seg_\d+\.log", m.group(1)) else ""
            pat = g.group(1).strip().strip("`\"'/") if g else ""
            txt, hits = H.do_grep(pat, w.segments[:n], fn[:n]) if pat else ("", 0)
            holds_old = pick and pick in [w.fname(h["seg"]) for h in w.hist[k] if h["seg"] != f["seg"]]
            out.append(dict(exp="routing", model=a.model, seed=seed, n=n, svc=k[0], attr=k[1], style=f["style"], updated=len(f["old"]),
                            src=w.fname(f["seg"]), pick=pick, idx_ok=pick == w.fname(f["seg"]), idx_stale=bool(holds_old),
                            pattern=pat, hits=hits, grep_ok=bool(re.search(rf"\b{f['value']}\b", txt)),
                            grep_stale=not re.search(rf"\b{f['value']}\b", txt) and any(re.search(rf"\b{o}\b", txt) for o in f["old"])))
        return out
    return sum(await asyncio.gather(*[one(n) for n in (4, 8, 16, 32, 64, 128) if n <= N]), [])


async def rot(llm, a, seed):
    async def one(fill):
        w = World(seed, 16, filler=fill); w.seed = seed
        return await ask(llm, a, "\n".join(w.segments), "transcript", w, 16, dict(exp="rot", model=a.model, seed=seed, filler=fill))
    return sum(await asyncio.gather(*[one(f) for f in a.fills]), [])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["cadence", "idle", "routing", "rot"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--budget-words", type=int, default=200)
    ap.add_argument("--n-batch", type=int, default=40)
    ap.add_argument("--nmax", type=int, default=128)
    ap.add_argument("--fills", type=lambda s: [int(x) for x in s.split(",")], default=[16, 64, 256])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    llm = LLM(a.concurrency, a.max_usd)
    a.seed_tag = ""
    res = await asyncio.gather(*[globals()[a.exp](llm, a, s) for s in range(int(lo), int(hi or lo) + 1)])
    rows = [r for x in res for r in x]
    (OUT / f"{a.exp}_{a.model}{a.suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(a.exp, a.model, "rows", len(rows), "calls", llm.calls, "cached", llm.hits, f"new {llm.spent:.2f} total {llm.total:.2f} USD")
    key = {"cadence": "c", "idle": "K", "routing": "n", "rot": "filler"}[a.exp]
    for v in sorted({r[key] for r in rows}):
        s = [r for r in rows if r[key] == v]
        if a.exp == "routing":
            m = lambda f: sum(r[f] for r in s) / len(s)
            print(f"  n={v:4d} idx_ok={m('idx_ok'):.2f} idx_stale={m('idx_stale'):.2f} grep_ok={m('grep_ok'):.2f} grep_stale={m('grep_stale'):.2f}")
        else:
            m = lambda g: sum(r["grade"] == g for r in s) / len(s)
            print(f"  {key}={v:4d} ok={m('ok'):.2f} miss={m('miss'):.2f} stale={m('stale'):.2f} wrong={m('wrong'):.2f} in_state={sum(r['in_state'] for r in s)/len(s):.2f} tok={s[0]['tokens_in']}")


if __name__ == "__main__":
    asyncio.run(main())
