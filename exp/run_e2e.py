"""End-to-end held-out test: a sequential job under a harness.

Step t: a new segment arrives, memory is compacted, then a work item needs two
old settings. The agent reports both values and the harness adds them. The sum is
written to the next segment as "release code t" and later items may need it, so
a wrong result can spread. A step is correct only if both values are correct.
Lag of needed facts: half geometric (mean 3 compactions), half uniform over history.

Harness SUMX is SUM with a limit that grows by --grow characters per step: the same amount of context as summary plus index in IDX.
The first n steps of a longer run are the same as in a run of n steps (same prompts), so cached calls are reused.

Usage: python run_e2e.py --model M --arm SUM|SUMX|IDX|GREP|FULL --seeds 500-507
"""
import argparse, asyncio, json, random, re
from llm import LLM, Refused
from world import World
import harness as H
from run_probe import OUT


def pick_seg(rng, t):
    if rng.random() < 0.5:
        k = 1
        while rng.random() < 2 / 3 and k < t:
            k += 1
    else:
        k = rng.randint(1, t)
    return t - k + 1


def q_item(t, a, b):
    d = lambda x: f"release code {x[1]}" if x[0] == "code" else f"{x[1]} of {x[0]}"
    return (f"Step {t}. Release code {t} is computed from two values: A = current value of {d(a)}, B = current value of {d(b)}. "
            f"Report both values. The system adds them. Give the final answer in the form ANSWER: A=<value>, B=<value>")


def p_step(state, label, q):
    return (f"<{label}>\n{state}\n</{label}>\n\nSettings can change over time; the latest value counts. "
            f"If a value is not in the {label}, write UNKNOWN for it. Do not guess.\n\n{q}\n\nReply with exactly one line.")


def pair(ans):
    num = lambda name: (lambda m: int(m.group(1)) if m else None)(re.search(rf"\b{name}\s*=\s*(\d+)", ans))
    return num("A"), num("B")


def plan(seed, steps):
    """The two facts each step needs. Depends on the seed only, never on a model."""
    w, rng = World(seed, steps), random.Random(seed * 31 + 7)
    out = []
    for t in range(1, steps + 1):
        truth, items = w.truth(t), []
        for slot in range(2):
            if slot == 1 and t > 2 and rng.random() < 0.3:
                items.append(("code", rng.randint(1, t - 1)))
                continue
            while True:
                g = pick_seg(rng, t)
                c = sorted(k for k, f in truth.items() if f["seg"] == g and k not in items)
                if c:
                    items.append(rng.choice(c))
                    break
        # code j is written at the top of segment j + 1
        seg = [x[1] + 1 if x[0] == "code" else truth[x]["seg"] for x in items]
        out.append(dict(t=t, items=items, k=[t - g + 1 for g in seg],
                        styles=["code" if x[0] == "code" else truth[x]["style"] for x in items]))
    return w, out


async def job(llm, a, seed):
    rows = []
    try:
        await _job(llm, a, seed, rows)
    except Refused:              # the provider declined a message: the run stops, all open steps count as failed
        done = len(rows)
        print(f"refused: {a.model} {a.arm} seed {seed} step {done + 1}")
        for st in plan(seed, a.steps)[1][done:]:
            rows.append(dict(model=a.model, arm=a.arm, seed=seed, t=st["t"], items=[list(x) for x in st["items"]], k=st["k"], truth=[], got=[None, None], code=None,
                             ok=False, detected=True, inherited=False, styles=st["styles"], n_lookups=0, trace=[], refused=True))
    return rows


async def _job(llm, a, seed, rows):
    w, steps = plan(seed, a.steps)
    segs, fn, ann, s = [], [], [], ""
    true_code, said_code = {}, {}
    for st in steps:
        t, items = st["t"], st["items"]
        seg = w.segments[t - 1]
        if t > 1:
            head, _, body = seg.partition("\n")
            seg = f"{head}\n[08:59:59] Result of step {t - 1}: release code {t - 1} is {said_code[t - 1]}.\n{body}"
        segs.append(seg); fn.append(w.fname(t))
        limit = H.Budget(a.budget + (a.grow * t if a.arm == "SUMX" else 0))
        async def compact():
            if a.arm == "FULL":
                return ""
            r = await llm(a.model, H.SYS_COMPACT, H.p_sum(s, seg, limit), a.effort, tag=f"e{seed}{a.arm}")
            return limit.cut(H.tag(r["text"], "summary"))
        async def annot():
            if a.arm != "IDX":
                return None
            r = await llm(a.model, H.SYS_COMPACT, H.p_annot(seg, fn[-1]), a.effort)
            return H.cut(H.tag(r["text"], "annotation"), 30).replace("\n", " ")
        s, an = await asyncio.gather(compact(), annot())
        ann.append(an)
        truth = w.truth(t)
        q = q_item(t, *items)
        tv = [true_code[x[1]] if x[0] == "code" else int(truth[x]["value"]) for x in items]
        true_code[t] = sum(tv)
        if a.arm in ("FULL", "SUM", "SUMX"):
            state, label = ("\n".join(segs), "transcript") if a.arm == "FULL" else (s, "memory")
            r = await llm(a.model, H.SYS_AGENT, p_step(state, label, q), a.effort, tag=f"e{seed}")
            ans, tr = r["text"], []
        else:
            index = "\n".join(f"{f}: {x}" for f, x in zip(fn, ann)) if a.arm == "IDX" else None
            ans, tr = await H.ask_tool(llm, a.model, s, index, "OPEN" if a.arm == "IDX" else "GREP", None, segs, fn, m=a.m, effort=a.effort, q=q)
        A, B = pair(ans)
        C = A + B if A is not None and B is not None else None       # the harness does the sum
        said_code[t] = C if C is not None else "UNKNOWN"
        rows.append(dict(model=a.model, arm=a.arm, seed=seed, t=t, items=[list(x) for x in items], k=st["k"], truth=tv, got=[A, B], code=C, ok=[A, B] == tv,
                         detected=C is None, inherited=any(x[0] == "code" and said_code[x[1]] != true_code[x[1]] for x in items),
                         held=[H.holds(s, v) for v in tv] if a.arm != "FULL" else None,      # is the value in the summary at this step
                         styles=st["styles"], n_lookups=len(tr), trace=tr, chars=len(s), index_chars=sum(len(f) + len(x) + 3 for f, x in zip(fn, ann)) if a.arm == "IDX" else 0))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", default="500-507")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--grow", type=int, default=200)
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1000, help="complete runs at the same time, started in the order of the seeds")
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    llm = LLM(a.concurrency, a.max_usd)
    gate, seeds = asyncio.Semaphore(a.jobs), range(int(lo), int(hi or lo) + 1)
    async def run(s):
        async with gate:
            return await job(llm, a, s)
    res = await asyncio.gather(*[run(s) for s in seeds], return_exceptions=True)
    for s, x in zip(seeds, res):                 # only complete runs are written; a run that the spending limit stopped is reported
        if isinstance(x, BaseException):
            if "budget exceeded" not in str(x):
                raise x
            print("not complete: seed", s, x)
    res = [x for x in res if not isinstance(x, BaseException)]
    if not res:
        raise SystemExit("no complete run")
    rows = [r for x in res for r in x]
    (OUT / f"e2e_{a.model}_{a.arm}{a.suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    first = [next((r["t"] for r in x if not r["ok"]), a.steps + 1) for x in res]
    print("e2e", a.model, a.arm, "steps ok", round(sum(r["ok"] for r in rows) / len(rows), 3), "first failure", sorted(first),
          "calls", llm.calls, "cached", llm.hits, f"new {llm.spent:.2f} total {llm.total:.2f} USD")


if __name__ == "__main__":
    asyncio.run(main())
