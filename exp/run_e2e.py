"""End-to-end held-out test: a sequential job under a harness.

Step t: a new segment arrives, memory is compacted, then a work item needs two
old settings. The agent reports both values and their sum. The reported sum is
written to the next segment as "release code t" and later items may need it, so
a wrong result can spread. A step is correct only if the sum is correct.
Lag of needed facts: half geometric (mean 3 compactions), half uniform over history.

Usage: python run_e2e.py --model M --arm SUM|IDX|GREP|FULL --seeds 500-507
"""
import argparse, asyncio, json, random, re
from llm import LLM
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
    return (f"Step {t}. Compute release code {t} = (current value of {d(a)}) + (current value of {d(b)}). "
            f"Give the final answer in the form ANSWER: A=<first value>, B=<second value>, CODE=<sum>")


async def job(llm, a, seed):
    w = World(seed, a.steps)
    rng = random.Random(seed * 31 + 7)
    segs, fn, ann, s = [], [], [], ""
    true_code, said_code, rows = {}, {}, []
    code_seg = {}
    for t in range(1, a.steps + 1):
        seg = w.segments[t - 1]
        if t > 1:
            head, _, body = seg.partition("\n")
            seg = f"{head}\n[08:59:59] Result of step {t - 1}: release code {t - 1} is {said_code[t - 1]}.\n{body}"
            code_seg[t - 1] = t
        segs.append(seg); fn.append(w.fname(t))
        async def compact():
            if a.arm == "FULL":
                return ""
            r = await llm(a.model, H.SYS_COMPACT, H.p_sum(s, seg, a.budget_words), a.effort, tag=f"e{seed}{a.arm}")
            return H.cut(H.tag(r["text"], "summary"), a.budget_words)
        async def annot():
            if a.arm != "IDX":
                return None
            r = await llm(a.model, H.SYS_COMPACT, H.p_annot(seg, fn[-1]), a.effort)
            return H.cut(H.tag(r["text"], "annotation"), 30).replace("\n", " ")
        s, an = await asyncio.gather(compact(), annot())
        ann.append(an)
        truth = w.truth(t)
        items = []
        for slot in range(2):
            if slot == 1 and t > 2 and rng.random() < 0.3:
                j = rng.randint(1, t - 1)
                items.append(("code", j))
                continue
            for _ in range(200):
                g = pick_seg(rng, t)
                c = sorted(k for k, f in truth.items() if f["seg"] == g and k not in items)
                if c:
                    items.append(rng.choice(c)); break
        q = q_item(t, *items)
        tv = [true_code[x[1]] if x[0] == "code" else int(truth[x]["value"]) for x in items]
        true_code[t] = sum(tv)
        if a.arm in ("FULL", "SUM"):
            state, label = ("\n".join(segs), "transcript") if a.arm == "FULL" else (s, "memory")
            r = await llm(a.model, H.SYS_AGENT, f"<{label}>\n{state}\n</{label}>\n\nSettings can change over time; the latest value counts. "
                          f"If a value is not in the {label}, write UNKNOWN for it and for CODE. Do not guess.\n\n{q}\n\nReply with exactly one line.", a.effort, tag=f"e{seed}")
            ans, tr = r["text"], []
        else:
            index = "\n".join(f"{f}: {x}" for f, x in zip(fn, ann)) if a.arm == "IDX" else None
            ans, tr = await H.ask_tool(llm, a.model, s, index, "OPEN" if a.arm == "IDX" else "GREP", None, segs, fn, m=a.m, effort=a.effort, q=q)
        num = lambda name: (lambda m: int(m.group(1)) if m else None)(re.search(rf"{name}\s*=\s*(\d+)", ans.replace(",", "") if name == "CODE" else ans))
        A, B, C = num("A"), num("B"), num("CODE")
        said_code[t] = C if C is not None else "UNKNOWN"
        k = [t - (code_seg[x[1]] if x[0] == "code" else truth[x]["seg"]) + 1 for x in items]
        rows.append(dict(model=a.model, arm=a.arm, seed=seed, t=t, items=[list(x) for x in items], k=k, truth=tv, got=[A, B], code=C, ok=C == true_code[t],
                         detected=C is None, inherited=any(x[0] == "code" and said_code[x[1]] != true_code[x[1]] for x in items),
                         styles=["code" if x[0] == "code" else truth[x]["style"] for x in items], n_lookups=len(tr), trace=tr))
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", default="500-507")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--budget-words", type=int, default=200)
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    llm = LLM(a.concurrency, a.max_usd)
    res = await asyncio.gather(*[job(llm, a, s) for s in range(int(lo), int(hi or lo) + 1)])
    rows = [r for x in res for r in x]
    (OUT / f"e2e_{a.model}_{a.arm}{a.suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    first = [next((r["t"] for r in x if not r["ok"]), a.steps + 1) for x in res]
    print("e2e", a.model, a.arm, "steps ok", round(sum(r["ok"] for r in rows) / len(rows), 3), "first failure", sorted(first),
          "calls", llm.calls, "cached", llm.hits, f"new {llm.spent:.2f} total {llm.total:.2f} USD")


if __name__ == "__main__":
    asyncio.run(main())
