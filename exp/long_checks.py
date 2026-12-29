"""Checks made after the results of predictions 7 to 9 were read. They explain the results and do not test a prediction.

quiet     cause of each lost fact in compactions without new facts: deleted at the length limit, or left out by the model.
fixed     the same for summaries with a fixed limit of 7800 characters (32 compactions with new facts).
growing   share of all current facts in the summary of SUMX, whose limit grows by 200 characters per step.
          Also characters per held fact after 8 compactions, for both limits.
setup     the comparison at equal context without the runs whose summaries contain setup text of the `claude` client.
needed    number of runs that a repetition of the test in prediction 7 needs.
No model calls, needs the call cache. Writes results/long_checks.json."""
import argparse, asyncio, json, pathlib, random
from collections import defaultdict
import numpy as np
import fit as F, harness as H, long as L, run_e2e as R
from env_text import PAT
from llm import LLM
from losses import cached
from world import World

HERE, M = pathlib.Path(__file__).parent, "claude-haiku-5-5"


def chains(name):
    d = defaultdict(dict)
    for r in F.load(name):
        d[r["seed"]][r["K"]] = r["summary"]
    return d


def quiet_segments(seed, F0):
    """The segments without facts, generated as in run_extra.idle."""
    w = World(seed, F0); w.seed = seed
    rng, blank, out = random.Random(seed + 777), World(seed, F0), []
    for j in range(F0 + 1, F0 + 29):
        svcs, t, lines = [rng.choice(blank.used), rng.choice(blank.used)], 9 * 3600 + j * 60, []
        for _ in range(24):
            t += rng.randint(5, 90)
            lines.append(blank._fill(svcs).replace("{t}", f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"))
        out.append(f"=== {w.fname(j)} ===\n" + "\n".join(lines))
    return w, out


def causes(segments, truth, first, size, tag):
    """Counts per compaction from number `first` on: facts at risk, deleted at the limit, left out by the model. The chain is rebuilt from the cache."""
    out, b, B = [], "", H.Budget(size)
    for k, seg in enumerate(segments, 1):
        a, full = b, H.tag(cached(M, H.p_sum(b, seg, B), tag)["text"], "summary")
        b = B.cut(full)
        if k < first:
            continue
        risk = [v for v in truth(k) if H.holds(a, v)]
        lost = [v for v in risk if not H.holds(b, v)]
        cut = sum(H.holds(full, v) for v in lost)
        out.append((len(risk), cut, len(lost) - cut))
    return np.array(out)


def summarise(C):
    """C: run -> array of (at risk, deleted, left out) per compaction. A large loss: at least 5 facts and 15% of the facts in one compaction."""
    al = np.concatenate(list(C.values())); lost = al[:, 1] + al[:, 2]
    big = (lost >= 5) & (lost >= 0.15 * al[:, 0])
    by = [int((big & (al[:, i] * 2 > lost)).sum()) for i in (1, 2)]        # large losses mostly by deletion, mostly by the model
    return dict(runs=len(C), compactions=len(al), large_by=by, deleted=int(al[:, 1].sum()), left_out=int(al[:, 2].sum()), large=int(big.sum()), large_share=round(float(lost[big].sum() / max(1, lost.sum())), 3),
                no_loss=int((lost == 0).sum()), per_run={int(s): c[:, 1:].sum(0).tolist() for s, c in C.items()})


async def states(arm, seed, steps):
    """Summaries of a complete run, replayed from the cache."""
    got, holds = [], H.holds
    R.H.holds = lambda text, v: (got.append(text), holds(text, v))[1]
    try:
        await R._job(LLM(1, -1.0), argparse.Namespace(model=M, arm=arm, steps=steps, budget=1500, grow=200, m=6, effort="low"), seed, [])
    finally:
        R.H.holds = holds
    return got[::2]


if __name__ == "__main__":
    out, total = dict(quiet={}), {}
    for f0 in (4, 8, 16, 32):
        C = {}
        for s in range(6 if f0 == 4 else 10):
            w, q = quiet_segments(s, f0)
            C[s] = causes(w.segments + q, lambda k: [f["value"] for f in w.truth(f0).values()], f0 + 1, 1500, str(s))
            total[f0, s] = C[s]
        out["quiet"][f0] = summarise(C)
    out["quiet"]["all"] = {k: v for k, v in summarise({i: c for i, c in enumerate(total.values())}).items() if k != "per_run"}
    st, C = chains(f"state_{M}_c7800.jsonl"), {}
    for s in sorted(st):
        w = World(s, 32)
        C[s] = causes(w.segments, lambda k: [f["value"] for f in w.truth(k).values() if f["seg"] < k], 2, 7800, str(s))
    share = lambda text, w, t: float(np.mean([H.holds(text, f["value"]) for f in w.truth(t).values()]))
    out["fixed"] = dict(summarise(C), held={K: L.ci([share(st[s][K], World(s, 32), K) for s in sorted(st)]) for K in (8, 16, 24, 32)},
                        per_run_32=[round(share(st[s][32], World(s, 32), 32), 2) for s in sorted(st)])
    g = {s: asyncio.run(states("SUMX", s, 72)) for s in range(500, 510)}
    out["growing"] = dict(held={t: L.ci([share(g[s][t - 1], World(s, 72), t) for s in g]) for t in (8, 16, 24, 32, 48, 68)}, per_run_32=[round(share(g[s][31], World(s, 72), 32), 2) for s in g],
                          with_setup_text={s: n for s in g if (n := sum(bool(PAT.search(x)) for x in g[s]))})
    per = lambda text, w: len(text) / sum(H.holds(text, f["value"]) for f in w.truth(8).values())
    out["fixed"]["characters_per_fact_8"] = round(float(np.mean([per(st[s][8], World(s, 32)) for s in st])))
    out["growing"]["characters_per_fact_8"] = round(float(np.mean([per(g[s][7], World(s, 72)) for s in g])))
    hit = {s: n for s in sorted(st) if (n := sum(bool(PAT.search(x)) for x in st[s].values()))}
    a, b = L.answers(f"probe_{M}_c1500*.jsonl", "IDX", 32), L.answers(f"probe_{M}_c7800.jsonl", "SUM", 32)
    use = lambda bad: L.paired({k: v for k, v in a.items() if k[0] not in bad}, {k: v for k, v in b.items() if k[0] not in bad})
    out["setup"] = dict(summaries_with_setup_text=hit, all=use(()), without_affected=use(set(hit)), without_affected_at_32=use({s for s in hit if PAT.search(st[s][32])}))
    A, B = (L.by_window(L.runs(x), lambda r: [not r["ok"]]) for x in ("IDX", "GREP"))
    d = ((A + B) / 2)[:, 2] - ((A + B) / 2)[:, 1]; se1 = d.std(ddof=1)
    d1 = L.by_window(L.runs("SUMX"), lambda r: [not r["ok"]]) - B[:10]
    out["growing"]["wrong_minus_GREP"] = [L.ci(x) for x in d1.T]
    out["needed"] = dict(sd=round(float(se1), 3), runs_80=int(np.ceil((se1 * (1.96 + 0.84) / (0.10 - d.mean())) ** 2)))
    (HERE / "results" / "long_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
