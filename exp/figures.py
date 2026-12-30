"""Figures of the Claude section. Reads exp/data and exp/results, writes paper/figures/claude_*.pdf."""
import glob, json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "paper")]
import figstyle as S
from fit import load
plt = S.use()
FIG = HERE.parent / "paper" / "figures"
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"]
ARMS = ["FULL", "SUM", "REBUILD", "IDX", "BIDX", "GREP"]
ok = lambda r: r["grade"] == "ok"


def cluster_ci(rows, f=ok, B=1000):
    """Mean with a 95% bootstrap interval over runs (seeds), because facts of one run share a summary."""
    g = {}
    for r in rows:
        g.setdefault(r["seed"], []).append(float(f(r)))
    m = np.array([np.mean(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    est = float((m * n).sum() / n.sum())
    if len(m) == 1:
        return est, est, est
    i = np.random.default_rng(0).integers(0, len(m), (B, len(m)))
    b = (m[i] * n[i]).sum(1) / n[i].sum(1)
    return est, *np.percentile(b, [2.5, 97.5])


def line(ax, xs, groups, color, marker, label, f=ok, **kw):
    e = np.array([cluster_ci(g, f) for g in groups])
    ax.plot(xs, e[:, 0], color=color, marker=marker, label=label, mec="white", mew=0.7, **kw)
    ax.fill_between(xs, e[:, 1], e[:, 2], color=color, alpha=0.13, lw=0)
    return e


def probe_fig():
    ms = [m for m in MODELS if glob.glob(str(HERE / f"data/probe_{m}_c1500*.jsonl"))]
    fig, axs = plt.subplots(1, len(ms), figsize=(6.5, 2.5), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], ms):
        rows = load(f"probe_{m}_c1500*.jsonl")
        for a in ARMS:
            ks = sorted({r["K"] for r in rows if r["arm"] == a})
            if ks:
                line(ax, ks, [[r for r in rows if r["arm"] == a and r["K"] == k] for k in ks], S.HARNESS_COLOR[a], S.HARNESS_MARK[a], a,
                     ls="--" if a == "FULL" else "-")
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.set_title(S.MODEL_LABEL[m]); ax.set_xlabel("compactions so far, K"); ax.set_ylim(0, 1.03)
    axs[0][0].set_ylabel("share of answers correct")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); fig.savefig(FIG / "claude_probe.pdf"); plt.close(fig)


def isolation_fig():
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.35))
    H = "claude-haiku-5-5"
    ax = axs[0]
    for i, m in enumerate(MODELS):
        idle = load(f"idle_{m}.jsonl")
        if idle:
            ks = sorted({r["K"] for r in idle})
            line(ax, ks, [[r for r in idle if r["K"] == k] for k in ks], S.MODEL_COLOR[m], "osD"[i], S.MODEL_LABEL[m], f=lambda r: r["in_state"])
    s = [r for r in load(f"probe_{H}_c1500*.jsonl") if r["arm"] == "SUM" and r["K"] >= 4]; ks = sorted({r["K"] for r in s})
    line(ax, ks, [[r for r in s if r["K"] == k] for k in ks], S.INK2, "x", "Haiku, 8 new facts each", f=lambda r: r["in_state"])
    ax.set_title("(a) no new facts"); ax.set_xlabel("compactions, K"); ax.set_ylabel("share of facts in summary"); ax.legend(loc="lower left")
    ax = axs[1]
    for i, m in enumerate(MODELS):
        c = load(f"cadence_{m}*.jsonl")
        if c:
            xs = sorted({r["compactions"] for r in c})
            line(ax, xs, [[r for r in c if r["compactions"] == x] for x in xs], S.MODEL_COLOR[m], "osD"[i], S.MODEL_LABEL[m], f=lambda r: r["in_state"])
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_title("(b) same information"); ax.set_xlabel("number of compactions"); ax.legend(loc="best")
    ax = axs[2]
    for i, m in enumerate(MODELS):
        c = load(f"rot_{m}*.jsonl")
        if c:
            fs = sorted({r["filler"] for r in c})
            xs = [np.mean([r["tokens_in"] for r in c if r["filler"] == f]) / 1e3 for f in fs]
            line(ax, xs, [[r for r in c if r["filler"] == f] for f in fs], S.MODEL_COLOR[m], "osD"[i], S.MODEL_LABEL[m])
    ax.set_xscale("log"); ax.set_xticks([16, 40, 150], ["16", "40", "150"]); ax.minorticks_off()
    ax.set_title("(c) everything in context"); ax.set_xlabel("context, thousand tokens"); ax.set_ylabel("share correct"); ax.legend(loc="lower left")
    for a in axs:
        a.set_ylim(0, 1.03)
    fig.tight_layout(); fig.savefig(FIG / "claude_isolation.pdf"); plt.close(fig)


def routing_fig():
    ms = [m for m in MODELS if glob.glob(str(HERE / f"data/routing_{m}_quote.jsonl"))]
    fig, axs = plt.subplots(1, len(ms), figsize=(6.5, 2.35), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], ms):
        for suf, lab, key, col, mk in (("name", "index, reply with name only", "idx_ok", S.ORANGE, "^"), ("quote", "index, copy the line first", "idx_ok", S.VIOLET, "v"),
                                       ("name", "one text search", "grep_ok", S.AQUA, "D")):
            rows = load(f"routing_{m}_{suf}.jsonl")
            for r in rows:
                r["seed"] = (r["seed"], r["svc"], r["attr"])     # question is the unit, one call each
            ns = sorted({r["n"] for r in rows})
            line(ax, ns, [[r for r in rows if r["n"] == n] for n in ns], col, mk, lab, f=lambda r: r[key])
        ax.set_xscale("log", base=2); ax.set_xticks(ns, [str(n) for n in ns]); ax.set_ylim(0, 1.03)
        ax.set_title(S.MODEL_LABEL[m]); ax.set_xlabel("files in the store, n")
    axs[0][0].set_ylabel("right file (or line) at first try")
    h, l = max((x.get_legend_handles_labels() for x in axs.flat), key=lambda t: len(t[0]))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); fig.savefig(FIG / "claude_routing.pdf"); plt.close(fig)


def ladder_fig():
    d = json.loads((HERE / "results" / "ladder.json").read_text())
    ms = [m for m in MODELS if m in d]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    names = list(d[ms[0]]["models"])
    for i, m in enumerate(ms):
        v = [d[m]["models"][n]["loso"] for n in names]
        ax.plot(v, range(len(names)), ls="none", marker="osD"[i], color=S.MODEL_COLOR[m], label=S.MODEL_LABEL[m], mec="white", mew=0.7, ms=6.5)
    ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlabel("held-out log loss (lower is better)"); ax.set_title("(a) retention models"); ax.set_xlim(-0.03, 0.78); ax.legend(loc="center", bbox_to_anchor=(0.27, 0.5), frameon=True, framealpha=1, edgecolor="none"); ax.grid(axis="y", lw=0.4)
    import fit as F
    ax = axs[1]
    for i, m in enumerate(ms[:2]):
        g = {}
        for r in F.summary_rows(m, "c1500"):
            g.setdefault(r["seed"], {}).setdefault(r["K"], []).append((r["n_live"], r["in_state"]))
        for j, (s, v) in enumerate(sorted(g.items())):
            ks = sorted(v)
            ax.plot([v[k][0][0] for k in ks], [np.mean([y for _, y in v[k]]) for k in ks], color=S.MODEL_COLOR[m], lw=1.0, alpha=0.75, marker="osD"[i], ms=2.5, label=S.MODEL_LABEL[m] if j == 0 else None)
    ax.set_xscale("log"); ax.set_xticks([8, 25, 50, 100, 200], ["8", "25", "50", "100", "200"]); ax.minorticks_off(); ax.set_ylim(0, 1.05)
    ax.set_xlabel("live facts so far, N"); ax.set_ylabel("share of facts in summary"); ax.set_title("(b) single runs"); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "claude_ladder.pdf"); plt.close(fig)


def scaling_fig():
    """Share of live facts in the summary for several budgets. Lines: min(1, C(b)/N) with C(b) scaled from 1500 characters."""
    import scaling as Z
    pred = json.loads((HERE / "pred" / "scaling.json").read_text())
    ms = [m for m in MODELS if m in pred]
    fig, axs = plt.subplots(1, len(ms), figsize=(6.5, 2.5), sharey=True, squeeze=False)
    sty = {600: (S.ORANGE, "^"), 1500: (S.BLUE, "o"), 3000: (S.AQUA, "D")}
    for ax, m in zip(axs[0], ms):
        for b, (c, mk) in sty.items():
            g = Z.table(m, f"c{b}")
            if not g:
                continue
            by = {}
            for (s, K), (n, h) in g.items():
                by.setdefault(K, []).append(dict(seed=s, n=n, y=h / n))
            Ks = [K for K in sorted(by) if K not in (3, 10, 14, 28)]
            e = np.array([cluster_ci(by[K], lambda r: r["y"]) for K in Ks]); N = [np.mean([r["n"] for r in by[K]]) for K in Ks]
            ax.errorbar(N, e[:, 0], yerr=np.maximum(0, [e[:, 0] - e[:, 1], e[:, 2] - e[:, 0]]), ls="none", marker=mk, color=c, mec="white", mew=0.7, elinewidth=1, label=f"{b} characters")
            C = pred[m]["c1500"]["least_squares"] * b / 1500; x = np.geomspace(7, 215, 200)
            ax.plot(x, np.minimum(1, C / x), color=c, lw=1.2, ls="-" if b == 1500 else "--")
        ax.set_xscale("log"); ax.set_xticks([8, 25, 50, 100, 200], ["8", "25", "50", "100", "200"]); ax.minorticks_off(); ax.set_ylim(0, 1.05)
        ax.set_title(S.MODEL_LABEL[m]); ax.set_xlabel("live facts so far, N")
    axs[0][0].set_ylabel("share of facts in summary")
    h, l = max((x.get_legend_handles_labels() for x in axs.flat), key=lambda t: len(t[0]))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); fig.savefig(FIG / "claude_scaling.pdf"); plt.close(fig)


def mechanism_fig():
    import fit as F
    H = "claude-haiku-5-5"
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.6)); axs = axs.flat
    ax = axs[0]
    L = json.loads((HERE / "results" / "losses.json").read_text())
    names = [(m, f"{m} c1500") for m in MODELS if f"{m} c1500" in L]
    for i, (m, k) in enumerate(names):
        t = L[k]; n = t["compactions"]
        a, b = (t["dropped"] + t["new_dropped"]) / n, (t["cut"] + t["new_cut"]) / n
        ax.bar(i, a, width=0.55, color=S.BLUE, label="left out by the model" if i == 0 else None)
        ax.bar(i, b, width=0.55, bottom=a + (0.03 if a and b else 0), color=S.ORANGE, label="deleted by the harness" if i == 0 else None)
    ax.set_xticks(range(len(names)), [S.MODEL_LABEL[m].replace(" ", "\n") for m, _ in names]); ax.set_ylabel("facts lost per compaction"); ax.set_title("(a) facts lost per compaction"); ax.set_ylim(0, 5); ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    for ax, mm, let in ((axs[1], H, "b"), (axs[2], "claude-sonnet-5-6", "c")):
        for tag, lab, c, mk in (("c1500", "harness deletes the end", S.ORANGE, "^"), ("a1500", "model shortens the text", S.AQUA, "D")):
            r = F.summary_rows(mm, tag)
            if r:
                ks = [K for K in (1, 2, 4, 8, 12, 16, 24, 32) if any(x["K"] == K for x in r)]
                line(ax, ks, [[x for x in r if x["K"] == K] for K in ks], c, mk, lab, f=lambda x: x["in_state"])
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"]); ax.set_title(f"({let}) {S.MODEL_LABEL[mm]}, over-long summaries"); ax.set_xlabel("compactions, K"); ax.set_ylabel("share of facts in summary"); ax.set_ylim(0, 1.03); ax.legend(loc="lower left")
    ax = axs[3]
    for i, m in enumerate(MODELS):
        r = [x for x in load(f"probe_{m}_c1500*.jsonl") if x["arm"] == "SUM" and x["in_state"]]
        ks = sorted({x["K"] for x in r})
        line(ax, ks, [[x for x in r if x["K"] == K] for K in ks], S.MODEL_COLOR[m], "osD"[i], S.MODEL_LABEL[m])
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"]); ax.set_title("(d) reading a value in the summary"); ax.set_xlabel("compactions, K"); ax.set_ylabel("share correct if in summary"); ax.set_ylim(0, 1.03); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "claude_mechanism.pdf"); plt.close(fig)


EFFORT = {"low": "#9ec5f4", "medium": "#5b9fec", "high": "#2a78d6", "xhigh": "#0d366b"}      # ordered levels: one hue, light to dark


def effort_rows(m, e, seeds):
    return [r for r in __import__("fit").summary_rows(m if e == "low" else f"{m}_{e}", "c1500") if r["seed"] in seeds]


def effort_fig():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    for ax, (m, seeds) in zip(axs, (("claude-haiku-5-5", range(5)), ("claude-sonnet-5-6", range(3)))):
        for (e, c), mk in zip(EFFORT.items(), "osD^"):
            r = effort_rows(m, e, seeds)
            if r:
                ks = [K for K in (1, 2, 4, 8, 12, 16, 24, 32) if any(x["K"] == K for x in r)]
                line(ax, ks, [[x for x in r if x["K"] == K] for K in ks], c, mk, e, f=lambda x: x["in_state"])
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"]); ax.set_ylim(0, 1.03)
        ax.set_title(S.MODEL_LABEL[m]); ax.set_xlabel("compactions, K"); ax.legend(title="effort", loc="lower left")
    axs[0].set_ylabel("share of facts in summary")
    fig.tight_layout(); fig.savefig(FIG / "claude_effort.pdf"); plt.close(fig)


def e2e_fig():
    res = [(m, json.loads(p.read_text()), json.loads((HERE / "pred" / f"{m}.json").read_text())) for m in MODELS if (p := HERE / "results" / f"e2e_{m}.json").exists()]
    cells = [(m, a, r[a], pr["arms"][a]) for m, r, pr in res for a in ("SUM", "IDX", "GREP", "FULL") if a in r]
    if not cells:
        return
    nc = min(4, len(cells)); nr = -(-len(cells) // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(6.5, 2.0 * nr + 0.35), sharex=True, sharey=True, squeeze=False)
    for ax in axs.flat[len(cells):]:
        ax.axis("off")
    for ax, (m, a, r, p) in zip(axs.flat, cells):
        T = np.arange(0, len(r["survival"]) + 1)
        o = np.array([1] + r["survival"])
        ax.fill_between(T, np.clip(o - r["band"], 0, 1), np.clip(o + r["band"], 0, 1), step="post", color=S.INK2, alpha=0.13, lw=0)
        ax.step(T, o, where="post", color=S.INK, lw=1.6, label="observed, 95% band")
        for n, c, ls in (("theory", S.BLUE, "-"), ("geom", S.ORANGE, "--"), ("const", S.AQUA, ":")):
            if a == "FULL" and n == "geom":
                continue            # no summary, so both predictors are the same
            ax.plot(T, [1] + p[n]["survival"], color=c, ls=ls, lw=1.5, label={"theory": "capacity theory", "geom": "geometric $r^k$", "const": "constant rate"}[n])
        ax.set_title(f"{S.MODEL_LABEL[m]}, {a} ({r['n_runs']})", fontsize=7); ax.set_ylim(0, 1.03)
    for ax in axs[-1]:
        ax.set_xlabel("steps, T")
    for ax in axs[:, 0]:
        ax.set_ylabel("runs without failure")
    h, l = max((x.get_legend_handles_labels() for x in axs.flat), key=lambda t: len(t[0]))
    fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(); fig.savefig(FIG / "claude_e2e.pdf"); plt.close(fig)


def long_fig():
    R = json.loads((HERE / "results" / "long.json").read_text()); N = json.loads((HERE / "results" / "repeat.json").read_text())["pooled"]; P = json.loads((HERE / "pred" / "long_claude-haiku-5-5.json").read_text())["arms"]
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    col = dict(S.HARNESS_COLOR, SUMX=S.VIOLET); mark = dict(S.HARNESS_MARK, SUMX="P")
    band = lambda ax, x, c, color, m, label: (ax.plot(x, [v["mean"] for v in c], color=color, marker=m, mec="white", mew=0.7, label=label), ax.fill_between(x, [v["lo"] for v in c], [v["hi"] for v in c], color=color, alpha=0.13, lw=0))
    ax = axs[0]; B = [(a, min(a + 11, 68)) for a in range(1, 68, 12)]; mid = [(a + b) / 2 for a, b in B]
    for a, n in (("SUM", "Sum"), ("SUMX", "Sum, limit grows"), ("IDX", "Idx"), ("GREP", "Grep")):
        band(ax, mid, (N if a in N else R["longer"])[a]["blocks"], col[a], mark[a], n)      # Idx, Grep: all 53 runs
        ax.plot(mid, [1 - np.mean(P[a]["step"][x - 1:y]) for x, y in B], color=col[a], ls=":", lw=1.1)
    ax.axvline(24.5, color=S.INK2, lw=0.6, ls="--"); ax.set_ylim(0, 1.03); ax.set_xticks([1, 24, 48, 68]); ax.set_xlabel("step"); ax.set_ylabel("share of wrong steps"); ax.set_title("(a) Complete runs")
    ax = axs[1]; Q = R["equal_context"]["accuracy"]
    for a, bs in (("SUM1", (1500, 3000, 7800)), ("GREP", (1500, 3000, 7800)), ("IDX", (1500,))):
        c, h = [Q[f"{a} {b}"]["32"] for b in bs], a.strip("1"); x = [8900] if a == "IDX" else [b * 0.94 for b in bs] if a == "GREP" else bs
        ax.errorbar(x, [v["mean"] for v in c], yerr=[[v["mean"] - v["lo"] for v in c], [v["hi"] - v["mean"] for v in c]], color=col[h], marker=mark[h], mec="white", mew=0.7, elinewidth=0.9)
    ax.set_xscale("log"); ax.set_xticks([1500, 3000, 7800], ["1500", "3000", "7800"]); ax.minorticks_off(); ax.set_xlim(1200, 10500); ax.set_ylim(0, 1.03)
    ax.set_xlabel("characters of memory"); ax.set_ylabel("share of answers correct"); ax.set_title("(b) Single questions, $K=32$")
    ax = axs[2]
    for f0, c, ls in (("4", "#b5b5b0", "-"), ("8", "#8c8c87", "--"), ("16", "#5f5f5b", "-."), ("32", S.INK, "-")):
        cv = R["quiet"][f0]["curve"]; ax.plot(range(29), [v["mean"] for v in cv], color=c, ls=ls, lw=1.6, label=f"start after {f0}")
    ax.fill_between(range(29), [v["lo"] for v in cv], [v["hi"] for v in cv], color=S.INK, alpha=0.10, lw=0)
    ax.set_ylim(0, 1.03); ax.set_xticks([0, 7, 14, 21, 28]); ax.set_xlabel("further compactions"); ax.set_ylabel("share of facts kept"); ax.set_title("(c) No new facts"); ax.legend(loc="lower left", fontsize=6)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); fig.savefig(FIG / "claude_long.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in (probe_fig, isolation_fig, routing_fig, ladder_fig, scaling_fig, mechanism_fig, effort_fig, e2e_fig, long_fig):
        if len(sys.argv) < 2 or f.__name__[:-4] in sys.argv[1:]:
            f(); print("wrote", f.__name__)
