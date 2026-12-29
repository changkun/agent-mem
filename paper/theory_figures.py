"""Figures that show what the theorems say. All curves are computed from the formulas in sections/theory.tex; there is no data in them.
Usage: python3 theory_figures.py"""
import math, pathlib
import numpy as np
from figstyle import use, BLUE, ORANGE, AQUA, GREEN, VIOLET, INK, INK2, GRID
plt = use()
OUT = pathlib.Path(__file__).parent / "figures"
SKY = "#a9cdf5"; GREY = "#c9c9c9"


def note(ax, x, y, s, **k):
    ax.annotate(s, (x, y), fontsize=7, **{"va": "center", "color": INK, **k})


def forget():
    f, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(6.5, 5.0), constrained_layout=True)
    # (a) theorem 1: outcomes of one access
    r, x, q = .9, .02, .85; ad = 1 - r - x; k = np.arange(0, 41); L = (1 - r ** k) / (1 - r)
    parts = [r ** k, q * ad * L, (1 - q) * ad * L, x * L]
    a.stackplot(k, parts, colors=[BLUE, SKY, GREY, ORANGE], edgecolor="white", linewidth=.8)
    fl = q * ad / (ad + x); a.plot([0, 40], [fl, fl], color=INK, lw=1, ls="--")
    note(a, 1, .2, "in the summary", color="white"); note(a, 17, .42, "missing, found by a lookup", ha="left"); note(a, 39, .745, "missing, not found", ha="right"); note(a, 39, .905, "wrong value in the summary", ha="right")
    note(a, 39.5, fl - .045, r"lower limit $\tilde q$", ha="right")
    a.set(title="(a) Success falls to a limit, not to zero", xlabel="compactions since the fact was new, $k$", ylabel="share of accesses", xlim=(0, 40), ylim=(0, 1)); a.grid(False)
    # (b) theorem 2: conservation
    N = np.linspace(1, 400, 400)
    for cap, col, xx, yy in ((70, BLUE, 180, .47), (150, ORANGE, 225, .76)):
        b.plot(N, np.minimum(1, cap / N), color=col); note(b, xx, yy, f"room for {cap}", ha="left")
    b.set(title="(b) The summary holds a fixed number of facts", xlabel="facts seen so far, $N$", ylabel="share of facts held", ylim=(0, 1.05), xlim=(0, 400))
    # (c) theorem 3: cadence
    cc = np.array([1, 2, 4, 8, 16, 32])
    for y, col in ((.5, BLUE), (1, ORANGE), (2, AQUA)):
        c.plot(cc, (1 + y / cc) ** -cc, "o-", color=col, ms=4); c.plot([1, 32], [math.exp(-y)] * 2, color=col, lw=.9, ls=":")
        note(c, 35, (1 + y / 32) ** -32., {.5: "half the capacity", 1: "the capacity", 2: "twice the capacity"}[y], ha="left")
    c.set_xscale("log", base=2); c.set_xticks(cc, [str(v) for v in cc]); c.minorticks_off()
    c.set(title="(c) More compactions cost an old fact little", xlabel="compactions for the same new information", ylabel="chance that an old fact stays", ylim=(0, .8), xlim=(.9, 210))
    note(c, 35, .72, "new information:", ha="left", color=INK2)
    # (d) theorem 6: lag
    t = np.arange(0, 61); q0, r = .8, .9; om = .8
    ret = lambda w: np.array([np.dot(w[:i + 1], r ** np.arange(i + 1)) / w[:i + 1].sum() for i in t])
    G, U = ret(om ** t), ret(np.ones(61)); qn = q0 * (t + 1.) ** -.15
    for S, col, lab, yy in ((q0 + (1 - q0) * G, BLUE, "mostly recent facts needed", .035), (q0 + (1 - q0) * U, ORANGE, "all facts equally needed", .115), (qn + (1 - qn) * U, AQUA, "same, and lookups\nget worse", .345)):
        d.plot(t, 1 - S, color=col); note(d, 60, yy, lab, ha="right")
    d.set(title="(d) The failure rate levels off", xlabel="compactions in the run", ylabel="failure rate of an access", ylim=(0, .5), xlim=(0, 60))
    f.savefig(OUT / "theory_forget.pdf"); plt.close(f)


def runs():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    n = np.unique(np.logspace(0, 3, 200).astype(int)); Jm, om = 20, .9; g = math.log(1 / .95, 10)
    a.plot(n, np.ones(len(n)), color=AQUA); a.plot(n, n ** -g, color=VIOLET); a.plot(n, (1 - om ** np.minimum(Jm, n)) / (1 - om ** n), color=ORANGE, ls="--"); a.plot(n, np.minimum(1, Jm / n), color=ORANGE)
    note(a, 1.2, 1.05, "text search, exact key known"); note(a, 1.2, .90, "index of indexes"); note(a, 900, .75, "index of 20 newest files,\nrecent facts needed", ha="right"); note(a, 21, .35, "index of 20 files,\nall equally needed", ha="right")
    a.set_xscale("log"); a.set(title="(a) The index decides", xlabel="files in the store, $n$", ylabel="success of a lookup", ylim=(0, 1.1), xlim=(1, 1000))
    T = np.arange(0, 101); P = lambda h: np.concatenate([[1], np.cumprod(1 - h)])[:101]; t = np.arange(100)
    for h, col, lab, xy in ((1 / (t + 3.) ** 2, AQUA, "falling failure rate", (98, .73)), (np.full(100, .02), BLUE, "constant failure rate", (98, .32)), (.002 * t, ORANGE, "rising\nfailure rate", (27, .22))):
        y = P(h); b.plot(T, y, color=col); note(b, *xy, lab, ha="right")
        if y[-1] < .5:
            i = np.where(y >= .5)[0][-1]; b.plot([i], [y[i]], "o", color=col, ms=5, mec="white")
    b.plot([0, 100], [.5, .5], color=INK2, lw=.9, ls=":"); note(b, 98, .54, "target", ha="right", color=INK2)
    b.set(title="(b) When a horizon is finite", xlabel="steps, $T$", ylabel="runs without an error", ylim=(0, 1.1), xlim=(0, 100))
    f.savefig(OUT / "theory_runs.pdf"); plt.close(f)


def harness():
    f, (c, a, b) = plt.subplots(1, 3, figsize=(6.5, 2.5), constrained_layout=True)
    m = np.arange(1, 11); q = .5
    for y, col, lab in ((1 - .5 ** m, AQUA, "every error noticed"), (.9 * (1 - .5 ** m), VIOLET, "10% of facts\nnot in the store"), (.5 / .6 * (1 - .4 ** m), ORANGE, "10% of tries wrong\nand not noticed")):
        c.plot(m, y, "o-", color=col, ms=3.5, label=lab)
    c.legend(loc="lower right"); c.set_xticks([1, 4, 7, 10])
    c.set(title="(a) What retries reach", xlabel="tries, $m$", ylabel="success of a step", ylim=(.1, 1.05), xlim=(.5, 10.5))
    L = np.logspace(math.log10(6), math.log10(400), 200); h0, be, l = .002, 2e-4, .2; Ls = math.sqrt(2 * l / be)
    a.plot(L, h0 + be * L / 2 + l / L, color=BLUE); a.plot(L, be * L / 2, color=INK2, lw=1, ls="--"); a.plot(L, l / L, color=INK2, lw=1, ls=":")
    a.plot([Ls], [h0 + math.sqrt(2 * be * l)], "o", color=BLUE, mec="white"); note(a, Ls, .0145, "$L^*$", ha="center"); note(a, 370, .0065, "full\ncontext", ha="right", color=INK2); note(a, 6.4, .0042, "compactions", color=INK2)
    a.set_xscale("log"); a.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"]); a.minorticks_off()
    a.set(title="(b) A best cycle length", xlabel="steps between compactions, $L$", ylabel="failure rate per step", ylim=(0, .04), xlim=(6, 400))
    for v, col, lab, xy in ((.3, ORANGE, "30% of errors caught", (39, .63)), (.6, BLUE, "60% of errors caught", (39, .08))):
        x = [0.]
        for _ in range(40):
            x.append((1 - v) * (1 - .99 * (1 - x[-1]) ** 2))
        b.plot(range(41), x, color=col); note(b, *xy, lab, ha="right")
    b.set(title="(c) Errors can spread", xlabel="rounds of writing back", ylabel="share of wrong facts", ylim=(0, .8), xlim=(0, 40))
    f.savefig(OUT / "theory_harness.pdf"); plt.close(f)


def weak():
    f, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.35), constrained_layout=True, width_ratios=[1.25, 1, 1])
    A, be, q = .5, .2, .75; E = be * (1 - A); parts = [("right from the context", A, BLUE, "$A$"), ("gap noticed, lookup right", q * (1 - A - E), SKY, "$q(1-A-E)$"), ("gap noticed, lookup fails", (1 - q) * (1 - A - E), GREY, ""), ("wrong, not noticed", E, ORANGE, "$E$")]
    y = 0
    for lab, h, col, sym in parts:
        a.bar([0], [h], bottom=y, width=.8, color=col, edgecolor="white", linewidth=1.5); note(a, .5, y + h / 2, lab + (("  " if "wrong" in lab else "\n") + sym if sym else "")); y += h
    a.annotate("", (-.52, 0), (-.52, A + q * (1 - A - E)), arrowprops=dict(arrowstyle="<->", lw=.9, color=INK2)); note(a, -.6, .4, "success $S$", rotation=90, ha="right")
    a.set(title="(a) One access", xlim=(-.95, 2.6), ylim=(0, 1), xticks=[], yticks=[]); a.grid(False); [s.set_visible(False) for s in a.spines.values()]
    sp = np.zeros((10, 15)); co = np.zeros((10, 15))
    for t in range(15):
        sp[(2 * t) % 10, t] = sp[(2 * t + 1) % 10, t] = 1
    co[8:, :] = 1
    for ax, M, ti in ((b, sp, "(b) Errors spread out"), (c, co, "(c) Errors in the same runs")):
        for i in range(10):
            for t in range(15):
                ax.add_patch(plt.Rectangle((t + .08, i + .08), .84, .84, color=ORANGE if M[i, t] else "#dbe9fb", lw=0))
        ax.set(title=ti, xlim=(0, 15), ylim=(10, 0), xticks=[], yticks=[], xlabel=f"15 steps\n{int((M.sum(1) == 0).sum())} of 10 runs have no error"); ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
    b.set_ylabel("10 runs")
    f.savefig(OUT / "theory_weak.pdf"); plt.close(f)


forget(); runs(); harness(); weak()
