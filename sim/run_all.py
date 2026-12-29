"""Run every experiment, write results/*.csv, results/summary.json and figures.

python3 sim/run_all.py            all experiments
python3 sim/run_all.py E3 E5      a subset (the summary keeps the others)

Every experiment returns a dict with a list of checks. A check has the claim
name, the prediction, the observation, the error and held = True or False.
source is "spec" for a claim of docs/SPEC.md and "ext" for a correction or an
extension found with the simulator.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import agentsim as S  # noqa: E402
import theory as Th  # noqa: E402
from agentsim import HARNESSES, Harness, Model, Stress, Task, replace, simulate  # noqa: E402

RES = HERE / "results"
FIG = ROOT / "paper" / "figures"
_spec = importlib.util.spec_from_file_location("figstyle", ROOT / "paper" / "figstyle.py")
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)
plt = fs.use()
COL = dict(fs.HARNESS_COLOR, HIER=fs.VIOLET)
MARK = dict(fs.HARNESS_MARK, HIER="X")
COL["GREP+V"], MARK["GREP+V"] = fs.GREEN, "*"
POOL = None


# --------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - w, c + w


def emp_survival(t_fail, T):
    """P(T) = share of replicates with no failure in steps 0..T-1."""
    s = np.sort(t_fail)
    return 1 - np.searchsorted(s, np.arange(T + 1), side="left") / len(s)


def dkw(R):
    return 1.358 / np.sqrt(R)


def sim_horizon(t_fail, tau=0.5):
    """Largest T with P(T) >= tau and a 95% interval from order statistics."""
    s = np.sort(t_fail)
    n = len(s)
    k = int(np.floor(n * (1 - tau)))
    lo, hi = stats.binom.ppf([0.025, 0.975], n, 1 - tau).astype(int)
    return float(s[min(k, n - 1)]), float(s[max(lo - 1, 0)]), float(s[min(hi, n - 1)])


def zgof(k, n, p):
    """Pearson statistic of binomial counts against fixed probabilities."""
    k, n, p = map(lambda x: np.asarray(x, float), (k, n, p))
    ok = (n * p > 5) & (n * (1 - p) > 5)
    z2 = (k - n * p)[ok] ** 2 / (n * p * (1 - p))[ok]
    return float(z2.sum()), int(ok.sum()), float(stats.chi2.sf(z2.sum(), ok.sum()))


def check(claim, prediction, observed, held, source="spec", error=None, note=""):
    return dict(claim=claim, prediction=prediction, observed=observed,
                held=bool(held), source=source,
                error=None if error is None else float(error), note=note)


def _job(kw):
    return simulate(**kw)


def pmap(jobs, fn=_job):
    return POOL.map(fn, jobs, chunksize=1)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"sim_{name}.pdf")
    plt.close(fig)


def csv(df, name):
    pd.DataFrame(df).to_csv(RES / f"{name}.csv", index=False, float_format="%.6g")


# --------------------------------------------------------------- E1
def E1():
    """R1, R2, R7: floor of S(k), saturation of the hazard, budgeted summaries."""
    out, rows = [], []
    base = Model(r=0.85, cx=0.10, u=0.2)
    arms = [("SUM", HARNESSES["SUM"], base),
            ("GREP", HARNESSES["GREP"], replace(base, pkey=0.97)),
            ("GREP low q", HARNESSES["GREP"], replace(base, pkey=0.60))]
    lags = [("geometric", dict(lag="geom", lagpar=1 / 30)),
            ("uniform", dict(lag="uniform")),
            ("power 1.2", dict(lag="power", lagpar=1.2))]
    jobs = [dict(h=h, mod=m, task=Task(T=1800, **lg), R=3000, seed=100 + 10 * i + j,
                 stop_at_failure=False)
            for i, (_, h, m) in enumerate(arms) for j, (_, lg) in enumerate(lags)]
    res = pmap(jobs)

    # (a) S(k) by age, from the runs with uniform lag
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axs[0]
    for i, (nm, h, m) in enumerate(arms):
        r = res[3 * i + 1]
        k = np.arange(41)
        n, ok = r.age_n[k], r.age_ok[k]
        q = 0.0 if h.index == "none" else m.pkey
        th = Th.S_R2(k, m.r, m.cx, q)
        lo, hi = wilson(ok, n)
        chi, dof, p = zgof(ok, n, th)
        err = np.abs(ok / n - th).max()
        cover = np.mean((th >= lo) & (th <= hi))
        for a in k:
            rows.append(dict(arm=nm, k=a, n=n[a], S=ok[a] / n[a], lo=lo[a], hi=hi[a],
                             R2=th[a]))
        out.append(check("R2 S(k)", f"{nm}: qt+(1-qt)r^k, floor {q * .9:.3f}",
                         f"max error {err:.4f}, chi2 {chi:.0f} on {dof}, p={p:.2f}, "
                         f"{100 * cover:.0f}% of points in the 95% interval",
                         p > 0.01, error=err))
        key = nm.split()[0]
        kw = dict(color=COL[key], ls="none", ms=3.6, marker=MARK[key])
        if "low" in nm:
            kw["mfc"] = "white"
        ax.plot(k[::2], (ok / n)[::2], label=f"{nm}, q={q:g}", **kw)
        ax.plot(k, th, color=COL[key], lw=1)
    ax.set(xlabel="age k (compactions)", ylabel="success of one access S(k)",
           ylim=(-0.02, 1.02), title="Access success falls to a floor")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.38))
    csv(rows, "e1a_access_by_age")

    # (b) hazard against K
    rows = []
    ax = axs[1]
    style = {"geometric": "-", "uniform": "--", "power 1.2": ":"}
    for i, (nm, h, m) in enumerate(arms[:2]):
        for j, (lname, lg) in enumerate(lags):
            r = res[3 * i + j]
            task = jobs[3 * i + j]["task"]
            hz, Kt = Th.hazard_curve(h, m, task)
            Kmax = Kt.max() - 1
            k = np.arange(Kmax)
            n, f = r.K_steps[k], r.K_fails[k]
            th = np.array([hz[Kt == a].mean() for a in k])
            q = 0.0 if h.index == "none" else m.pkey
            lim = 1 - (1 - task.pneed * (1 - q * (1 - m.cx))) ** task.d
            err = np.abs(f / n - th)[1:].max()
            late = k >= Kmax // 2
            w = n[late] / (f[late] / n[late] + 1e-9)
            c, cov = np.polyfit(k[late], (f / n)[late], 1, w=np.sqrt(w), cov="unscaled")
            sl, se = c[0], np.sqrt(cov[0, 0])
            growth = sl * late.sum() / (f[late].sum() / n[late].sum())
            for a in k:
                rows.append(dict(arm=nm, lag=lname, K=a, steps=n[a], hazard=f[a] / n[a],
                                 theory=th[a], limit=lim))
            out.append(check(
                "R7/C3 hazard saturates", f"{nm}, {lname} lag: limit {lim:.4f}",
                f"max error {err:.4f}; late half grows {100 * growth:.1f}% "
                f"(slope {sl:.1e} +- {1.96 * se:.1e})",
                err < 0.006 and (lname != "geometric" or abs(sl) < 3 * se), error=err))
            ax.plot(k, f / n, color=COL[nm], ls="none", marker=MARK[nm], ms=2.5,
                    markevery=(j, 3))
            ax.plot(k, th, color=COL[nm], ls=style[lname], lw=1.2,
                    label=f"{nm}, {lname}")
        ax.axhline(lim, color=fs.INK2, lw=0.6)
        ax.text(0, lim + 0.002, f"limit {nm}", fontsize=6.5, color=fs.INK2, va="bottom")
    ax.set(xlabel="compactions so far K", ylabel="failure rate per step",
           title="The hazard levels off", ylim=(0, 0.235))
    ax.legend(ncol=2, loc="center right", bbox_to_anchor=(1.03, 0.44), fontsize=6.3,
              handlelength=2.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "e1_floor")
    csv(rows, "e1b_hazard_by_K")

    # (c) R7: geometric in steps is not geometric in compactions
    rows = []
    for r_ in (0.5, 0.8, 0.95):
        for mean_lag in (10, 30, 100):
            t = Task(T=1500, d=1, pneed=0.2, c=0, lagpar=1 / mean_lag)
            rs = simulate(HARNESSES["SUM"], Model(r=r_, cx=0), t, R=1500, seed=7,
                          stop_at_failure=False)
            f, n = rs.t_f[1000:].sum(), rs.t_n[1000:].sum()
            obs = f / n / t.pneed
            L = 22
            om = (1 - t.lagpar) ** L
            rows.append(dict(r=r_, mean_lag=mean_lag, L=L, loss_sim=obs,
                             se=np.sqrt(f) / n / t.pneed, loss_R7=1 - Th.R7(r_, om),
                             loss_phase=1 - Th.R7_phase(r_, t.lagpar, L)))
    d = pd.DataFrame(rows)
    csv(d, "e1c_lag_law")
    e7, ep = np.abs(d.loss_R7 / d.loss_sim - 1), np.abs(d.loss_phase / d.loss_sim - 1)
    out.append(check("R7 used with lag in steps",
                     "loss = 1-(1-w)/(1-w r) with w=(1-1/lag)^L",
                     f"relative error {100 * e7.min():.0f}% to {100 * e7.max():.0f}%; "
                     f"sign of error (R7-sim): {'+' if (d.loss_R7 > d.loss_sim).all() else 'mixed'}",
                     e7.max() < 0.05, error=e7.max(),
                     note="R7 needs the age to be geometric in compactions. A lag that is "
                          "geometric in steps gives a different weight to age 0."))
    out.append(check("R7 with phase average", "R7_phase in theory.py",
                     f"relative error at most {100 * ep.max():.1f}%", ep.max() < 0.05,
                     "ext", ep.max()))

    # (d) hard summary budget: where r comes from, and recursive against rebuild
    rng = np.random.default_rng(11)
    cap, per, cyc = 60, 20, 30
    rec, coh = S.budget_probe(rng, cap, per, cyc, 1500, "recursive")
    reb, _ = S.budget_probe(rng, cap, per, cyc, 1500, "rebuild")
    k = np.arange(1, cyc + 1)
    pr, pb = rec[1:, 0] / rec[1:, 1], reb[1:, 0] / reb[1:, 1]
    r_eff = cap / (cap + per)
    young = k <= cyc - cap // per - 1
    err = np.abs(pr - r_eff ** k)[young].max()
    csv(dict(age=k, recursive=pr, rebuild=pb, geometric=r_eff ** k), "e1d_budget")
    out.append(check("R1 from a budget",
                     f"recursive summary with {cap} slots and {per} new facts per cycle "
                     f"has r={r_eff:.3f}", f"max error {err:.4f}", err < 0.015, "ext", err))
    out.append(check("K1' mean recall under uniform demand",
                     f"both modes keep {cap}/{per * cyc} = {cap / per / cyc:.3f}",
                     f"recursive {pr.mean():.4f}, rebuild {pb.mean():.4f}",
                     abs(pr.mean() - pb.mean()) < 2e-3, "ext", abs(pr.mean() - pb.mean())))
    w = 0.5 ** k
    w /= w.sum()
    out.append(check("rebuild is better than recursive (common belief)",
                     "rebuild gives higher recall",
                     f"under recent demand (weight 2^-k): recursive {(w * pr).sum():.3f}, "
                     f"rebuild {(w * pb).sum():.3f}", (w * pb).sum() > (w * pr).sum(), "ext",
                     note="Not a claim of the spec. It fails for recall. Rebuild still "
                          "avoids the build-up of corrupt values."))
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.plot(k, pr, color=COL["SUM"], marker="o", ms=3, ls="none", label="recursive summary")
    ax.plot(k, r_eff ** k, color=COL["SUM"], lw=1, label=f"{r_eff:.2f}^k")
    ax.plot(k, pb, color=COL["REBUILD"], marker="P", ms=3.5, lw=1, label="rebuild from log")
    ax.set(xlabel="age k (compactions)", ylabel="recall from the summary",
           title="Same budget, same mean recall", ylim=(0, 1))
    ax.legend()
    save(fig, "e1_budget")

    # (e) selection: the hazard given success is not the hazard of a fresh access
    t = Task(T=400, d=2, pneed=1.0)
    m = Model(r=0.97, cx=0)
    a = simulate(HARNESSES["SUM"], m, t, R=20000, seed=5, stop_at_failure=False)
    P = emp_survival(a.t_fail, t.T)
    Pm = Th.survival(a.t_f / a.t_n)
    tt = np.arange(30, 90)
    hm = a.t_f[tt].sum() / a.t_n[tt].sum()
    hc = a.t_fc[tt].sum() / a.t_nc[tt].sum()
    csv(dict(T=np.arange(t.T + 1), survival=P, product_of_marginal=Pm), "e1e_selection")
    i = np.abs(P - Pm).argmax()
    out.append(check("P(T)=prod(1-h_t) with h_t of a fresh access",
                     f"marginal rate {hm:.4f} at steps 30 to 90",
                     f"rate given no earlier failure {hc:.4f}; max gap in P(T) "
                     f"{np.abs(P - Pm).max():.3f} at T={i} (sim above)",
                     np.abs(P - Pm).max() < dkw(a.R), error=np.abs(P - Pm).max(),
                     note="Facts are read twice on average here. Success so far selects "
                          "facts that are intact. The product form is too pessimistic "
                          "unless every access is to a fresh fact."))
    return dict(checks=out)


# --------------------------------------------------------------- E2
def _geom_fit(cnt, N, kfit):
    """Maximum likelihood rate of a geometric law from survival counts 0..kfit."""
    deaths = N - cnt[kfit]
    exposure = cnt[:kfit].sum()
    return 1 - deaths / exposure


def E2():
    """R5, R6: mixtures decelerate. Error of a geometric extrapolation."""
    out, rows = [], []
    rng = np.random.default_rng(21)
    mixes = {
        "three classes": ([0.5, 0.9, 0.995], [0.3, 0.4, 0.3]),
        "mild": ([0.85, 0.95], [0.5, 0.5]),
        "one class": ([0.9], [1.0]),
    }
    N, Kmax = 20000, 60
    k = np.arange(Kmax + 1)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for nm, (rt, wt) in mixes.items():
        cnt = S.retention_probe(rng, rt, wt, N, Kmax)
        phi = cnt / N
        th = Th.mix_phi(k, rt, wt)
        err = np.abs(phi - th).max()
        lc = th[1:-1] ** 2 <= th[:-2] * th[2:] + 1e-12
        hz1 = 1 - cnt[1] / cnt[0]
        hzl = 1 - (cnt[40] / cnt[20]) ** (1 / 20)
        out.append(check("R5 mixture", f"{nm}: sum w r^k, log-convex",
                         f"max error {err:.4f}; loss per compaction {hz1:.3f} at the first, "
                         f"{hzl:.4f} between 20 and 40", err < 1.63 / np.sqrt(N) and lc.all(),
                         error=err))
        for kf in (3, 5, 10):
            g = _geom_fit(cnt, N, kf)
            for K in (20, 40, 60):
                rows.append(dict(mix=nm, fit_to=kf, r_fit=g, k=K, true=phi[K],
                                 predicted=g ** K, error=g ** K - phi[K],
                                 ratio=phi[K] / g ** K))
        if nm == "three classes":
            ax = axs[0]
            ax.plot(k[::3], phi[::3], "o", color=fs.BLUE, ms=3.5, label="simulated recall")
            ax.plot(k, th, color=fs.BLUE, lw=1, label="mixture (R5)")
            for kf, c in ((3, fs.ORANGE), (5, fs.MAGENTA), (10, fs.VIOLET)):
                ax.plot(k, _geom_fit(cnt, N, kf) ** k, color=c, lw=1.2, ls="--",
                        label=f"geometric fit, k up to {kf}")
            ax.set(xlabel="age k (compactions)", ylabel="recall from the summary",
                   ylim=(0, 1), title="Mixed facts: the fit is too low")
            ax.legend()
    d = pd.DataFrame(rows)
    x = d[(d.mix == "three classes") & (d.k == 40)]
    out.append(check("R1 with one rate, fitted early and used late, on mixed facts",
                     "recall at k=40 from the fit to k<=5: "
                     f"{x[x.fit_to == 5].predicted.iloc[0]:.3f}",
                     f"simulated {x.true.iloc[0]:.3f}, factor "
                     f"{x[x.fit_to == 5].ratio.iloc[0]:.0f} too low", False,
                     error=-x[x.fit_to == 5].error.iloc[0],
                     note="Expected by R5. The fit underestimates."))

    # a hard budget bends the curve the other way
    cap, per, cyc = 200, 20, 30
    _, coh = S.budget_probe(rng, cap, per, cyc, 3000, "recursive")
    g = (coh[5]) ** (1 / 5)
    g12 = coh[12] ** (1 / 12)
    ks = np.arange(cyc + 1)
    lcviol = coh[1:-1] ** 2 - coh[:-2] * coh[2:]
    for a in ks:
        rows.append(dict(mix="hard budget", fit_to=12, r_fit=g12, k=a, true=coh[a],
                         predicted=g12 ** a, error=g12 ** a - coh[a],
                         ratio=coh[a] / g12 ** a))
    csv(rows, "e2_extrapolation")
    out.append(check("R5 for a summary that fills up", "log-convex: loss slows down",
                     f"recall {coh[5]:.3f} after 5, {coh[12]:.3f} after 12, {coh[30]:.3f} after "
                     f"30; largest log-concavity gap {lcviol.max():.4f}",
                     lcviol.max() < 1e-3, error=lcviol.max(),
                     note="R5 needs a rate per fact that is constant in time. A summary with "
                          "free room loses nothing until it is full. Then a fit from early "
                          f"compactions is too high: fit to k<=12 gives {g12 ** 30:.3f} at k=30."))
    ax = axs[1]
    ax.plot(ks, coh, "o", color=fs.BLUE, ms=3.5, label="simulated recall, first facts")
    ax.plot(ks, np.where(ks * per <= cap, 1, (cap / (cap + per)) ** (ks - cap / per)),
            color=fs.BLUE, lw=1, label="lossless, then geometric")
    ax.plot(ks, g ** ks, color=fs.MAGENTA, ls="--", lw=1.2, label="geometric fit, k up to 5")
    ax.plot(ks, g12 ** ks, color=fs.VIOLET, ls="--", lw=1.2, label="geometric fit, k up to 12")
    ax.set(xlabel="age k (compactions)", ylabel="recall from the summary", ylim=(0, 1.03),
           title="Fixed budget: the fit is too high")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "e2_extrapolation")

    # how many probes are needed to see the deceleration
    rows = []
    rt, wt = mixes["three classes"]
    for nm in ("three classes", "mild"):
        rt, wt = mixes[nm]
        for n in (50, 100, 200, 400, 800, 1600):
            hit = 0
            for _ in range(400):
                c = S.retention_probe(rng, rt, wt, n, 10)
                e1, d1 = c[:3].sum(), c[0] - c[3]
                e2, d2 = c[3:10].sum(), c[3] - c[10]
                if e2 == 0 or d1 + d2 == 0:
                    continue
                p = (d1 + d2) / (e1 + e2)
                z = (d1 / e1 - d2 / e2) / np.sqrt(p * (1 - p) * (1 / e1 + 1 / e2))
                hit += z > 1.645
            rows.append(dict(mix=nm, facts=n, power=hit / 400))
    csv(rows, "e2_power")
    p = pd.DataFrame(rows)
    need = {nm: int(g_[g_.power >= 0.8].facts.min()) if (g_.power >= 0.8).any() else None
            for nm, g_ in p.groupby("mix")}
    out.append(check("detecting R5 with probes up to k=10", "one-sided test, level 0.05",
                     f"facts needed for power 0.8: {need}", True, "ext"))
    return dict(checks=out, facts_for_power_80=need)


# --------------------------------------------------------------- E3
def _vec(args):
    seed, n, kind = args
    rng = np.random.default_rng(seed)
    tot = ok = 0
    if kind == "topic":
        depth = int(round(np.log(n) / np.log(8)))
        for _ in range(12):
            ok += S.topic_tree_success(rng, 1000, 8, depth).sum()
            tot += 1000
        return ok, tot
    per = min(1000, 2 * n)                # many small stores, few large ones
    for _ in range(30000 // per):
        vs = S.VectorStore(rng, n)
        q = rng.integers(0, n, per)
        r = vs.flat(q) if kind == "flat" else vs.tree(q, 8)
        ok += r.sum()
        tot += per
    return ok, tot


def E3():
    """K2 to K5: success against store size and horizon against window size."""
    out, rows = [], []
    ns = 2 ** np.arange(1, 13)
    nt = np.array([8, 64, 512, 4096])
    jobs = [(300 + i, int(n), "flat") for i, n in enumerate(ns)]
    jobs += [(330 + i, int(n), "topic") for i, n in enumerate(nt)]
    jobs += [(340 + i, int(n), "chrono") for i, n in enumerate(nt)]
    r = pmap(jobs, _vec)
    fl = np.array(r[:len(ns)], float)
    tp = np.array(r[len(ns):len(ns) + 4], float)
    ch = np.array(r[len(ns) + 4:], float)
    qf = fl[:, 0] / fl[:, 1]
    # d' is calibrated on n=2 only; every other n is a held-out prediction
    dp = np.sqrt(2) * stats.norm.ppf(qf[0])
    pf = Th.q_flat(ns, dp)
    e = qf - pf
    mu, sd = Th.vector_dprime(48, 1.0, 1.0)
    pg = Th.q_flat(ns, mu, sd)
    p_hop = tp[0, 0] / tp[0, 1]
    gam = np.log(1 / p_hop) / np.log(8)
    ph = nt ** -gam
    qt, qc = tp[:, 0] / tp[:, 1], ch[:, 0] / ch[:, 1]
    rng = np.random.default_rng(33)
    M = 40000
    ng = np.concatenate([[1], ns])

    def direct(h, m, n):
        o, _ = S.lookup(rng, np.full(M, n), h, m)
        return (o == S.OK).mean()

    m1 = Model(pkey=1.0, u=0.2, dprime=99)
    gr = {kp: np.array([direct(replace(HARNESSES["GREP"], kappa=kp), m1, n) for n in ng])
          for kp in (0.0, 1e-3, 1e-2)}
    bi = {mo: np.array([direct(replace(HARNESSES["BIDX"], m_open=mo), m1, n) for n in ng])
          for mo in (1, 4)}
    for a, q, th, nm in ((ns, qf, pg, "IDX flat vectors"), (nt, qt, ph, "HIER topic tree"),
                         (nt, qc, ph, "HIER chronological tree")):
        for x, y, z in zip(a, q, th):
            rows.append(dict(index=nm, n=x, q=y, theory=z))
    for kp in gr:
        for x, y in zip(ng, gr[kp]):
            rows.append(dict(index=f"GREP kappa={kp:g}", n=x, q=y,
                             theory=float(Th.q_grep(x, 1, kp))))
    for mo in bi:
        for x, y in zip(ng, bi[mo]):
            rows.append(dict(index=f"BIDX J=16 m={mo}", n=x, q=y,
                             theory=float(Th.q_bounded(x, 16, mo))))
    csv(rows, "e3_success_by_n")
    df = pd.DataFrame(rows)
    out.append(check("C2 flat index (equal-variance detection model)",
                     f"q(n) from d'={dp:.2f} fitted at n=2: q(4096)={pf[-1]:.3f}",
                     f"q(4096)={qf[-1]:.3f}; max error {np.abs(e).max():.3f}, sign "
                     f"{'sim higher' if e[np.abs(e).argmax()] > 0 else 'sim lower'}",
                     np.abs(e).max() < 0.03, "ext", np.abs(e).max(),
                     note="q(n) falls slowly, about with sqrt(ln n), not as a power of n."))
    out.append(check("C2 flat index, score law from the vector geometry",
                     f"d'={mu:.2f}, sd={sd:.2f}, no fitted parameter: q(4096)={pg[-1]:.3f}",
                     f"max error {np.abs(qf - pg).max():.3f}", np.abs(qf - pg).max() < 0.02,
                     "ext", np.abs(qf - pg).max()))
    out.append(check("K4 topic tree", f"n^-gamma, gamma={gam:.4f} from one hop",
                     f"q(4096)={qt[-1]:.3f} against {ph[-1]:.3f}; max error "
                     f"{np.abs(qt - ph).max():.4f}", np.abs(qt - ph).max() < 0.015,
                     error=np.abs(qt - ph).max()))
    out.append(check("K4 chronological tree with mean labels", f"n^-{gam:.4f}",
                     f"q(64)={qc[1]:.3f}, q(512)={qc[2]:.3f}, q(4096)={qc[3]:.3f}; K4 says "
                     f"{ph[1]:.3f}, {ph[2]:.3f}, {ph[3]:.3f}",
                     np.abs(qc - ph).max() < 0.015, error=np.abs(qc - ph).max(),
                     note="K4 needs the same hop success at every level. A label that "
                          "averages unrelated children carries less signal near the root."))
    out.append(check("K4 against a flat index", "a tree is no worse than a flat index",
                     f"topic tree {qt[-1]:.3f}, flat {qf[-1]:.3f}, chronological tree "
                     f"{qc[-1]:.3f} at n=4096", qt[-1] >= qf[-1], "ext",
                     note="The topic tree has new label information at every level, so it beats "
                          "the flat index. A tree whose labels only average the leaves has no new "
                          "information and is far worse than the flat index."))
    kb = np.array([df[(df["index"] == f"BIDX J=16 m={mo}")].eval("q-theory").max()
                   for mo in bi])
    se = 0.5 / np.sqrt(M)
    out.append(check("K3 reach bound", "q <= min(1, J m/n)",
                     f"largest excess {kb.max():.4f} (3 s.e. = {3 * se:.4f})",
                     kb.max() < 3 * se, error=max(kb.max(), 0)))
    out.append(check("K5 exact key", "q(n)=1 for every n", f"min q = {gr[0.0].min():.4f}",
                     gr[0.0].min() == 1.0, error=1 - gr[0.0].min()))
    e2 = np.abs(gr[1e-2] - Th.q_grep(ng, 1, 1e-2)).max()
    out.append(check("K5 with key collisions kappa", "flat in n (spec needs an injective key)",
                     f"kappa=0.01: q(4096)={gr[1e-2][-1]:.3f}; kappa=0.001: "
                     f"{gr[1e-3][-1]:.3f}", False, error=1 - gr[1e-2][-1],
                     note="C2 returns once n*kappa is near 1. Then q is about 1/(n kappa)."))
    out.append(check("q=(1-(1-kappa)^n)/(n kappa)", "collision formula",
                     f"max error {e2:.4f}", e2 < 0.01, "ext", e2))

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
    ax = axs[0]
    nn = np.geomspace(1, 4096, 200)
    ax.plot(ng, gr[0.0], ls="none", marker="D", ms=3.5, color=COL["GREP"], label="GREP, exact key")
    ax.plot(nn, Th.q_grep(nn, 1, 0.0), color=COL["GREP"], lw=1)
    ax.plot(ng, gr[1e-2], ls="none", marker="D", ms=3.5, mfc="white", color=COL["GREP"],
            label="GREP, 1% collisions")
    ax.plot(nn, Th.q_grep(nn, 1, 1e-2), color=COL["GREP"], lw=1)
    ax.plot(ns, qf, ls="none", marker="^", ms=4, color=COL["IDX"], label="IDX, flat vectors")
    ax.plot(nn, Th.q_flat(nn, mu, sd), color=COL["IDX"], lw=1)
    ax.plot(nt, qt, ls="none", marker="X", ms=4.5, color=COL["HIER"], label="HIER, topic tree")
    ax.plot(nn, nn ** -gam, color=COL["HIER"], lw=1)
    ax.plot(nt, qc, marker="X", ms=4.5, mfc="white", ls=":", lw=1, color=COL["HIER"],
            label="HIER, chronological")
    ax.plot(ng, bi[1], ls="none", marker="v", ms=4, color=COL["BIDX"], label="BIDX, J=16, m=1")
    ax.plot(nn, Th.q_bounded(nn, 16, 1), color=COL["BIDX"], lw=1)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="segments in the store n", ylabel="lookup success q(n)", ylim=(-0.02, 1.04),
           title="Decay depends on addressing")
    ax.legend(fontsize=6.2, loc="lower left", handletextpad=0.3)

    # K2: overflow of a flat index with no failures at all
    rows = []
    calm = Model(r=1.0, eps=0.0)
    cfg = [(W, e_) for W in (20e3, 30e3, 40e3, 60e3, 80e3, 120e3) for e_ in (200, 400, 800)]
    jobs = [dict(h=replace(HARNESSES["IDX"], W=W, e=e_), mod=calm,
                 task=Task(T=int(Th.K2_steps(replace(HARNESSES["IDX"], W=W, e=e_), 1000)
                                 * 1.5 + 100), pneed=0), R=2, seed=1) for W, e_ in cfg]
    for (W, e_), rr, j in zip(cfg, pmap(jobs), jobs):
        rows.append(dict(W=W, e=e_, steps=rr.t_fail[0], bound=Th.K2_steps(j["h"], 1000),
                         overflow=bool(rr.cause[0] == 2)))
    d = pd.DataFrame(rows)
    d["ratio"] = d.steps / d.bound
    csv(d, "e3_overflow")
    out.append(check("K2 overflow bound", "steps <= (B'+e/2)^2/(2eg)",
                     f"steps/bound from {d.ratio.min():.3f} to {d.ratio.max():.3f}; "
                     f"exceeded in {(d.ratio > 1).sum()} of {len(d)} settings",
                     (d.ratio <= 1).all(), error=max(d.ratio.max() - 1, 0),
                     note="The first cycle has no summary and no reload, so it is longer by "
                          "(sigma+R)/g steps, and each cycle ends on a whole step. Adding "
                          "(sigma+R)/g + K_max steps gives a valid bound."))
    Bp = 0.8 * d.W - 10000
    fix = d.bound + 4000 / 1000 + Bp / d.e + 1
    out.append(check("K2 with whole steps and a free first cycle",
                     "steps <= K2 + (sigma+R)/g + B'/e + 1",
                     f"largest ratio {(d.steps / fix).max():.3f}", (d.steps <= fix).all(),
                     "ext", max((d.steps / fix).max() - 1, 0)))

    big = d[d.W >= 40e3]
    xp = [np.polyfit(np.log(0.8 * g_.W - 10000), np.log(g_.steps), 1)[0]
          for _, g_ in big.groupby("e")]
    out.append(check("K2 exponent: steps before overflow against B'", "2 (IDX is min(plateau, B'^2))",
                     "exponents " + ", ".join(f"{x_:.3f}" for x_ in xp),
                     max(abs(x_ - 2) for x_ in xp) < 0.1, error=max(abs(x_ - 2) for x_ in xp)))

    # horizon against window size
    mod = Model(r=0.95, cx=0.02, eps=2e-4, pkey=0.99, u=0.05, dprime=4.0, hop_dprime=4.0)
    Ws = np.array([16e3, 20e3, 28e3, 40e3, 56e3, 80e3, 112e3, 160e3])
    names = ["FULL", "SUM", "IDX", "BIDX", "HIER", "GREP"]
    task = Task(T=9000)
    jobs = [dict(h=replace(HARNESSES[n], W=W, e=400), mod=mod, task=task, R=1000,
                 seed=400 + i) for i, (n, W) in enumerate((n, W) for n in names for W in Ws)]
    rr = pmap(jobs)
    rows = []
    for j, a in zip(jobs, rr):
        T50, lo, hi = sim_horizon(a.t_fail)
        hz, _ = Th.hazard_curve(j["h"], mod, task)
        rows.append(dict(harness=j["h"].name, W=j["h"].W, T50=T50, lo=lo, hi=hi,
                         theory=Th.horizon(hz), overflow_share=(a.cause == 2).mean(),
                         K2=Th.K2_steps(j["h"], 1000),
                         sup_error=np.abs(emp_survival(a.t_fail, task.T) - Th.survival(hz)).max()))
    d = pd.DataFrame(rows)
    csv(d, "e3_horizon_by_W")
    rel = np.abs(np.log(d.theory / d.T50))
    out.append(check("horizon by window, hazard curve from R1, R2, H6, q(n)",
                     "T50 for 6 harnesses and 8 windows",
                     f"median error {100 * np.expm1(rel.median()):.1f}%, worst "
                     f"{100 * np.expm1(rel.max()):.1f}% ({d.harness[rel.idxmax()]}, "
                     f"W={d.W[rel.idxmax()]:.0f}); survival curve error at most "
                     f"{d.sup_error[d.overflow_share < 0.01].max():.3f} where no run overflows "
                     f"(95% band {dkw(1000):.3f})",
                     np.expm1(rel.max()) < 0.15, error=np.expm1(rel.max())))
    ex = {}
    ax = axs[1]
    for n in names:
        g = d[d.harness == n]
        lo_, hi_ = g.W <= 28e3, g.W >= 80e3
        ex[n] = [float(np.polyfit(np.log(0.8 * g.W[s] - 6000 - (0 if n == "FULL" else 4000)),
                                  np.log(g.T50[s]), 1)[0]) for s in (lo_, hi_)]
        ax.errorbar(g.W / 1000, g.T50, yerr=[g.T50 - g.lo, g.hi - g.T50], ls="none",
                    marker=MARK[n], color=COL[n], ms=4, elinewidth=0.8, label=n)
        ax.plot(g.W / 1000, g.theory, color=COL[n], lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([16, 28, 56, 112], ["16", "28", "56", "112"])
    ax.minorticks_off()
    ax.set(xlabel="window W (thousand tokens)", ylabel="50% horizon (steps)",
           title="Horizon by window size")
    ax.legend(ncol=2, fontsize=6.5, loc="lower right", handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "e3_index")
    out.append(check("50% horizon against B', all classes", "local exponents, small and large "
                     "windows", ", ".join(f"{n} {a:.2f}/{b:.2f}" for n, (a, b) in ex.items()),
                     True, "ext",
                     note="With a large window every class flattens towards the baseline limit "
                          "ln2/eps. Index overflow only binds for small windows."))
    return dict(checks=out, dprime_vectors=dp, gamma=gam, exponents=ex)


# --------------------------------------------------------------- E4
def E4():
    """H2, H5, H6, H7: dichotomy, silent error floor, retries at log cost."""
    out, rows = [], []
    task = Task(T=600, d=2, pneed=0.2)
    grid = [(q, u, v, m) for q, u, v in ((0.6, 0.0, 0.0), (0.6, 0.25, 0.0), (0.6, 0.25, 0.8),
                                         (0.3, 0.10, 0.0)) for m in (1, 2, 3, 5, 8, 12)]
    # r=0 and cx=0: every fact older than one compaction needs a lookup
    jobs = [dict(h=replace(HARNESSES["GREP"], m=m, v=v), mod=Model(r=0, cx=0, pkey=q, u=u),
                 task=task, R=600, seed=500 + i, stop_at_failure=False)
            for i, (q, u, v, m) in enumerate(grid)]
    for (q, u, v, m), r in zip(grid, pmap(jobs)):
        n, ok = r.age_n[1:].sum(), r.age_ok[1:].sum()
        s = (1 - q) * u
        rows.append(dict(q=q, s=s, v=v, m=m, n=n, success=ok / n,
                         theory=float(Th.attempts(q, s * (1 - v), m)),
                         limit=q / (q + s * (1 - v)),
                         se=np.sqrt(ok / n * (1 - ok / n) / n)))
    d = pd.DataFrame(rows)
    csv(d, "e4_retries")
    err = np.abs(d.success - d.theory)
    z = err / np.maximum(d.se, 1e-9)
    out.append(check("H6 retries", "q(1-(1-q-s)^m)/(q+s), s(1-v) with verification",
                     f"max error {err.max():.4f}, chi2 {(z ** 2).sum():.0f} on {len(d)}, "
                     f"p={stats.chi2.sf((z ** 2).sum(), len(d)):.2f}", err.max() < 0.01,
                     error=err.max()))

    # survival under five regimes
    T = 20000
    m0 = Model(r=0.9, cx=0.1, eps=0.02, pkey=0.7, u=0.3)
    f = 0.35                              # above every component failure rate
    lr = 2 / np.log(1 / f)
    G = HARNESSES["GREP"]
    arms = [
        ("no verification", G, Stress(), fs.INK2),
        ("v=1, 3 attempts", replace(G, v=1.0, m=3), Stress(), fs.BLUE),
        ("v=0.95, log attempts", replace(G, v=0.95, log_retry=lr), Stress(), fs.MAGENTA),
        ("v=1, log, 1% stuck", replace(G, v=1.0, log_retry=lr), Stress(retry_stuck=0.01),
         fs.VIOLET),
        ("v=1, log attempts", replace(G, v=1.0, log_retry=lr), Stress(), COL["GREP+V"]),
    ]
    task = Task(T=T)
    jobs = [dict(h=h, mod=m0, task=task, R=800, seed=530 + i, st=s, stop_at_failure=True)
            for i, (_, h, s, _) in enumerate(arms)]
    rr = pmap(jobs)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax = axs[0]
    rows, final = [], {}
    grid_t = np.unique(np.geomspace(10, T, 80).astype(int))
    for (nm, h, s, c), r in zip(arms, rr):
        P = emp_survival(r.t_fail, T)
        hz, _ = Th.hazard_curve(h, m0, task)
        Pt = Th.survival(hz)
        final[nm] = P[T]
        sup = np.abs(P - Pt).max()
        for t in grid_t:
            rows.append(dict(arm=nm, T=t, P=P[t], theory=Pt[t]))
        ax.plot(grid_t, P[grid_t], color=c, label=nm)
        if s.retry_stuck == 0:
            ax.plot(grid_t[::6], Pt[grid_t[::6]], ls="none", marker="o", ms=2.6, color=c)
        lo, hi = wilson((r.t_fail >= T).sum(), r.R)
        want = "P >= 1/2 for all T" if nm == "v=1, log attempts" else (
            "same as without stuck queries" if s.retry_stuck else "P -> 0")
        held = (P[T] >= 0.5) if nm == "v=1, log attempts" else (
            sup < dkw(800) if s.retry_stuck else P[T] < 0.01)
        out.append(check("H7" if "log" in nm else "H2/H3", f"{nm}: {want}",
                         f"P({T})={P[T]:.3f} [{lo:.3f}, {hi:.3f}], T50={sim_horizon(r.t_fail)[0]:.0f}, "
                         f"curve error {sup:.3f}", held, error=sup,
                         note="H7 needs independent retries." if s.retry_stuck else ""))
    csv(rows, "e4_survival")
    ax.axhline(0.5, color=fs.INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set(xlabel="steps T", ylabel="survival P(T)", ylim=(-0.02, 1.02),
           title="Only full detection removes the limit")
    ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

    # cost of the log schedule
    log_arm = rr[4]
    T_c = np.array([100, 300, 1000, 3000, 10000, 20000])
    m_t = np.ceil(lr * np.log(T_c + 2))
    jobs = [dict(h=arms[4][1], mod=m0, task=Task(T=int(t)), R=200, seed=560) for t in T_c]
    cost = [r.tokens for r in pmap(jobs)]
    csv(dict(T=T_c, allowed_rounds=m_t, tokens_per_step=cost), "e4_cost")
    out.append(check("H7 cost", "O(log t) attempts per step",
                     f"allowed rounds {m_t[0]:.0f} at T=100, {m_t[-1]:.0f} at T={T}; used tokens "
                     f"per step {cost[0]:.0f} and {cost[-1]:.0f} (no retries: {rr[0].tokens:.0f})",
                     max(cost) < 1.5 * rr[0].tokens,
                     note="The mean cost stays constant. Only the cap grows with log t. The "
                          "attempts of one step must fit in the window, so with a fixed window "
                          "the horizon is at most about exp(B' ln(1/f)/(2c)), not unbounded."))
    ax = axs[1]
    for (q, u, v), c, mk in zip(((0.6, 0.0, 0.0), (0.6, 0.25, 0.8), (0.6, 0.25, 0.0),
                                 (0.3, 0.10, 0.0)), (fs.GREEN, fs.MAGENTA, fs.BLUE, fs.ORANGE),
                                "*Pos"):
        g = d[(d.q == q) & (np.isclose(d.s, (1 - q) * u)) & (d.v == v)]
        mm = np.arange(1, 13)
        ax.plot(mm, Th.attempts(q, (1 - q) * u * (1 - v), 1) * 0 +
                np.array([float(Th.attempts(q, (1 - q) * u * (1 - v), a)) for a in mm]),
                color=c, lw=1)
        ax.plot(g.m, g.success, ls="none", marker=mk, color=c, ms=4.5,
                label=f"q={q}, s={(1 - q) * u:.2f}, v={v:g}")
    ax.set(xlabel="attempts allowed m", ylabel="success of one lookup", ylim=(0, 1.03),
           title="Retries stop at the silent error floor")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, "e4_verification")
    assert log_arm.R == 800
    return dict(checks=out, final_survival=final)


# --------------------------------------------------------------- E5
def _opt(L, f, n, rng, B=300):
    """Empirical optimum: weighted quadratic in log L near the smallest rate."""
    def fit(h):
        x = np.log(L)
        i0 = np.argmin(np.convolve(np.pad(h, 1, mode="edge"), [1 / 3] * 3, "valid"))
        near = np.abs(x - x[i0]) < 0.95
        c = np.polyfit(x[near], h[near], 2)
        if c[0] <= 0:
            return L[i0]
        return float(np.exp(np.clip(-c[1] / (2 * c[0]), x[0], x[-1])))
    h = f / n
    bs = [fit(rng.poisson(f) / n) for _ in range(B)]
    return fit(h), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def E5():
    """P1, P2: sweep the trigger, find the best cycle length."""
    out, rows, opt = [], [], []
    Ls = np.unique(np.round(np.geomspace(2, 130, 22)).astype(int))
    big = 400_000
    settings = [("GREP", 0.95, 1 / 30, b) for b in (2e-5, 5e-5, 2e-4, 8e-4)]
    settings += [("SUM", 0.95, 1 / 30, b) for b in (2e-4, 5e-4, 2e-3, 8e-3)]
    settings += [("SUM", 0.60, 1 / 100, b) for b in (1e-3, 2e-3, 4e-3, 8e-3)]
    jobs, meta = [], []
    for i, (n, r, dl, beta) in enumerate(settings):
        m = Model(r=r, cx=0.1, rot=beta / 1000, pkey=0.97)
        for j, L in enumerate(Ls):
            h = replace(HARNESSES[n], W=big, theta=(10_000 + 1000 * L) / big)
            jobs.append(dict(h=h, mod=m, task=Task(T=1000, lagpar=dl, c=0), R=3000,
                             seed=600 + 40 * i + j, stop_at_failure=False))
            meta.append((n, r, dl, beta, L))
    rr = pmap(jobs)
    rng = np.random.default_rng(66)
    for (n, r, dl, beta, L), a in zip(meta, rr):
        s = 300                                  # drop the start
        rows.append(dict(harness=n, r=r, mean_lag=1 / dl, beta=beta, L=L, f=a.t_f[s:].sum(),
                         n=a.t_n[s:].sum()))
    d = pd.DataFrame(rows)
    d["hazard"] = d.f / d.n
    d["se"] = np.sqrt(d.f) / d.n
    qt = d.harness.map({"GREP": 0.97 * 0.9, "SUM": 0.0})
    d["h0"] = d.beta * 9.5                       # rot of the fixed 10k tokens, first step at 0.5
    d["ell"] = Th.ell_pending(0.2, d.mean_lag, d.r, qt)
    d["P1"] = Th.P1_h(d.L, d.h0, d.beta, d.ell)
    ex = [1 - np.array([1 - 0.1 * (1 - q) * (1 - Th.R7_phase(r_, 1 / ml, L_))]) ** 2
          for r_, ml, L_, q in zip(d.r, d.mean_lag, d.L, qt)]
    d["exact"] = 1 - (1 - np.array(ex).ravel()) * (1 - (d.h0 + d.beta * d.L / 2))
    csv(d, "e5_sweep")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax = axs[0]
    cols = [fs.BLUE, fs.AQUA, fs.VIOLET, fs.ORANGE]
    k = 0
    for (n, r, ml, beta), g in d.groupby(["harness", "r", "mean_lag", "beta"], sort=False):
        L0, lo, hi = _opt(g.L.values.astype(float), g.f.values, g.n.values, rng)
        ell = g.ell.iloc[0]
        opt.append(dict(harness=n, r=r, mean_lag=ml, beta=beta, ell=ell, L_star=Th.P1_L(ell, beta),
                        L_shifted=float(Th.P1_shifted(ell, beta, r, ml)),
                        L_emp=L0, lo=lo, hi=hi, h_min=g.hazard.min(),
                        h_star=g.h0.iloc[0] + np.sqrt(2 * beta * ell),
                        h_smallest_L=g.hazard.iloc[0], h_largest_L=g.hazard.iloc[-1],
                        crossover=(1 - r) / r * ml))
        if n == "SUM" and r == 0.95:
            ax.errorbar(g.L, g.hazard, yerr=1.96 * g.se, ls="none", marker="o", ms=3,
                        color=cols[k], elinewidth=0.7, label=f"rot slope {beta:g} per step")
            ax.plot(g.L, g.P1, color=cols[k], lw=1)
            ax.plot([L0], [np.interp(L0, g.L, g.hazard)], marker="|", ms=13, color=fs.INK)
            k += 1
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set(xlabel="cycle length L (steps)", ylabel="failure rate per step",
           title="A best trigger exists (SUM, r=0.95)")
    ax.legend(fontsize=6.3, loc="upper center")
    o = pd.DataFrame(opt)
    csv(o, "e5_optimum")
    ax = axs[1]
    for (n, r), c, mk, lab in ((("GREP", 0.95), COL["GREP"], "D", "GREP, r=0.95, mean lag 30"),
                               (("SUM", 0.95), COL["SUM"], "o", "SUM, r=0.95, mean lag 30"),
                               (("SUM", 0.60), COL["SUM"], "s", "SUM, r=0.60, mean lag 100")):
        g = o[(o.harness == n) & (o.r == r)]
        bb = np.geomspace(g.beta.min(), g.beta.max(), 80)
        ell, ml = g.ell.iloc[0], g.mean_lag.iloc[0]
        ax.plot(bb, Th.P1_L(ell, bb), color=c, lw=1, ls="--")
        ax.plot(bb, np.maximum(Th.P1_shifted(ell, bb, r, ml), 2), color=c, lw=1.2)
        ax.errorbar(g.beta, g.L_emp, yerr=[(g.L_emp - g.lo).clip(0), (g.hi - g.L_emp).clip(0)],
                    ls="none", marker=mk, color=c, ms=4.5, elinewidth=0.8, label=lab,
                    mfc="white" if r == 0.6 else c)
    ax.plot([], [], color=fs.INK2, lw=1, ls="--", label="square-root law (P1)")
    ax.plot([], [], color=fs.INK2, lw=1.2, label="shifted law")
    ax.set_xscale("log")
    ax.set_yscale("log")
    tk = [2, 5, 10, 20, 50, 100]
    ax.set_yticks(tk, map(str, tk))
    ax.yaxis.set_minor_formatter("")
    ax.set(xlabel="rot slope beta per step", ylabel="best cycle length (steps)",
           title="The law and where it breaks")
    ax.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    save(fig, "e5_sqrt_law")
    good = o[(o.r == 0.95) & (o.L_star.between(4, 100))]
    rel = np.abs(np.log(good.L_emp / good.L_star))
    sl = np.polyfit(np.log(good.beta), np.log(good.L_emp / np.sqrt(good.ell)), 1)[0]
    out.append(check("P1 L*=sqrt(2 ell/beta), ell from pending demand",
                     "exponent -0.5 in beta; r=0.95, mean lag 30",
                     f"exponent {sl:.3f}; L_emp/L* from {np.exp(np.log(good.L_emp / good.L_star).min()):.2f} "
                     f"to {np.exp(np.log(good.L_emp / good.L_star).max()):.2f}",
                     abs(sl + 0.5) < 0.08 and np.expm1(rel.max()) < 0.35,
                     error=np.expm1(rel.max())))
    bad = o[o.r == 0.60]
    out.append(check("P1 when many facts are lost per compaction (r=0.6, mean lag 100)",
                     "L* = " + ", ".join(f"{a:.0f}" for a in bad.L_star),
                     "best L = " + ", ".join(f"{a:.0f}" for a in bad.L_emp),
                     np.abs(np.log(bad.L_emp / bad.L_star)).max() < 0.3,
                     error=float(np.expm1(np.abs(np.log(bad.L_emp / bad.L_star)).max())),
                     note="ell is not constant. Loss per step saturates at 1-qt when L is below "
                          f"(1-r)/r times the mean lag (here {bad.crossover.iloc[0]:.0f} steps). "
                          "Below that length ell/L is not the cost."))
    inner = o[o.L_shifted > 2]
    rs = np.abs(np.log(inner.L_emp / inner.L_shifted))
    edge = o[o.L_shifted <= 2]
    out.append(check("shifted law L*=sqrt(2 ell/(r beta))-(1-r)/r*lag", "all 12 settings",
                     f"L_emp/L from {(inner.L_emp / inner.L_shifted).min():.2f} to "
                     f"{(inner.L_emp / inner.L_shifted).max():.2f}; {len(edge)} setting without inner "
                     f"optimum, there the best L is {', '.join(f'{a:.0f}' for a in edge.L_emp)} "
                     "(smallest tested)", np.expm1(rs.max()) < 0.2 and (edge.L_emp <= 2.5).all(),
                     "ext", np.expm1(rs.max())))
    d1 = d[(d.r == 0.95) & (d.L >= 5)]
    out.append(check("P1 hazard h(L), r=0.95, L>=5", "h0+beta L/2+ell/L",
                     f"median relative error {100 * np.abs(d1.P1 / d1.hazard - 1).median():.1f}%, "
                     f"worst {100 * np.abs(d1.P1 / d1.hazard - 1).max():.0f}%",
                     np.abs(d1.P1 / d1.hazard - 1).max() < 0.2,
                     error=np.abs(d1.P1 / d1.hazard - 1).max()))
    ee = np.abs(d.exact / d.hazard - 1)
    out.append(check("hazard with loss from R7_phase", "all settings, all L",
                     f"median relative error {100 * ee.median():.1f}%, worst {100 * ee.max():.1f}%",
                     ee.quantile(0.95) < 0.05, "ext", ee.max()))
    hot = o[(o.harness == "SUM") & (o.beta >= 2e-3)]
    out.append(check("P2 more compactions can help", "h falls when L is cut from 130 to L*",
                     "; ".join(f"beta={a.beta:g}, r={a.r}: {a.h_largest_L:.3f} -> {a.h_min:.3f}"
                               for a in hot.itertuples()),
                     (hot.h_min < 0.9 * hot.h_largest_L).all()))
    return dict(checks=out, optimum=o.to_dict("records"))


# --------------------------------------------------------------- E6
def _cont(a):
    return S.contamination(np.random.default_rng(a.pop("seed")), **a)


def E6():
    """P3, P4: contamination threshold."""
    out, rows = [], []
    vs = np.round(np.arange(0, 0.81, 0.05), 2)
    jobs, meta = [], []
    for d_ in (2, 3):
        for N in ((40, 1000) if d_ == 2 else (1000,)):
            for v in vs:
                jobs.append(dict(seed=700 + len(jobs), d=d_, v=v, s=0.0, x0=0.2, N=N, gens=400,
                                 reps=100 if N == 40 else 12))
                meta.append((d_, N, v))
    rr = pmap(jobs, _cont)

    def fixed(v, d_, s=0.0):
        x = 1.0
        for _ in range(5000):
            x = Th.mean_field(x, d_, v, s)
        return x
    for (d_, N, v), x in zip(meta, rr):
        rows.append(dict(d=d_, N=N, v=v, s=0, x_end=x[:, -100:].mean(), survive=(x[:, -1] > 0).mean(),
                         theory=fixed(v, d_)))
    d = pd.DataFrame(rows)
    csv(d, "e6_threshold")
    g = d[(d.d == 2) & (d.N == 1000)]
    vc = g[g.x_end > 0.01].v.max()
    err = np.abs(g.x_end - g.theory).max()
    out.append(check("P4 fixed point, N=1000 facts per generation", "x*=(1-2v)/(1-v), zero from v=1/2",
                     f"max error {err:.3f}; last v with corruption {vc:.2f}", err < 0.03, error=err))
    g3 = d[(d.d == 3)]
    e3 = np.abs(g3.x_end - g3.theory).max()
    out.append(check("threshold v_c=1-1/d for d=3", "0.667",
                     f"last v with corruption {g3[g3.x_end > 0.01].v.max():.2f}; max error {e3:.3f}",
                     g3[g3.x_end > 0.01].v.max() == 0.65, "ext", e3))
    gs = d[(d.d == 2) & (d.N == 40)]
    sm = gs[gs.v.isin([0.35, 0.4, 0.45])]
    out.append(check("P4 persistence for a small memory, N=40", "corruption persists for v<1/2",
                     "share of runs still corrupt after 400 generations: "
                     + ", ".join(f"v={a.v:.2f}: {a.survive:.2f}" for a in sm.itertuples()),
                     (sm.survive > 0.95).all(), error=float(1 - sm.survive.min()),
                     note="P4 is a mean-field claim. In a finite memory zero corruption is "
                          "absorbing, so corruption can die out by chance near the threshold."))
    # P3 with new errors
    rows = []
    jobs = [dict(seed=760 + i, d=2, v=v, s=s, x0=x0, N=2000, gens=100, reps=10)
            for i, (v, s, x0) in enumerate((v, s, x0) for v in (0.55, 0.7, 0.9)
                                           for s in (0.01, 0.05) for x0 in (0.0, 0.3))]
    worst = -1
    for j, x in zip([dict(x) for x in jobs], pmap(jobs, _cont)):
        b = Th.P3_bound(j["x0"], 2, j["v"], j["s"])
        ex = (x.mean(0) - b).max()
        worst = max(worst, ex)
        rows.append(dict(v=j["v"], s=j["s"], x0=j["x0"], x_end=x[:, -50:].mean(), bound=b,
                         mean_field=fixed(j["v"], 2, j["s"]), excess=ex))
    p3 = pd.DataFrame(rows)
    csv(p3, "e6_bound")
    out.append(check("P3 bound", "x <= max(x0,(1-v)s/(1-rho))",
                     f"largest excess of the mean {worst:.4f}; steady state is "
                     f"{(p3.x_end / ((1 - p3.v) * p3.s / (1 - 2 * (1 - p3.v)))).min():.2f} to "
                     f"{(p3.x_end / ((1 - p3.v) * p3.s / (1 - 2 * (1 - p3.v)))).max():.2f} of the bound",
                     worst < 0.005, error=max(worst, 0)))
    # history mode: inputs from the whole log
    vv = (0.3, 0.6, 0.8)
    jobs = [dict(seed=790 + i, d=2, v=v, s=0.0, x0=0.2, N=100, gens=150, reps=300, mode="history")
            for i, v in enumerate(vv)]
    hist = pmap(jobs, _cont)
    jobs = [dict(seed=795 + i, d=2, v=v, s=0.0, x0=0.2, N=1000, gens=150, reps=10)
            for i, v in enumerate(vv)]
    gen = pmap(jobs, _cont)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axs[0]
    v_ = np.linspace(0, 0.8, 200)
    ax.plot(v_, [Th.P4_fixed(a) for a in v_], color=fs.BLUE, lw=1, label="x* (P4), d=2")
    ax.plot(g.v, g.x_end, ls="none", marker="o", color=fs.BLUE, ms=4, label="d=2, 1000 facts")
    ax.plot(gs.v, gs.x_end, ls="none", marker="s", mfc="white", color=fs.BLUE, ms=4,
            label="d=2, 40 facts")
    ax.plot(v_, [fixed(a, 3) for a in v_], color=fs.ORANGE, lw=1)
    ax.plot(g3.v, g3.x_end, ls="none", marker="^", color=fs.ORANGE, ms=4, label="d=3, 1000 facts")
    ax.set(xlabel="verification rate v", ylabel="corrupt share in steady state", ylim=(-0.02, 1.02),
           title="Corruption persists below 1-1/d")
    ax.legend(loc="upper right")
    ax = axs[1]
    rows, slopes = [], {}
    for v, a, b, c in zip(vv, hist, gen, (fs.MAGENTA, fs.AQUA, fs.VIOLET)):
        t = np.arange(1, a.shape[1] + 1)
        ma, mb = a.mean(0), b.mean(0)
        ax.plot(t, ma, color=c, label=f"v={v}, reads whole log")
        ax.plot(t[mb > 1e-4], mb[mb > 1e-4], color=c, ls=":", lw=1.2,
                label=f"v={v}, reads last generation")
        sel = (t > 20)
        slopes[v] = float(np.polyfit(np.log(t[sel]), np.log(np.maximum(ma[sel], 1e-9)), 1)[0])
        for i in range(len(t)):
            rows.append(dict(v=v, generation=t[i], history=ma[i], last_generation=mb[i]))
    csv(rows, "e6_history")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="log length (units of the first 100 facts)", ylabel="corrupt share of new facts",
           ylim=(8e-5, 1), title="Old errors decay slowly in a log")
    ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "e6_contamination")
    pred = {v: -(1 - 2 * (1 - v)) for v in vv}
    out.append(check("P3 decay when facts read the whole log", "power law t^-(1-rho), not exponential",
                     ", ".join(f"v={v}: slope {slopes[v]:.2f} (theory {pred[v]:.2f})"
                               for v in vv[1:]),
                     all(abs(slopes[v] - pred[v]) < 0.12 for v in vv[1:]), "ext",
                     max(abs(slopes[v] - pred[v]) for v in vv[1:])))
    return dict(checks=out)


# --------------------------------------------------------------- E7
def E7():
    """P5: feedback between lookups and compactions, and the working-set limit."""
    out, rows = [], []
    g = 1000
    jobs, meta = [], []
    for r in (0.5, 0.8, 0.95):
        for M in (0, 1000, 2000, 4000, 8000, 12000, 16000):
            jobs.append(dict(h=HARNESSES["GREP"], mod=Model(r=r, cx=0, pkey=1.0),
                             task=Task(T=1500, g=g, c=M / 4, d=4, pneed=1.0), R=100,
                             seed=800 + len(jobs)))
            meta.append((r, M))
    Bp = 0.8 * 40000 - 10000
    for (r, M), a in zip(meta, pmap(jobs)):
        y = Th.P5_y(g, M, r, 1 / 30, Bp)
        L = 1 / a.compactions
        t7 = Task(T=1500, g=g, c=M / 4, d=4, pneed=1.0)
        path = Th.hazard_curve(HARNESSES["GREP"], Model(r=r, cx=0, pkey=1.0), t7)[1]
        rows.append(dict(r=r, M=M, y_sim=a.compactions, y_P5=y, y_path=path[-1] / 1500,
                         bound=(g + M) / Bp,
                         amplification=a.compactions / (g / Bp), max_amplification=(g + M) / g,
                         tokens_over_Bp=a.tokens / Bp, L=L))
    d = pd.DataFrame(rows)
    csv(d, "e7_feedback")
    rel = d.y_sim / d.y_P5 - 1
    out.append(check("P5 rate y", "one positive root of the fixed-point equation",
                     f"y_sim/y_P5-1 from {100 * rel.min():.0f}% to {100 * rel.max():.0f}%, "
                     f"median {100 * rel.median():.1f}%", rel.abs().max() < 0.1,
                     error=rel.abs().max(),
                     note="The last step of a cycle overshoots the trigger, so real cycles hold "
                          "more than B' tokens. The error is below "
                          f"{100 * rel[d.M <= 4000].abs().max():.0f}% while M <= {4000 / Bp:.2f} B' "
                          "and grows when one step uses a large share of the context."))
    rp = (d.y_path / d.y_sim - 1).abs()
    out.append(check("compaction rate with whole-step cycles", "token path of hazard_curve",
                     f"relative error at most {100 * rp.max():.0f}%, median {100 * rp.median():.1f}%",
                     rp.max() < 0.15, "ext", rp.max()))
    out.append(check("P5 bound", "y <= (g+M)/B'", f"max y/bound {(d.y_sim / d.bound).max():.3f}",
                     (d.y_sim <= d.bound * 1.001).all(), error=max((d.y_sim / d.bound).max() - 1, 0)))

    # one step needs D looked-up facts at once
    rng = np.random.default_rng(88)
    rows = []
    for r in (0.5, 0.8, 0.9):
        for pc in (10, 20):
            Dc = pc / (1 - r)
            for x in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
                D = int(round(x * Dc))
                c = S.working_set(rng, D, pc, r, 1000, 2000)
                rows.append(dict(r=r, per_ctx=pc, D=D, x=D / Dc, mean_compactions=c.mean(),
                                 stuck=(c >= 2000).mean()))
    w = pd.DataFrame(rows)
    csv(w, "e7_working_set")
    lo_ = w[w.x.between(0.78, 0.82)].set_index(["r", "per_ctx"]).mean_compactions
    hi_ = w[w.x > 1.35].set_index(["r", "per_ctx"]).mean_compactions
    a, b, jump = lo_.max(), hi_.min(), (hi_ / lo_).min()
    out.append(check("P5 collapse only if sigma+I+R >= B", "a step always completes otherwise",
                     f"a step that needs D facts at once takes at most {a:.0f} compactions for "
                     f"D = 0.8 D_c and at least {b:.0f} for D = 1.4 D_c, D_c=(B'/c)/(1-r)",
                     False, note="P5 misses a second collapse. The facts of one step must be in "
                                 "the context together. If d*c*(1-r) > B' each compaction removes "
                                 "them faster than lookups bring them back."))
    out.append(check("working-set limit d*c*(1-r) = B'", "cost explodes at x=1",
                     f"cost at x=1.4 over cost at x=0.8: at least {jump:.0f} in 6 settings",
                     jump > 100, "ext"))
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axs[0]
    MM = np.linspace(0, 16000, 60)
    for r, c, mk in ((0.5, fs.ORANGE, "^"), (0.8, fs.BLUE, "o"), (0.95, fs.AQUA, "D")):
        q = d[d.r == r]
        ax.plot(q.M / 1000, q.y_sim, ls="none", marker=mk, color=c, ms=4, label=f"r={r}")
        ax.plot(MM / 1000, [Th.P5_y(g, m_, r, 1 / 30, Bp) for m_ in MM], color=c, lw=1)
    ax.plot(MM / 1000, (g + MM) / Bp, color=fs.INK2, lw=0.8, ls="--", label="bound (g+M)/B'")
    ax.set(xlabel="lookup demand M (thousand tokens per step)", ylabel="compactions per step y",
           title="Feedback raises cost, no runaway", ylim=(0, 0.85))
    ax.legend()
    ax = axs[1]
    for r, c, mk in ((0.5, fs.ORANGE, "^"), (0.8, fs.BLUE, "o"), (0.9, fs.VIOLET, "s")):
        q = w[(w.r == r) & (w.per_ctx == 10)]
        ax.plot(q.x, q.mean_compactions + 1, marker=mk, color=c, ms=4, lw=1, label=f"r={r}")
    ax.axvline(1, color=fs.INK2, lw=0.8)
    ax.set_yscale("log")
    ax.set(xlabel="facts needed at once / D_c", ylabel="1 + compactions before the step runs",
           title="A step can outgrow the context")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "e7_feedback")
    return dict(checks=out)


# --------------------------------------------------------------- E8
WORLDS = {
    # normal: lossy summary, good but imperfect store, no verification
    "plain store": (HARNESSES["GREP"], Model(r=0.9, cx=0.10, eps=5e-4, pkey=0.97, u=0.2)),
    # R4 world: no corruption, perfect lookup
    "perfect store": (HARNESSES["GREP"], Model(r=0.9, cx=0.0, eps=0.0, pkey=1.0, u=0.0)),
    # H7 world: full detection and a log number of attempts
    "verified": (replace(HARNESSES["GREP"], v=1.0, log_retry=2 / np.log(1 / 0.35)),
                 Model(r=0.9, cx=0.10, eps=5e-4, pkey=0.8, u=0.2)),
}
STRESS = [
    ("none", Stress()),
    ("correlated losses", Stress(loss_disp=0.5)),
    ("bursty tokens", Stress(burst_cv=2.0)),
    ("stuck retries (5%)", Stress(retry_stuck=0.05)),
    ("compactor foresight 50%", Stress(predict=0.5)),
    ("compactor foresight 90%", Stress(predict=0.9)),
    ("refresh on access", Stress(refresh=True)),
    ("false belief 5%", Stress(false_belief=0.05)),
    ("false belief 20%", Stress(false_belief=0.20)),
]


def E8():
    """Stress tests: break one assumption at a time."""
    out, rows = [], []
    Tcap = 5000
    task = Task(T=Tcap)
    jobs, meta = [], []
    for wn, (h, m) in WORLDS.items():
        for i, (sn, st) in enumerate(STRESS):
            jobs.append(dict(h=h, mod=m, task=task, R=1200, seed=900 + i, st=st))
            meta.append((wn, sn, st, "stop"))
            jobs.append(dict(h=h, mod=m, task=Task(T=1500), R=1200, seed=950 + i, st=st,
                             stop_at_failure=False))
            meta.append((wn, sn, st, "go"))
    rr = pmap(jobs)
    k = np.arange(1, 41)
    for i in range(0, len(jobs), 2):
        wn, sn, st, _ = meta[i]
        h, m = WORLDS[wn]
        a, b = rr[i], rr[i + 1]
        T50, lo, hi = sim_horizon(a.t_fail)
        hz, _ = Th.hazard_curve(h, m, task)            # nominal: ignores the stress
        th = Th.horizon(hz)
        P = emp_survival(a.t_fail, Tcap)
        diff = P - Th.survival(hz)
        ii = np.abs(diff).argmax()
        s1 = b.age_ok[1] / b.age_n[1]
        sl = b.age_ok[10:40].sum() / b.age_n[10:40].sum()
        hl = b.t_f[750:].sum() / b.t_n[750:].sum()
        early = b.t_f[200:600].sum() / b.t_n[200:600].sum()
        late = b.t_f[1100:].sum() / b.t_n[1100:].sum()
        z = (late - early) / np.sqrt(late / b.t_n[1100:].sum() + early / b.t_n[200:600].sum() + 1e-15)
        n10 = b.age_n[10:40].sum()
        c1 = (1 - sl) > 0.005 and (s1 - sl) > 3 * np.sqrt(sl * (1 - sl) / n10)
        rows.append(dict(world=wn, stress=sn, T50=T50, lo=lo, hi=hi, T50_theory=th,
                         ratio=T50 / th, censored=T50 >= Tcap, theory_censored=th >= Tcap,
                         P_cap=P[Tcap], P_cap_theory=Th.survival(hz)[Tcap],
                         sup_error=np.abs(diff).max(), sign="sim above" if diff[ii] > 0 else "sim below",
                         S_age1=s1, S_old=sl, hazard_late=hl, hazard_theory=hz[750:1500].mean(),
                         hazard_ratio=hl / max(hz[750:1500].mean(), 1e-12),
                         C1=c1, C2=False, C3=z > 4 and late > 1.1 * early,
                         C4="yes" if T50 < Tcap else "no, P=%.2f" % P[Tcap]))
    d = pd.DataFrame(rows)
    # C2 is about the store alone. It is tested with explicit vectors in E3.
    d["C2"] = "no (exact key)"
    csv(d, "e8_stress")
    base = d[d.stress == "none"].set_index("world")
    for x in d.itertuples():
        b0 = base.loc[x.world]
        flips = [c for c in ("C1", "C3") if getattr(x, c) != b0[c]]
        if x.C4[:2] != b0.C4[:2]:
            flips.append("C4")
        ok = x.sup_error < dkw(1200)
        t = lambda v, c: f">{Tcap}" if c else f"{v:.0f}"
        out.append(check(
            f"{x.stress} | {x.world}",
            f"T50 {t(x.T50_theory, x.theory_censored)}, late hazard {x.hazard_theory:.5f}",
            f"T50 {t(x.T50, x.censored)}, late hazard {x.hazard_late:.5f}, curve error "
            f"{x.sup_error:.3f} ({x.sign}); claims that change: "
            + (", ".join(flips) if flips else "none"), ok, error=x.sup_error,
            note="base case" if x.stress == "none" else ""))

    # corrected forms
    m = WORLDS["plain store"][1]
    hz, _ = Th.hazard_curve(WORLDS["plain store"][0], m, task, st=Stress(false_belief=0.2))
    r = rr[2 * 8]
    e = np.abs(emp_survival(r.t_fail, Tcap) - Th.survival(hz)).max()
    out.append(check("false belief b: replace q by (1-b)q", "plain store, b=0.2",
                     f"curve error {e:.3f} (band {dkw(1200):.3f})", e < dkw(1200), "ext", e))
    for j, eta in ((4, 0.5), (5, 0.9)):
        hz, _ = Th.hazard_curve(WORLDS["plain store"][0], replace(m, r=m.r + eta * (1 - m.r)), task)
        e = np.abs(emp_survival(rr[2 * j].t_fail, Tcap) - Th.survival(hz)).max()
        out.append(check("foresight f: replace r by r+f(1-r)", f"plain store, f={eta}",
                         f"curve error {e:.3f}", e < dkw(1200), "ext", e))

    # refresh with silent errors: the wrong value is cached
    t2 = Task(T=1500, d=2, pneed=0.5)
    jobs, meta = [], []
    for u in (0.0, 0.5, 1.0):
        for rf in (False, True):
            jobs.append(dict(h=HARNESSES["GREP"], mod=Model(r=0.7, cx=0.0, pkey=0.8, u=u), task=t2,
                             R=600, seed=980, st=Stress(refresh=rf), stop_at_failure=False))
            meta.append((u, rf))
    rr2 = pmap(jobs)
    lf = {k_: a.t_f[700:].sum() / a.t_n[700:].sum() for k_, a in zip(meta, rr2)}
    csv([dict(u=u, refresh=rf, hazard=v) for (u, rf), v in lf.items()], "e8_refresh")
    out.append(check("refresh on access lowers the hazard", "true for every silent error rate",
                     ", ".join(f"u={u:g}: {lf[(u, False)]:.3f} -> {lf[(u, True)]:.3f}"
                               for u in (0.0, 0.5, 1.0)),
                     all(lf[(u, True)] < lf[(u, False)] for u in (0.0, 0.5, 1.0)), "ext",
                     note="A wrong value that is written back stays wrong for later reads."))

    # dependent steps: a wrong step writes a corrupt fact
    rows = []
    jobs, meta = [], []
    for pn in (0.1, 0.3, 0.45, 0.6, 0.9):
        for dv in (False, True):
            jobs.append(dict(h=HARNESSES["GREP"], mod=Model(r=0.95, cx=0.1, eps=2e-3, pkey=0.97),
                             task=Task(T=1500, pneed=pn), R=600, seed=990, st=Stress(derive=dv),
                             stop_at_failure=False))
            meta.append((pn, dv))
    rr3 = pmap(jobs)
    dep = {}
    for (pn, dv), a in zip(meta, rr3):
        dep[(pn, dv)] = a
        bl = [(a.t_f[s:s + 50].sum() / a.t_n[s:s + 50].sum()) for s in range(0, 1500, 50)]
        rows += [dict(pneed=pn, reads=2 * pn, dependent=dv, t=25 + 50 * i, wrong=x)
                 for i, x in enumerate(bl)]
    dd = pd.DataFrame(rows)
    csv(dd, "e8_dependent")
    amp = {pn: float(dd[(dd.pneed == pn) & dd.dependent & (dd.t > 1000)].wrong.mean() /
                     dd[(dd.pneed == pn) & ~dd.dependent & (dd.t > 1000)].wrong.mean())
           for pn in (0.1, 0.3, 0.45, 0.6, 0.9)}
    out.append(check("dependent steps (new facts inherit errors)", "share of wrong steps as for "
                     "independent steps",
                     "amplification by reads per step: "
                     + ", ".join(f"{2 * p:g}: x{a:.1f}" for p, a in amp.items()),
                     max(amp.values()) < 1.1, error=max(amp.values()) - 1,
                     note="C3 holds here: the error rate grows with time when a step reads one "
                          "fact or more on average (rho >= 1). A6 hides this because the run "
                          "stops at the first error."))

    # figure
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    names = [s for s, _ in STRESS[1:]]
    yy = np.arange(len(names))[::-1]
    for off, (wn, c, mk) in zip((0.24, 0, -0.24), (("plain store", fs.BLUE, "o"),
                                                  ("perfect store", fs.ORANGE, "^"),
                                                  ("verified", fs.GREEN, "*"))):
        g = d[(d.world == wn) & (d.stress != "none")]
        den = np.where(g.theory_censored, Tcap, g.T50_theory)
        ax.errorbar(g.T50 / den, yy + off, xerr=[(g.T50 - g.lo) / den, (g.hi - g.T50) / den],
                    ls="none", marker=mk, color=c, ms=4.5, elinewidth=0.8, label=wn)
    ax.axvline(1, color=fs.INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(yy, names)
    ax.set(xlabel="simulated / predicted 50% horizon", title="One broken assumption at a time")
    ax.legend(fontsize=6.3, loc="upper left")
    ax = axs[1]
    for pn, c in ((0.1, fs.BLUE), (0.45, fs.AQUA), (0.6, fs.VIOLET), (0.9, fs.ORANGE)):
        for dv, ls in ((True, "-"), (False, ":")):
            g = dd[(dd.pneed == pn) & (dd.dependent == dv)]
            ax.plot(g.t, g.wrong, color=c, ls=ls, lw=1.4 if dv else 1,
                    label=f"{2 * pn:g} reads per step" if dv else None)
    ax.plot([], [], color=fs.INK2, ls=":", lw=1, label="independent steps")
    ax.set_yscale("log")
    ax.set(xlabel="step", ylabel="share of wrong steps", title="Inherited errors grow with time")
    ax.legend(fontsize=6.3, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    fig.tight_layout()
    save(fig, "e8_stress")
    return dict(checks=out, dependent_amplification=amp)


# --------------------------------------------------------------- E9
def E9():
    """Harness by horizon map."""
    out, rows = [], []
    loss = 0.4 / 2.0 ** np.arange(7)            # 1-r
    epss = 0.032 / 2.0 ** np.arange(7)
    H = dict(HARNESSES)
    H["GREP+V"] = replace(H["GREP"], name="GREP+V", v=0.9, m=3)
    H = {n: replace(h, e=400) for n, h in H.items()}
    mod = Model(cx=0.05, pkey=0.98, u=0.1, dprime=3.5, hop_dprime=3.5)
    task = Task(T=6000)
    jobs, meta = [], []
    for n, h in H.items():
        for l in loss:
            for e in epss:
                jobs.append(dict(h=h, mod=replace(mod, r=1 - l, eps=e), task=task, R=600,
                                 seed=1000 + len(jobs)))
                meta.append((n, l, e))
    rr = pmap(jobs)
    for (n, l, e), a, j in zip(meta, rr, jobs):
        T50, lo, hi = sim_horizon(a.t_fail)
        hz, _ = Th.hazard_curve(j["h"], j["mod"], task)
        rows.append(dict(harness=n, loss=l, r=1 - l, eps=e, T50=T50, lo=lo, hi=hi,
                         theory=Th.horizon(hz), overflow=(a.cause == 2).mean()))
    d = pd.DataFrame(rows)
    csv(d, "e9_map")
    rel = np.log(d.T50 / d.theory)
    inside = np.mean((d.theory >= d.lo - 1) & (d.theory <= d.hi + 1))
    out.append(check("hazard curve predicts T50", f"{len(d)} cells, 7 harnesses",
                     f"median error {100 * np.expm1(rel.abs().median()):.1f}%, 95% quantile "
                     f"{100 * np.expm1(rel.abs().quantile(.95)):.0f}%, worst "
                     f"{100 * np.expm1(rel.abs().max()):.0f}%; {100 * inside:.0f}% inside the 95% "
                     f"interval; mean log ratio {rel.mean():+.3f}",
                     rel.abs().quantile(.95) < 0.12, error=np.expm1(rel.abs().max())))
    P = d.pivot_table(index=["loss", "eps"], columns="harness", values="T50")
    gain_h, gain_m, mapr = [], [], []
    best = P[["IDX", "BIDX", "HIER", "GREP"]].max(1)
    for l in loss[:-1]:
        for e in epss[:-1]:
            gh = np.log(best[(l, e)] / P["SUM"][(l, e)])
            ghv = np.log(P["GREP+V"][(l, e)] / P["SUM"][(l, e)])
            gm = np.log(P["SUM"][(l / 2, e / 2)] / P["SUM"][(l, e)])
            gmg = np.log(P["GREP"][(l / 2, e / 2)] / P["GREP"][(l, e)])
            mapr.append(dict(loss=l, r=1 - l, eps=e, gain_store=gh, gain_verified=ghv,
                             gain_model_under_SUM=gm, gain_model_under_GREP=gmg,
                             ratio=gh / gm))
    q = pd.DataFrame(mapr)
    csv(q, "e9_gain")
    wins = q.gain_store > q.gain_model_under_SUM
    out.append(check("T4 harness effect larger than model effect", "adding a store beats a model "
                     "with half the loss and half the baseline error, everywhere",
                     f"true in {100 * wins.mean():.0f}% of the cells; true in all cells with eps <= "
                     f"{q[wins].groupby('eps').size().pipe(lambda s: s[s == q.loss.nunique()].index.max() if (s == q.loss.nunique()).any() else float('nan')):g}",
                     wins.all(), error=float(1 - wins.mean()),
                     note="The harness wins when memory failures dominate. The model wins when the "
                          "baseline error per step is larger than the memory hazard."))
    # share of the variance of log T50
    dl = d[~d.harness.isin(["FULL", "GREP+V"])].copy()
    vd = {}
    for lab, sub in (("eps >= 0.008", dl[dl.eps >= 0.0079]), ("eps <= 0.002", dl[dl.eps <= 0.0021])):
        y = np.log(sub.T50)
        tot = ((y - y.mean()) ** 2).sum()
        vd[lab] = {f: float((sub.assign(y=y).groupby(f).y.transform("mean").sub(y.mean()) ** 2).sum()
                            / tot) for f in ("harness", "loss", "eps")}
    out.append(check("T4 as share of variance of log T50 (SUM, IDX, BIDX, HIER, GREP)",
                     "harness share is the largest",
                     "; ".join(f"{k}: " + ", ".join(f"{a} {b:.2f}" for a, b in v.items())
                               for k, v in vd.items()),
                     all(v["harness"] == max(v.values()) for v in vd.values())))
    idx_gain = np.log(P[["IDX", "BIDX", "HIER", "GREP"]].max(1) / P[["IDX", "BIDX", "HIER", "GREP"]].min(1))
    big = idx_gain[idx_gain > np.log(1.25)]
    out.append(check("the index class matters", "horizons of IDX, BIDX, HIER, GREP differ",
                     f"more than 25% apart in {100 * len(big) / len(idx_gain):.0f}% of the cells; "
                     f"largest factor {np.exp(idx_gain.max()):.1f} at 1-r={idx_gain.idxmax()[0]:g}, "
                     f"eps={idx_gain.idxmax()[1]:g}", True, "ext",
                     note="The choice of index matters only for runs long enough to fill the store."))

    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.12]))
    order = ["FULL", "SUM", "IDX", "BIDX", "HIER", "GREP", "GREP+V"]
    for ax, e, tt in ((axs[0], epss[6], f"eps = {epss[6]:g}"), (axs[1], epss[2], f"eps = {epss[2]:g}")):
        for n in order:
            g = d[(d.harness == n) & np.isclose(d.eps, e)].sort_values("loss")
            ax.plot(g.loss, g.T50, ls="none", marker=MARK[n], color=COL[n], ms=5.5 if n == "GREP+V" else 4,
                    label=n)
            ax.plot(g.loss, g.theory, color=COL[n], lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.01, 0.03, 0.1, 0.3], ["0.01", "0.03", "0.1", "0.3"])
        ax.minorticks_off()
        ax.set(xlabel="loss per compaction 1-r", title=tt, ylim=(25, 3000))
        ax.axhline(np.log(2) / e, color=fs.INK2, lw=0.6, ls="--")
    axs[0].set_ylabel("50% horizon (steps)")
    axs[1].legend(fontsize=6.2, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.6)
    ax = axs[2]
    Z = q.pivot(index="eps", columns="loss", values="ratio")
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cm = LinearSegmentedColormap.from_list("d", [fs.ORANGE, "#f2f2f2", fs.BLUE])
    V = np.log2(np.clip(Z.values, 1 / 8, 8))
    im = ax.imshow(V, origin="lower", cmap=cm, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect="auto")
    ax.set_xticks(range(len(Z.columns)), [f"{x:.2g}" for x in Z.columns], rotation=45)
    ax.set_yticks(range(len(Z.index)), [f"{x:.2g}" for x in Z.index])
    ax.grid(False)
    for i in range(V.shape[0]):
        for j_ in range(V.shape[1]):
            ax.text(j_, i, f"{Z.values[i, j_]:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(V[i, j_]) > 1.7 else fs.INK)
    ax.set(xlabel="loss per compaction 1-r", ylabel="baseline error eps",
           title="Store gain / model gain")
    fig.tight_layout()
    save(fig, "e9_map")
    return dict(checks=out, variance_share=vd)


EXPS = dict(E1=E1, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E7=E7, E8=E8, E9=E9)


def main(which):
    global POOL
    RES.mkdir(exist_ok=True)
    path = RES / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    t00 = time.time()
    with Pool(4) as POOL:
        for name in which:
            t0 = time.time()
            r = EXPS[name]()
            r = dict(title=EXPS[name].__doc__.strip(), seconds=round(time.time() - t0, 1), **r)
            r["held"] = sum(c["held"] for c in r["checks"])
            r["failed"] = [c["claim"] + ": " + c["prediction"] for c in r["checks"] if not c["held"]]
            summary[name] = r
            print(f"== {name} {r['seconds']}s  held {r['held']}/{len(r['checks'])}")
            for c in r["checks"]:
                print(("  ok   " if c["held"] else "  FAIL ") + f"[{c['source']}] {c['claim']} | "
                      f"{c['prediction']} | {c['observed']}")
            path.write_text(json.dumps({k: summary[k] for k in EXPS if k in summary}, indent=1,
                                       default=float))
    print(f"total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in EXPS] or list(EXPS))
