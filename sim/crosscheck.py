"""Independent check of three core results: R2, H6 and P1.

    python3 sim/crosscheck.py        about 2 minutes on 4 free cores

This file imports nothing from agentsim.py or theory.py. The formulas are typed
again from docs/SPEC.md. The method differs from agentsim.py on purpose:

- one agent at a time in plain Python, with the random module;
- the state of a fact is worked out only when the fact is read, by one coin per
  compaction since the last look (agentsim redraws all facts at a compaction);
- the store is a dict from key to file. A wrong key either names another file,
  which gives a wrong value, or names nothing;
- for P1, the coins for "is a fact needed" and "does rot strike" are replaced by
  their probabilities, which removes most of the noise.

It writes results/crosscheck.csv and compares with the files of run_all.py.
"""
import csv
import math
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
INTACT, ABSENT, CORRUPT = "intact", "absent", "corrupt"


class Agent:
    """Facts 0, 1, 2, ... one per step. A compaction runs every L steps."""

    def __init__(self, seed, L, r, cx, q=0.0, u=0.0, m=1, v=0.0):
        self.rnd = random.Random(seed)
        self.L, self.r, self.cx, self.q, self.u, self.m, self.v = L, r, cx, q, u, m, v
        self.K, self.fill, self.born, self.seen = 0, 0, [], {}
        self.store = {}                     # key of a segment -> set of its facts

    def end_step(self):
        self.born.append(self.K)
        self.store.setdefault(self.K, set()).add(len(self.born) - 1)
        self.fill += 1
        if self.fill == self.L:
            self.K, self.fill = self.K + 1, 0

    def state(self, j):
        """State of fact j now. One coin per compaction since the last look."""
        at, s = self.seen.get(j, (self.born[j], INTACT))
        while s is INTACT and at < self.K:
            at += 1
            if self.rnd.random() >= self.r:
                s = CORRUPT if self.rnd.random() < self.cx else ABSENT
        self.seen[j] = (self.K, s)
        return s

    def search(self, j):
        """True: right value. False: wrong value. None: nothing found."""
        key = self.born[j]
        if self.rnd.random() >= self.q:     # a wrong key: a neighbour file or nothing
            other = key + 1 if key + 1 in self.store else key - 1
            key = other if self.rnd.random() < self.u else -1
        found = self.store.get(key)
        return None if found is None else j in found

    def access(self, j):
        s = self.state(j)
        value = {INTACT: True, CORRUPT: False, ABSENT: None}[s]
        for i in range(self.m):
            if value is None and self.q > 0:
                value = self.search(j)
            if value is False and self.rnd.random() < self.v:
                value = None                # the error is seen and can be retried
            if value is not None:
                break
        return value is True


def by_age(a):
    """R2: success by age. Uniform lag, cycle of 22 steps."""
    seed, r, cx, q, T, runs = a
    n, ok = [0] * 41, [0] * 41
    for i in range(runs):
        ag = Agent(1000 * seed + i, 22, r, cx, q, 0.2)
        for t in range(T):
            if t and ag.rnd.random() < 0.4:
                j = ag.rnd.randrange(t)
                k = ag.K - ag.born[j]
                good = ag.access(j)
                if k <= 40:
                    n[k] += 1
                    ok[k] += good
            ag.end_step()
    return np.array([n, ok])


def retries(a):
    """H6: every fact older than one compaction is absent. Count successes."""
    seed, q, u, v, m, runs = a
    ag = Agent(seed, 5, 0.0, 0.0, q, u, m, v)
    for _ in range(50):
        ag.end_step()
    return sum(ag.access(ag.rnd.randrange(40)) for _ in range(runs)), runs


def phases(a):
    """P1: mean of prod(1 - 0.1*failed) over two reads, by place in the cycle."""
    seed, r, q, lag, L, runs = a
    ok, warm = np.zeros(L), 5 * lag
    T = L * math.ceil((warm + 1500) / L)
    for i in range(runs):
        ag = Agent(1000 * seed + i, L, r, 0.1, q, 0.2)
        for t in range(T):
            if t >= T - L * (1500 // L or 1):
                p = 1.0
                for _ in range(2):
                    j = -1
                    while j < 0:            # lag law cut at the start of the run
                        j = t - 1 - int(math.log(1 - ag.rnd.random()) / math.log(1 - 1 / lag))
                    p *= 1.0 if ag.access(j) else 0.9
                ok[ag.fill] += p
            ag.end_step()
    return ok / (runs * (1500 // L or 1))


def best_length(Ls, ok, beta):
    """Smallest failure rate over L: degree 6 in log L, then a fine grid."""
    h = [np.mean(1 - (1 - np.minimum(1, beta * (10 + np.arange(L)))) * o) for L, o in zip(Ls, ok)]
    c = np.polyfit(np.log(Ls), np.log(h), 6)
    g = np.linspace(math.log(Ls[0]), math.log(Ls[-1]), 5000)
    return float(np.exp(g[np.polyval(c, g).argmin()]))


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def main():
    rows, bad = [], 0

    def add(result, case, here, se, spec, other, tol):
        """Here against the spec formula and against run_all.py."""
        nonlocal bad
        rows.append(dict(result=result, case=case, crosscheck=here, se=se, spec=spec, run_all=other))
        bad += abs(here - spec) > tol if spec is not None else abs(here / other - 1) > tol

    with Pool(4) as pool:
        # R2
        for nm, q in (("SUM", 0.0), ("GREP", 0.97), ("GREP low q", 0.6)):
            n, ok = sum(pool.map(by_age, [(s, 0.85, 0.1, q, 1800, 150) for s in range(8)]))
            old = {int(x["k"]): float(x["S"]) for x in read("e1a_access_by_age.csv") if x["arm"] == nm}
            k = np.arange(41)
            th, p = 0.9 * q + (1 - 0.9 * q) * 0.85 ** k, ok / n
            se = np.sqrt(th * (1 - th) / n)
            z = ((p - th) / np.where(se > 0, se, 1))[1:]
            for i in k:
                add("R2", f"{nm} k={i}", p[i], se[i], th[i], old[i], 5 * se[i] + 1e-12)
            print(f"R2 {nm:10s} max |here-spec| {abs(p - th).max():.4f}, chi2 {sum(z * z):.0f} on 40; "
                  f"max |here-run_all| {max(abs(p[i] - old[i]) for i in k):.4f}")
        # H6
        old = read("e4_retries.csv")
        cases = [(float(x["q"]), float(x["s"]) / (1 - float(x["q"])), float(x["v"]), int(x["m"])) for x in old]
        got = pool.map(retries, [(i, *c, 200_000) for i, c in enumerate(cases)])
        for (q, u, v, m), (ok, n), x in zip(cases, got, old):
            s = (1 - q) * u * (1 - v)
            th = q * (1 - (1 - q - s) ** m) / (q + s)
            se = math.sqrt(th * (1 - th) / n)
            add("H6", f"q={q} s={s:.3f} v={v} m={m}", ok / n, se, th, float(x["success"]), 5 * se)
        h6 = [r for r in rows if r["result"] == "H6"]
        print(f"H6 {len(h6)} cases: max |here-spec| {max(abs(r['crosscheck'] - r['spec']) for r in h6):.4f}, chi2 "
              f"{sum(((r['crosscheck'] - r['spec']) / r['se']) ** 2 for r in h6):.0f}; max |here-run_all| "
              f"{max(abs(r['crosscheck'] - r['run_all']) for r in h6):.4f}")
        # P1. ell = 0.2 reads per step * mean lag * (1-r) * (1 - 0.9 q)
        Ls = [2, 3, 4, 5, 7, 9, 12, 15, 19, 24, 30, 38, 48, 60, 75, 95, 120, 150]
        opt = read("e5_optimum.csv")
        for nm, r, q, lag in (("GREP", 0.95, 0.97, 30), ("SUM", 0.95, 0.0, 30), ("SUM", 0.6, 0.0, 100)):
            res = pool.map(phases, [(100 * b + i, r, q, lag, L, 60) for b in range(4)
                                    for i, L in enumerate(Ls)], chunksize=1)
            batch = [res[b * len(Ls):(b + 1) * len(Ls)] for b in range(4)]
            mean = [np.mean([b[i] for b in batch], axis=0) for i in range(len(Ls))]
            ell = 0.2 * lag * (1 - r) * (1 - 0.9 * q)
            for x in opt:
                if x["harness"] == nm and float(x["r"]) == r:
                    beta = float(x["beta"])
                    here = best_length(Ls, mean, beta)
                    se = np.std([best_length(Ls, b, beta) for b in batch], ddof=1) / 2
                    emp, law = float(x["L_emp"]), math.sqrt(2 * ell / beta)
                    add("P1", f"{nm} r={r} beta={beta:g}", here, se, None, emp, 0.10)
                    rows[-1]["spec"] = law
                    print(f"P1 {nm:4s} r={r} beta={beta:<7g} best L here {here:5.1f} +- {1.96 * se:4.1f}, "
                          f"run_all {emp:5.1f}, sqrt(2 ell/beta) {law:5.1f}")
    with open(RES / "crosscheck.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{bad} of {len(rows)} comparisons outside the tolerance")
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
