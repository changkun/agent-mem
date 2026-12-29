"""Mechanistic simulator of an agent with external memory.

The simulator does not use any closed form from docs/SPEC.md. It moves tokens
into a context, compacts when the trigger is reached, keeps one state per fact
(intact, absent, corrupt), writes one segment to the store per compaction, pays
the token cost of the index, and performs lookups by picking the best match.

Many replicate agents run in lock step. Each replicate has its own context
size, its own compaction times and its own facts. Array axis 0 is always the
replicate.

Units: tokens for sizes, steps for time. Step t uses facts 0..t-1 and creates
fact t.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import ndtri

INTACT, ABSENT, CORRUPT = 0, 1, 2
MISS, OK, WRONG = 0, 1, 2


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    """Properties of the model. They do not depend on the harness."""
    r: float = 0.90        # an intact fact stays intact at one compaction
    cx: float = 0.10       # share of losses that are corruptions, x = cx*(1-r)
    eps: float = 0.0       # baseline failure per step (A7)
    rot: float = 0.0       # extra failure per token in context at step start
    dprime: float = 3.5    # separation of the true annotation from a distractor
    hop_dprime: float = 3.5  # same, for one hop of a hierarchical index
    pkey: float = 0.97     # the search key is formed correctly
    u: float = 0.20        # a wrong segment yields a wrong value that is accepted


@dataclass(frozen=True)
class Harness:
    """Design choices. index is one of full, none, flat, bounded, hier, grep."""
    name: str = "GREP"
    index: str = "grep"
    W: float = 40_000
    theta: float = 0.80
    SD: float = 6_000      # system prompt plus tool descriptions
    sigma: float = 2_000   # summary size
    R: float = 2_000       # tokens reloaded after a compaction
    e: float = 200         # tokens per index entry
    J: int = 16            # labels of the bounded index
    b: int = 8             # fan-out of the hierarchical index
    m_open: int = 1        # files opened per lookup under one bounded label
    kappa: float = 0.0     # collision rate of the search key
    m: int = 1             # rounds of attempts per step
    log_retry: float = 0.0  # if > 0: rounds at step t = ceil(log_retry*ln(t+2))
    v: float = 0.0         # an error is detected before use
    c_check: float = 0.0   # tokens per round of checks (0: checks are free)
    compaction: str = "recursive"  # or rebuild (summary from the raw log)
    budget: int = 0        # if > 0: the summary holds at most this many facts


@dataclass(frozen=True)
class Task:
    g: float = 1_000       # tokens produced per step
    c: float = 1_000       # tokens per lookup (per hop for hier)
    d: int = 2             # fact slots per step
    pneed: float = 0.10    # each slot needs a fact with this probability
    lag: str = "geom"      # geom, uniform, power
    lagpar: float = 1 / 30  # geom: rate per step. power: exponent
    T: int = 2_000         # maximum steps


@dataclass(frozen=True)
class Stress:
    """Violations of the assumptions. All zero means A1 to A7 hold."""
    loss_disp: float = 0.0     # A1: over-dispersion of losses shared by all facts
    burst_cv: float = 0.0      # coefficient of variation of tokens per step
    retry_stuck: float = 0.0   # A1: an access repeats the same query for ever
    predict: float = 0.0       # A4: r becomes r + predict*(1-r) for needed facts
    refresh: bool = False      # an accessed fact is put back into the context
    false_belief: float = 0.0  # A3: an absent fact is taken as present
    derive: bool = False       # A6: a wrong step does not stop the run, its
    #                            new fact is corrupt


@dataclass
class Result:
    t_fail: np.ndarray            # first failed step, T if none
    cause: np.ndarray             # 0 none, 1 failure, 2 overflow
    K_fail: np.ndarray            # compactions at the end of the replicate
    age_n: np.ndarray             # accesses by age in compactions
    age_ok: np.ndarray            # accesses that ended correct, by age
    K_steps: np.ndarray           # steps by number of compactions so far
    K_fails: np.ndarray           # failed steps by number of compactions so far
    look_n: np.ndarray            # lookups by number of segments in the store
    look_ok: np.ndarray           # lookups that found the right segment
    t_n: np.ndarray               # replicates observed at step t
    t_f: np.ndarray               # failures at step t
    t_nc: np.ndarray              # same, only replicates without earlier failure
    t_fc: np.ndarray
    compactions: float            # mean compactions per step
    lookups: float                # mean lookups per step
    rounds: float                 # mean rounds per step
    tokens: float                 # mean tokens added per step
    over_window: float            # share of steps whose context passed W
    steps: int                    # total simulated steps
    extra: dict = field(default_factory=dict)

    @property
    def R(self):
        return len(self.t_fail)


# --------------------------------------------------------------------------
# lookup mechanisms
# --------------------------------------------------------------------------
def _best_of(rng, n, dprime):
    """True if a target score N(d',1) beats the best of n-1 N(0,1) distractors.

    The maximum of n-1 normals is drawn exactly by inverting its cdf.
    """
    n = np.asarray(n, dtype=float)
    x = rng.standard_normal(n.shape) + dprime
    U = rng.random(n.shape)
    with np.errstate(divide="ignore"):
        y = np.where(n > 1, ndtri(U ** (1.0 / np.maximum(n - 1, 1))), -np.inf)
    return x > y


def lookup(rng, n, h: Harness, mod: Model):
    """One lookup in a store of n segments (n is an array, all n >= 1).

    Returns (outcome, calls): outcome in {MISS, OK, WRONG}, calls = tool calls.
    """
    n = np.asarray(n, dtype=np.int64)
    calls = np.ones(n.shape)
    if h.index in ("none", "full"):
        return np.zeros(n.shape, dtype=np.int8), np.zeros(n.shape)
    if h.index == "flat":
        hit = _best_of(rng, n, mod.dprime)
    elif h.index == "grep":
        key_ok = rng.random(n.shape) < mod.pkey
        others = rng.binomial(n - 1, h.kappa) if h.kappa > 0 else np.zeros(n.shape)
        hit = key_ok & (rng.random(n.shape) * (others + 1) < 1)
    elif h.index == "bounded":
        labels = np.minimum(h.J, n)
        right = _best_of(rng, labels, mod.dprime)
        # files are spread evenly over the labels; the target is a random file
        lo, rem = n // labels, n % labels
        size = lo + (rng.random(n.shape) < rem * (lo + 1) / n)
        opened = np.minimum(h.m_open, size)
        hit = right & (rng.random(n.shape) * size < opened)
        calls = opened.astype(float)
    elif h.index == "hier":
        hit = np.ones(n.shape, dtype=bool)
        left = n.copy()
        calls = np.zeros(n.shape)
        # walk from the leaf level to the root; every level but the root is full
        while (left > 1).any():
            here = left > 1
            fan = np.minimum(left, h.b)
            hit &= ~here | _best_of(rng, fan, mod.hop_dprime)
            calls += here
            left = np.where(here, -(-left // h.b), 1)
        calls = np.maximum(calls, 1)
    else:
        raise ValueError(h.index)
    wrong = ~hit & (rng.random(n.shape) < mod.u)
    return np.where(hit, OK, np.where(wrong, WRONG, MISS)).astype(np.int8), calls


def index_tokens(h: Harness, n):
    n = np.asarray(n, dtype=float)
    if h.index == "flat":
        return h.e * n
    if h.index == "bounded":
        return h.e * np.minimum(n, h.J)
    if h.index == "hier":
        return h.e * np.minimum(n, h.b)
    return 0.0 * n


class KeyStore:
    """Explicit search by content. A search returns every file whose key equals
    the key of the target, and one of them is opened at random.

    vocab=None: all keys differ. Otherwise each key is drawn from vocab values.
    """

    def __init__(self, rng, n, vocab=None):
        self.rng = rng
        self.key = rng.permutation(n) if vocab is None else rng.integers(0, vocab, n)
        self.order = np.argsort(self.key)
        self.sorted = self.key[self.order]

    def search(self, target):
        k = self.key[target]
        lo = np.searchsorted(self.sorted, k, side="left")
        hi = np.searchsorted(self.sorted, k, side="right")
        return self.order[self.rng.integers(lo, hi)] == target


class VectorStore:
    """Explicit store: each segment has a latent topic and a noisy annotation.

    z_i ~ N(0, I). annotation a_i = z_i + sa*noise. query = z_target + sq*noise.
    A lookup returns the segment with the largest inner product. Nothing about
    the success rate is assumed. tree() groups the segments in the order in
    which they were written and labels an inner node with the mean of the
    annotations below it.
    """

    def __init__(self, rng, n, dim=48, sa=1.0, sq=1.0):
        self.rng, self.n, self.dim, self.sq = rng, n, dim, sq
        self.z = rng.standard_normal((n, dim)).astype(np.float32)
        self.a = self.z + sa * rng.standard_normal((n, dim)).astype(np.float32)

    def query(self, target):
        noise = self.rng.standard_normal((len(target), self.dim)).astype(np.float32)
        return self.z[target] + self.sq * noise

    def flat(self, target):
        return np.argmax(self.query(target) @ self.a.T, axis=1) == target

    def tree(self, target, b):
        """Chronological tree with mean-of-children labels. n must be b^depth."""
        q = self.query(target)
        depth = int(round(np.log(self.n) / np.log(b)))
        assert b ** depth == self.n
        ok = np.ones(len(target), dtype=bool)
        for lev in range(depth, 0, -1):
            size = b ** (lev - 1)                 # leaves below one child
            lab = self.a.reshape(-1, size, self.dim).mean(1)
            child = target // size
            first = child - child % b
            idx = first[:, None] + np.arange(b)[None, :]
            sc = np.einsum("ij,ikj->ik", q, lab[idx])
            ok &= sc.argmax(1) == child % b
        return ok


def topic_tree_success(rng, n_q, b, depth, dim=48, sa=1.0, sq=1.0):
    """Tree whose labels are fresh topic vectors at every level.

    This is a tree where siblings are as easy to tell apart at the root as at
    the leaves. One hop compares the query topic of that level with b labels.
    """
    ok = np.ones(n_q, dtype=bool)
    for _ in range(depth):
        z = rng.standard_normal((n_q, b, dim)).astype(np.float32)
        a = z + sa * rng.standard_normal(z.shape).astype(np.float32)
        q = z[:, 0] + sq * rng.standard_normal((n_q, dim)).astype(np.float32)
        ok &= np.einsum("ij,ikj->ik", q, a).argmax(1) == 0
    return ok


# --------------------------------------------------------------------------
# lags
# --------------------------------------------------------------------------
def lag_window(task: Task):
    if task.lag == "geom":
        return int(min(task.T, np.ceil(16.0 / task.lagpar) + 1))
    return task.T


def sample_lag(rng, task: Task, t, size):
    """Lag in steps, 1..min(t, window), from the chosen law cut at the history."""
    top = min(t, lag_window(task))
    if task.lag == "uniform":
        return rng.integers(1, top + 1, size=size)
    if task.lag == "geom":
        p = task.lagpar
        U = rng.random(size) * -np.expm1(top * np.log1p(-p))
        return np.clip(np.ceil(np.log1p(-U) / np.log1p(-p)), 1, top).astype(np.int64)
    if task.lag == "power":
        cdf = np.cumsum(np.arange(1, top + 1, dtype=float) ** (-task.lagpar))
        return np.searchsorted(cdf, rng.random(size) * cdf[-1], side="left") + 1
    raise ValueError(task.lag)


# --------------------------------------------------------------------------
# compaction
# --------------------------------------------------------------------------
def _compact(rng, sub, h: Harness, mod: Model, st: Stress, needed):
    """New states of the facts in sub (rows: replicates, columns: facts)."""
    U = rng.random(sub.shape, dtype=np.float32)
    cand = np.ones(sub.shape, bool) if h.compaction == "rebuild" else sub == INTACT
    if h.budget > 0:
        # the summary keeps at most budget facts, chosen blindly
        key = np.where(cand, U, 2.0)
        if sub.shape[1] > h.budget:
            cut = np.partition(key, h.budget - 1, axis=1)[:, h.budget - 1:h.budget]
            keep = key <= np.minimum(cut, 1.0)
        else:
            keep = cand
        U2 = rng.random(sub.shape, dtype=np.float32)
        new = np.where(keep, INTACT, np.where(U2 < mod.cx, CORRUPT, ABSENT))
    else:
        r = np.full((sub.shape[0], 1), mod.r)
        if st.loss_disp > 0:
            nu = 1 / st.loss_disp - 1
            r = rng.beta(mod.r * nu, (1 - mod.r) * nu, size=r.shape)
        if st.predict > 0:
            r = np.where(needed, r + st.predict * (1 - r), r)
        frac_a = (1 - mod.cx) * (1 - r)
        new = np.where(U < r, INTACT, np.where(U < r + frac_a, ABSENT, CORRUPT))
    return np.where(cand, new, sub).astype(np.int8)


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------
def simulate(h: Harness, mod: Model, task: Task, R=1000, seed=0,
             st: Stress = Stress(), stop_at_failure=True, kmax=4000) -> Result:
    """Run R replicate agents for at most task.T steps.

    stop_at_failure=True removes a replicate at its first failed step.
    stop_at_failure=False keeps it running. The first failure time is recorded
    in both cases. Runs that overflow the window always stop.
    """
    rng = np.random.default_rng(seed)
    T, d = task.T, task.d
    win = lag_window(task)
    limit = h.W if h.index == "full" else h.theta * h.W
    tol = 1e-6 * h.W       # theta*W is not exact in floating point

    ids = np.arange(R)
    ctx = np.full(R, h.SD, dtype=float)
    K = np.zeros(R, dtype=np.int64)
    state = np.zeros((R, T + 1), dtype=np.int8)
    born = np.zeros((R, T + 1), dtype=np.int32)
    failed = np.zeros(R, bool)

    t_fail = np.full(R, T)
    cause = np.zeros(R, dtype=np.int8)
    K_fail = np.zeros(R, dtype=np.int64)
    age_n = np.zeros(kmax, np.int64)
    age_ok = np.zeros(kmax, np.int64)
    K_steps = np.zeros(kmax, np.int64)
    K_fails = np.zeros(kmax, np.int64)
    look_n = np.zeros(kmax, np.int64)
    look_ok = np.zeros(kmax, np.int64)
    t_n, t_f, t_nc, t_fc = (np.zeros(T, np.int64) for _ in range(4))
    tot_comp = tot_look = tot_round = tot_tok = tot_over = 0.0
    tot_steps = 0

    demand = last_use = None
    if st.predict > 0:       # the whole demand is drawn first so it can be foreseen
        demand = np.zeros((R, T, d), dtype=np.int32)
        last_use = np.full((R, T + 1), -1, dtype=np.int32)
        rows = np.arange(R)
        for t in range(1, T):
            lag = sample_lag(rng, task, t, (R, d))
            lag[rng.random((R, d)) >= task.pneed] = 0
            demand[:, t] = lag
            for j in range(d):
                on = lag[:, j] > 0
                last_use[rows[on], t - lag[on, j]] = t

    def shrink(keep):
        nonlocal ids, ctx, K, state, born, failed, demand, last_use
        ids, ctx, K, failed = ids[keep], ctx[keep], K[keep], failed[keep]
        state, born = state[keep], born[keep]
        if demand is not None:
            demand, last_use = demand[keep], last_use[keep]

    just = np.zeros(R, bool)             # a compaction ran at the last step
    live = np.ones(R, bool)              # rows of the current arrays in play
    for t in range(T):
        if live.sum() < 0.7 * len(live):
            shrink(live)
            just = just[live]
            live = np.ones(len(ids), bool)
        a = np.flatnonzero(live)
        A = len(a)
        if A == 0:
            break

        # hard stop: the next step does not fit, and compaction cannot help
        # because there is none (FULL) or it has just run (fresh context)
        over = (ctx[a] + task.g > limit + tol) & (just[a] | (h.index == "full"))
        just[a] = False
        if over.any():
            x = a[over]
            fresh = ~failed[x]
            t_fail[ids[x[fresh]]] = t
            cause[ids[x[fresh]]] = 2
            K_fail[ids[x[fresh]]] = K[x[fresh]]
            live[x] = False
            a = a[~over]
            A = len(a)
            if A == 0:
                break

        Ka = K[a]
        # ---- needed facts
        if t == 0:
            need = np.zeros((A, d), bool)
            j = np.zeros((A, d), np.int64)
        elif demand is not None:
            lag = demand[a, t]
            need = lag > 0
            j = t - lag.astype(np.int64)
        else:
            need = rng.random((A, d)) < task.pneed
            j = t - sample_lag(rng, task, t, (A, d))
        fs = state[a[:, None], j]
        age = Ka[:, None] - born[a[:, None], j]

        # ---- rounds of attempts. slot d is the memory-free part of the step
        rounds = h.m
        if h.log_retry > 0:
            rounds = int(np.ceil(h.log_retry * np.log(t + 2)))
            rounds = max(rounds, 1)
        base = np.minimum(mod.eps + mod.rot * ctx[a], 1.0)
        res = np.full((A, d + 1), MISS, np.int8)
        res[:, :d][~need | (fs == INTACT)] = OK
        res[:, :d][need & (fs == CORRUPT)] = WRONG
        if st.false_belief > 0:
            fb = need & (fs == ABSENT) & (rng.random((A, d)) < st.false_belief)
            res[:, :d][fb] = WRONG
        stuck = (rng.random((A, d)) < st.retry_stuck) if st.retry_stuck > 0 else None
        looked = np.zeros((A, d), bool)
        ncalls = np.zeros(A)
        redo = np.zeros(A)
        used = np.zeros(A)
        for i in range(rounds):
            open_ = res == MISS
            busy = open_.any(1)
            if not busy.any():
                break
            used += busy
            # memory-free part
            o = np.flatnonzero(open_[:, d])
            if len(o):
                res[o, d] = np.where(rng.random(len(o)) < base[o], WRONG, OK)
                if i > 0:
                    redo[o] += 1
            # lookups
            q = open_[:, :d]
            if stuck is not None and i > 0:
                q = q & ~(stuck & looked)
            rr, cc = np.nonzero(q)
            if len(rr):
                out, calls = lookup(rng, np.maximum(Ka[rr], 1), h, mod)
                res[rr, cc] = out
                kk = np.minimum(Ka[rr], kmax - 1)
                look_n += np.bincount(kk, minlength=kmax)
                look_ok += np.bincount(kk[out == OK], minlength=kmax)
                looked[rr, cc] = True
                ncalls += np.bincount(rr, weights=calls, minlength=A)
            # verification turns an error into an open item. each error is
            # checked once, in the round in which it appears
            if h.v > 0:
                w = (res == WRONG) & (open_ | (i == 0))
                res[w & (rng.random(res.shape) < h.v)] = MISS
        ok = (res == OK)
        fail = ~ok.all(1)

        # ---- records
        kk = np.minimum(age[need], kmax - 1)
        age_n += np.bincount(kk, minlength=kmax)
        age_ok += np.bincount(kk[ok[:, :d][need]], minlength=kmax)
        Kc = np.minimum(Ka, kmax - 1)
        K_steps += np.bincount(Kc, minlength=kmax)
        K_fails += np.bincount(Kc[fail], minlength=kmax)
        first = ~failed[a]
        t_n[t], t_f[t] = A, fail.sum()
        t_nc[t], t_fc[t] = first.sum(), (fail & first).sum()
        new = a[fail & first]
        t_fail[ids[new]] = t
        cause[ids[new]] = 1
        K_fail[ids[new]] = K[new]
        failed[new] = True

        # ---- tokens
        g = np.full(A, task.g)
        if st.burst_cv > 0:
            sh = 1 / st.burst_cv ** 2
            g = rng.gamma(sh, task.g / sh, size=A)
        tok = g + task.c * ncalls + task.g * redo + (h.c_check * used if h.v > 0 else 0.0)
        ctx[a] += tok
        tot_tok += tok.sum()
        tot_over += (ctx[a] > h.W).sum()      # the trigger is only checked after a step
        tot_look += ncalls.sum()
        tot_round += used.sum()
        tot_steps += A

        # ---- the new fact, and refresh of accessed facts
        state[a, t] = np.where(fail & st.derive, CORRUPT, INTACT)
        born[a, t] = Ka
        if st.refresh:
            rr, cc = np.nonzero(need & ok[:, :d])
            state[a[rr], j[rr, cc]] = INTACT
            born[a[rr], j[rr, cc]] = Ka[rr]
            rr, cc = np.nonzero(need & (res[:, :d] == WRONG))
            state[a[rr], j[rr, cc]] = CORRUPT
        if stop_at_failure:
            live[a[fail]] = False

        # ---- compaction
        if h.index != "full":
            c = a[(ctx[a] >= limit - tol) & live[a]]
            if len(c):
                # facts older than the longest lag are never read again
                lo = 0 if h.budget > 0 else max(0, t + 1 - win)
                need_later = None
                if last_use is not None:
                    need_later = last_use[c, lo:t + 1] > t
                state[c, lo:t + 1] = _compact(rng, state[c, lo:t + 1], h, mod, st,
                                              need_later)
                K[c] += 1
                just[c] = True
                ctx[c] = h.SD + h.sigma + h.R + index_tokens(h, K[c])
                tot_comp += len(c)

    left = live & ~failed
    K_fail[ids[left]] = K[left]
    s = max(tot_steps, 1)
    return Result(t_fail, cause, K_fail, age_n, age_ok, K_steps, K_fails, look_n,
                  look_ok, t_n, t_f, t_nc, t_fc, tot_comp / s, tot_look / s, tot_round / s, tot_tok / s,
                  tot_over / s, tot_steps)


# --------------------------------------------------------------------------
# smaller mechanisms that need their own event loop
# --------------------------------------------------------------------------
def retention_probe(rng, rates, weights, N, kmax):
    """Pass N facts through kmax compactions. Each fact has its own fixed rate.

    Returns the number intact after 0..kmax compactions.
    """
    r = rng.choice(np.asarray(rates), size=N, p=np.asarray(weights))
    alive = np.ones(N, bool)
    out = [N]
    for _ in range(kmax):
        alive &= rng.random(N) < r
        out.append(int(alive.sum()))
    return np.array(out)


def budget_probe(rng, cap, per_cycle, cycles, reps, mode="recursive"):
    """Facts under a hard summary budget. per_cycle new facts per cycle.

    Returns intact[k] / total[k] for facts by age, pooled over reps, and the
    recall of the first cohort after each compaction.
    """
    tot = per_cycle * cycles
    alive = np.zeros((reps, tot), bool)
    cohort = [1.0]
    by_age = np.zeros((cycles + 1, 2))
    for c in range(cycles):
        hi = per_cycle * (c + 1)
        alive[:, hi - per_cycle:hi] = True
        cand = alive[:, :hi] if mode == "recursive" else np.ones((reps, hi), bool)
        key = np.where(cand, rng.random((reps, hi)), 2.0)
        if hi > cap:
            cut = np.partition(key, cap - 1, axis=1)[:, cap - 1:cap]
            alive[:, :hi] = key <= np.minimum(cut, 1.0)
        else:
            alive[:, :hi] = cand
        cohort.append(alive[:, :per_cycle].mean())
    ages = cycles - np.arange(tot) // per_cycle
    for k in range(1, cycles + 1):
        by_age[k] = alive[:, ages == k].sum(), reps * per_cycle
    return by_age, np.array(cohort)


def contamination(rng, d, v, s, x0, N, gens, reps, mode="generation"):
    """Derived facts. Each new fact reads d facts and is wrong if any input is
    wrong or a new error (probability s) occurs, unless verification (v)
    repairs it.

    generation: N new facts per generation, inputs from the last generation.
    history: one long log, inputs uniform over the whole past.
    Returns the corrupt fraction, shape (reps, gens+1).
    """
    out = np.zeros((reps, gens + 1))
    if mode == "generation":
        cur = np.zeros((reps, N), bool)
        cur[:, :int(round(x0 * N))] = True
        out[:, 0] = cur.mean(1)
        rows = np.arange(reps)[:, None]
        for t in range(gens):
            bad = rng.random((reps, N)) < s
            for _ in range(d):
                bad |= cur[rows, rng.integers(0, N, (reps, N))]
            cur = bad & (rng.random((reps, N)) >= v)
            out[:, t + 1] = cur.mean(1)
        return out
    log = np.zeros((reps, N * (gens + 1)), bool)
    log[:, :int(round(x0 * N))] = True
    rows = np.arange(reps)
    out[:, 0] = log[:, :N].mean(1)
    for i in range(N, N * (gens + 1)):
        bad = rng.random(reps) < s
        for _ in range(d):
            bad |= log[rows, rng.integers(0, i, reps)]
        log[:, i] = bad & (rng.random(reps) >= v)
        if (i + 1) % N == 0:
            out[:, (i + 1) // N - 1] = log[:, i + 1 - N:i + 1].mean(1)
    return out


def working_set(rng, d, per_ctx, r, reps, max_comp=2000):
    """One step needs d looked-up facts present at the same time.

    Lookups fill the context. After per_ctx lookups a compaction runs and each
    fact already collected stays with probability r. Lost facts are looked up
    again. Returns compactions until the step can run (max_comp if never).
    """
    have = np.zeros(reps, np.int64)
    comps = np.zeros(reps, np.int64)
    live = np.ones(reps, bool)
    for _ in range(max_comp):
        done = have + per_ctx >= d
        live &= ~done
        if not live.any():
            break
        i = np.flatnonzero(live)
        have[i] = rng.binomial(have[i] + per_ctx, r)
        comps[i] += 1
    return comps


HARNESSES = {
    "FULL": Harness("FULL", "full"),
    "SUM": Harness("SUM", "none"),
    "IDX": Harness("IDX", "flat"),
    "BIDX": Harness("BIDX", "bounded"),
    "HIER": Harness("HIER", "hier"),
    "GREP": Harness("GREP", "grep"),
}

__all__ = [n for n in dir() if not n.startswith("_")]
assert replace  # re-exported for callers
