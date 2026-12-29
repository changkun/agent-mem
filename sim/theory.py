"""Closed forms from docs/SPEC.md, and the hazard curve built from them.

Nothing here draws random numbers. Names in brackets, such as [R2], are the
claim names of the spec. Functions marked [ext] are corrections or extensions
that the simulator showed to be needed. They are not in the spec.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import norm

from agentsim import Harness, Model, Stress, Task, index_tokens, lag_window


# ---------------------------------------------------------------- retention
def states(k, r, cx):
    """[R1] phi, alpha, chi after k compactions."""
    phi = np.asarray(r, float) ** k
    return phi, (1 - cx) * (1 - phi), cx * (1 - phi)


def S_R2(k, r, cx, q):
    """[R2] success of one access."""
    qt = q * (1 - cx)
    return qt + (1 - qt) * np.asarray(r, float) ** k


def R7(r, omega):
    """[R7] mean of r^k when the age is geometric with ratio omega."""
    return (1 - omega) / (1 - omega * r)


def R7_phase(r, delta, L):
    """[ext] mean of r^k when the lag is geometric in steps, not compactions.

    delta: rate per step, L: steps per cycle. The use falls at a uniform phase
    of its cycle. Exact for integer L.
    """
    lam = 1 - delta
    om = lam ** L
    # position p = 0..L-1 in the cycle; lag l = 1.. ; age 0 iff l <= p
    # P(age>=1) = mean_p lam^p = (1-om)/(L*delta)
    p1 = (1 - om) / (L * delta)
    return 1 - p1 + p1 * r * (1 - om) / (1 - om * r)


def mix_phi(k, rates, weights):
    """[R5] mean retention of a mixture."""
    k = np.asarray(k, float)
    return (np.asarray(weights)[:, None] * np.asarray(rates)[:, None] ** k[None, :]).sum(0)


# ---------------------------------------------------------------- lookup
def q_flat(n, dp, sd=1.0):
    """[ext] best of n: target N(d',sd^2) against n-1 distractors N(0,1)."""
    n = np.atleast_1d(np.asarray(n, float))
    x = np.linspace(dp - 9 * sd, dp + 9 * sd, 4001)
    w = norm.pdf(x, dp, sd)
    lc = log_ndtr(x)
    y = w[None, :] * np.exp((n[:, None] - 1) * lc[None, :])
    return np.trapezoid(y, x, axis=1)


def vector_dprime(dim, sa, sq):
    """[ext] mean and sd of the target score in agentsim.VectorStore.

    Scores are q.a/|q| in units of the distractor sd. No fitted parameter.
    """
    c = 1 + sq ** 2
    norm_q = np.sqrt(c * (dim - 0.5))
    mean = norm_q / c / np.sqrt(1 + sa ** 2)
    var = (sa ** 2 + sq ** 2 / c + 0.5 / c) / (1 + sa ** 2)
    return mean, np.sqrt(var)


def q_grep(n, pkey, kappa):
    """[ext of K5] uniform pick among the true match and Bin(n-1, kappa) others."""
    n = np.asarray(n, float)
    if kappa == 0:
        return pkey * np.ones_like(n)
    return pkey * -np.expm1(n * np.log1p(-kappa)) / (n * kappa)


def q_bounded(n, J, m):
    """[K3] upper bound J*m/n, cut at 1."""
    return np.minimum(1.0, J * m / np.asarray(n, float))


def q_hier(n, b, p):
    """[K4] p^(log_b n) = n^(-gamma)."""
    return np.asarray(n, float) ** (np.log(p) / np.log(b))


def q_hier_exact(n, b, dp):
    """[ext] product over the levels of a tree whose root may be partly full."""
    out = []
    for x in np.atleast_1d(np.asarray(n, int)):
        p = 1.0
        while x > 1:
            p *= q_flat(min(x, b), dp)[0]
            x = -(-x // b)
        out.append(p)
    return np.array(out)


def lookup_qs(n, h: Harness, mod: Model):
    """q(n), s(n) and tool calls per lookup for a harness."""
    n = np.maximum(np.atleast_1d(np.asarray(n, float)), 1)
    calls = np.ones_like(n)
    if h.index in ("none", "full"):
        return 0 * n, 0 * n, 0 * n
    if h.index == "flat":
        q = q_flat(n, mod.dprime)
    elif h.index == "grep":
        q = q_grep(n, mod.pkey, h.kappa)
    elif h.index == "bounded":
        q = q_flat(np.minimum(n, h.J), mod.dprime) * q_bounded(n, h.J, h.m_open)
        calls = np.minimum(h.m_open, np.maximum(n / h.J, 1))
    elif h.index == "hier":
        q = q_hier_exact(n, h.b, mod.hop_dprime)
        calls = np.maximum(np.ceil(np.log(n) / np.log(h.b) - 1e-9), 1)
    return q, (1 - q) * mod.u, calls


def attempts(q, s, m):
    """[H6] success within m independent attempts."""
    q, s = np.asarray(q, float), np.asarray(s, float)
    if m <= 0:
        return 0 * q
    tot = q + s
    return np.where(tot > 0, q * (1 - (1 - tot) ** m) / np.where(tot > 0, tot, 1), 0.0)


def n_attempts(q, s, m):
    tot = np.asarray(q + s, float)
    if m <= 0:
        return 0 * tot
    return np.where(tot > 0, (1 - (1 - tot) ** m) / np.where(tot > 0, tot, 1), m)


# ---------------------------------------------------------------- capacity
def K2_steps(h: Harness, g):
    """[K2] bound on the steps of a flat append index."""
    Bp = h.theta * h.W - h.SD - h.sigma - h.R
    return (Bp + h.e / 2) ** 2 / (2 * h.e * g)


# ---------------------------------------------------------------- policy
def P1_L(ell, beta):
    return np.sqrt(2 * ell / beta)


def P1_h(L, h0, beta, ell):
    return h0 + beta * L / 2 + ell / L


def ell_pending(d_eff, mean_lag, r, qt):
    """[ext] loss of one compaction = pending demand * loss * failed recovery.

    By Little's law d_eff*mean_lag accesses are pending at any time: the fact
    exists and its use is still to come.
    """
    return d_eff * mean_lag * (1 - r) * (1 - qt)


def P1_shifted(ell, beta, r, mean_lag):
    """[ext] best cycle length when the loss per step saturates at small L.

    For small L/mean_lag the loss rate is (ell/r)/(L + L0) with
    L0 = (1-r)/r*mean_lag, not ell/L. Then L* = sqrt(2 ell/(r beta)) - L0. A
    value of 0 means that there is no inner optimum: compact as often as
    possible.
    """
    return np.maximum(np.sqrt(2 * ell / (r * beta)) - (1 - r) / r * mean_lag, 0.0)


def P3_bound(x0, d, v, s):
    rho = d * (1 - v)
    return max(x0, (1 - v) * s / (1 - rho)) if rho < 1 else 1.0


def mean_field(x, d, v, s):
    return (1 - v) * (1 - (1 - s) * (1 - x) ** d)


def P4_fixed(v):
    return max(0.0, (1 - 2 * v) / (1 - v)) if v < 1 else 0.0


def P5_y(g, M, r, delta, Bp):
    """[P5] compactions per step."""
    ell = 1 - r
    F = lambda y: (g + M * y * ell / (delta + y * ell)) / Bp - y
    return brentq(F, 1e-12, (g + M) / Bp + 1e-9)


# ---------------------------------------------------------------- horizon
def lag_cdf(task: Task, t):
    """cdf of the lag at step t, as a function of the lag."""
    top = min(t, lag_window(task))
    if task.lag == "uniform":
        return lambda l: np.clip(l, 0, top) / top
    if task.lag == "geom":
        lam = np.log1p(-task.lagpar)
        z = -np.expm1(top * lam)
        return lambda l: -np.expm1(np.clip(l, 0, top) * lam) / z
    c = np.concatenate([[0], np.cumsum(np.arange(1, lag_window(task) + 1, dtype=float)
                                       ** (-task.lagpar))])
    return lambda l: c[np.clip(l, 0, top).astype(int)] / c[top]


def hazard_curve(h: Harness, mod: Model, task: Task, T=None, st: Stress = Stress()):
    """Predicted hazard of every step from R1, R2, H6 and the K-laws.

    Tokens follow their mean, so the compaction times are deterministic.
    Every access is treated as an access to a fresh fact (A1).
    Returns (hazard, K). The hazard is 1 after an overflow.
    st.false_belief and st.retry_stuck are [ext]; other stresses are ignored.
    """
    assert h.c_check == 0, "the token cost of checks is not in this formula"
    T = T or task.T
    limit = h.W if h.index == "full" else h.theta * h.W
    tol = 1e-6 * h.W
    ctx, K, starts = h.SD, 0, [0]
    hz, Ks = np.ones(T), np.zeros(T, int)
    cache = {}
    for t in range(T):
        fresh = K > 0 and starts[-1] == t
        if ctx + task.g > limit + tol and (fresh or h.index == "full"):
            Ks[t:] = K
            break
        M = h.m
        if h.log_retry > 0:
            M = max(1, int(np.ceil(h.log_retry * np.log(t + 2))))
        if (K, M) not in cache:
            q, s, calls = (x[0] for x in lookup_qs(max(K, 1), h, mod))
            sv = s * (1 - h.v)
            QM, QM1 = attempts(q, sv, M), attempts(q, sv, M - 1)
            sk = st.retry_stuck           # such an access has one lookup, not M
            if sk > 0:
                QM, QM1 = ((1 - sk) * a + sk * attempts(q, sv, min(b, 1))
                           for a, b in ((QM, M), (QM1, M - 1)))
            nM, nM1 = n_attempts(q, sv, M), n_attempts(q, sv, M - 1)
            ph, al, ch = states(np.arange(K + 1), mod.r, mod.cx)
            if h.compaction == "rebuild":
                ph[1:], al[1:], ch[1:] = ph[min(1, K)], al[min(1, K)], ch[min(1, K)]
            fb = st.false_belief
            S = ph + al * ((1 - fb) * QM + fb * h.v * QM1) + ch * h.v * QM1
            N = calls * (al * ((1 - fb) * nM + fb * h.v * nM1) + ch * h.v * nM1)
            cache[(K, M)] = S[::-1], N[::-1]      # index = birth cycle
        S, N = cache[(K, M)]
        dem = task.d * task.pneed if t > 0 else 0.0
        fail_acc = calls_t = 0.0
        if t > 0:
            F = lag_cdf(task, t)
            edge = np.array(starts + [t], dtype=float)
            w = F(t - edge[:-1]) - F(t - edge[1:])
            fail_acc = 1 - (w * S).sum()
            calls_t = dem * (w * N).sum()
        e = min(1.0, mod.eps + mod.rot * ctx)
        ev = e * h.v
        base_ok = (1 - e) * (1 - ev ** M) / (1 - ev)
        redo = ev * (1 - ev ** (M - 1)) / (1 - ev)
        hz[t] = 1 - base_ok * (1 - (task.pneed if t else 0) * fail_acc) ** task.d
        Ks[t] = K
        ctx += task.g * (1 + redo) + task.c * calls_t
        if h.index != "full" and ctx >= limit - tol:
            K += 1
            starts.append(t + 1)
            ctx = h.SD + h.sigma + h.R + float(index_tokens(h, K))
    return hz, Ks


def survival(hz):
    """P(T) for T = 0..len(hz)."""
    return np.concatenate([[1.0], np.cumprod(1 - hz)])


def horizon(hz, tau=0.5):
    """Largest T with P(T) >= tau, or len(hz) if P never falls below tau."""
    i = np.flatnonzero(survival(hz) < tau)
    return int(i[0]) - 1 if len(i) else len(hz)


assert quad  # used by the tests as an independent check of q_flat
