"""Tests of the simulator. Run with: python3 -m pytest sim/test_sim.py

Mechanism tests check the simulator against facts that do not need the theory.
Agreement tests compare it with the closed forms at a fixed seed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentsim as S  # noqa: E402
import theory as Th  # noqa: E402
from agentsim import HARNESSES, Model, Stress, Task, replace, simulate  # noqa: E402


# ------------------------------------------------------------- mechanisms
def test_same_seed_same_result():
    a = simulate(HARNESSES["IDX"], Model(eps=1e-3), Task(T=200), R=50, seed=3)
    b = simulate(HARNESSES["IDX"], Model(eps=1e-3), Task(T=200), R=50, seed=3)
    assert (a.t_fail == b.t_fail).all() and (a.age_ok == b.age_ok).all()


def test_no_failure_source_no_failure():
    a = simulate(HARNESSES["GREP"], Model(r=1.0), Task(T=500), R=50)
    assert (a.t_fail == 500).all()


def test_full_context_stops_at_window():
    h = HARNESSES["FULL"]
    a = simulate(h, Model(), Task(T=500), R=20)
    assert (a.t_fail == (h.W - h.SD) // 1000).all() and (a.cause == 2).all()


def test_cycle_length_matches_token_count():
    # 22k free tokens per cycle, 1k per step: 22 steps per compaction
    a = simulate(HARNESSES["GREP"], Model(r=1.0), Task(T=26 + 22 * 50), R=4)
    assert a.K_fail[0] == 51


def test_facts_of_the_current_cycle_are_always_intact():
    a = simulate(HARNESSES["SUM"], Model(r=0.3), Task(T=400), R=300, stop_at_failure=False)
    assert a.age_ok[0] == a.age_n[0] > 0


def test_absent_and_corrupt_are_absorbing_when_recursive():
    rng = np.random.default_rng(0)
    sub = np.repeat(np.array([[0, 1, 2]], np.int8), 5000, 0)
    out = S._compact(rng, sub, HARNESSES["GREP"], Model(r=0.5, cx=0.4), Stress(), None)
    assert (out[:, 1] == S.ABSENT).all() and (out[:, 2] == S.CORRUPT).all()
    assert abs((out[:, 0] == S.INTACT).mean() - 0.5) < 0.03
    assert abs((out[:, 0] == S.CORRUPT).mean() - 0.2) < 0.03


def test_rebuild_can_restore_a_lost_fact():
    rng = np.random.default_rng(0)
    sub = np.ones((5000, 1), np.int8)
    h = replace(HARNESSES["GREP"], compaction="rebuild")
    out = S._compact(rng, sub, h, Model(r=0.8), Stress(), None)
    assert abs((out == S.INTACT).mean() - 0.8) < 0.02


def test_budget_is_never_exceeded():
    rng = np.random.default_rng(0)
    h = replace(HARNESSES["SUM"], budget=7)
    out = S._compact(rng, np.zeros((200, 40), np.int8), h, Model(), Stress(), None)
    assert ((out == S.INTACT).sum(1) == 7).all()


@pytest.mark.parametrize("task", [Task(T=300), Task(T=300, lag="uniform"),
                                  Task(T=300, lag="power", lagpar=1.3)])
def test_lag_sampler_follows_its_cdf(task):
    rng = np.random.default_rng(1)
    x = S.sample_lag(rng, task, 100, 40000)
    F = Th.lag_cdf(task, 100)
    assert x.min() >= 1 and x.max() <= 100
    for l in (1, 5, 20, 60, 100):
        assert abs((x <= l).mean() - F(np.array(float(l)))) < 0.012


def test_store_of_one_is_always_found():
    rng = np.random.default_rng(2)
    for name in ("IDX", "BIDX", "HIER", "GREP"):
        out, _ = S.lookup(rng, np.ones(500, int), HARNESSES[name], Model(pkey=1.0))
        assert (out == S.OK).all()


def test_verification_checks_an_error_once():
    # every fact is corrupt after one compaction, lookups are perfect
    h = replace(HARNESSES["GREP"], v=0.5, m=20)
    a = simulate(h, Model(r=0.0, cx=1.0, pkey=1.0), Task(T=300, pneed=0.5), R=400,
                 stop_at_failure=False)
    assert abs(a.age_ok[1:].sum() / a.age_n[1:].sum() - 0.5) < 0.01


def test_flat_index_overflow_is_final():
    h = replace(HARNESSES["IDX"], e=800)
    a = simulate(h, Model(r=1.0), Task(T=5000), R=3)
    assert (a.cause == 2).all() and (a.t_fail < 5000).all()


# ------------------------------------------------- closed forms by themselves
def test_q_flat_against_quadrature():
    for n in (2, 50, 3000):
        v = quad(lambda x: norm.pdf(x - 3) * ndtr(x) ** (n - 1), -6, 12, epsabs=1e-10)[0]
        assert abs(Th.q_flat(n, 3.0)[0] - v) < 1e-6
    assert abs(Th.q_flat(2, 3.0)[0] - norm.cdf(3 / np.sqrt(2))) < 1e-6


def test_R7_phase_by_enumeration():
    r, dl, L = 0.8, 0.07, 9
    tot = 0.0
    for p in range(L):
        l = np.arange(1, 4000)
        k = np.where(l <= p, 0, (l - p - 1) // L + 1)
        tot += (dl * (1 - dl) ** (l - 1) * r ** k).sum() / L
    assert abs(Th.R7_phase(r, dl, L) - tot) < 1e-9


def test_P1_minimum():
    L = np.linspace(1, 100, 100001)
    h = Th.P1_h(L, 0.01, 1e-3, 0.2)
    assert abs(L[h.argmin()] - Th.P1_L(0.2, 1e-3)) < 2e-3


def test_P5_root_and_bound():
    y = Th.P5_y(1000, 5000, 0.8, 1 / 30, 22000)
    ell = 0.2
    assert abs(y - (1000 + 5000 * y * ell / (1 / 30 + y * ell)) / 22000) < 1e-9
    assert y <= 6000 / 22000


# ------------------------------------------------------------- agreement
def test_R2_access_success():
    m = Model(r=0.8, cx=0.2, pkey=0.7)
    a = simulate(HARNESSES["GREP"], m, Task(T=900, lag="uniform"), R=600, seed=4,
                 stop_at_failure=False)
    k = np.arange(1, 20)
    assert np.abs(a.age_ok[k] / a.age_n[k] - Th.S_R2(k, 0.8, 0.2, 0.7)).max() < 0.035


@pytest.mark.parametrize("name", ["SUM", "IDX", "BIDX", "HIER", "GREP"])
def test_survival_curve(name):
    task, m = Task(T=1200), Model(eps=1e-3)
    a = simulate(HARNESSES[name], m, task, R=2000, seed=6)
    P = 1 - np.searchsorted(np.sort(a.t_fail), np.arange(1201), side="left") / 2000
    hz, _ = Th.hazard_curve(HARNESSES[name], m, task)
    assert np.abs(P - Th.survival(hz)).max() < 0.045


def test_H6_with_verification():
    m = Model(r=0, cx=0, pkey=0.5, u=0.4)
    h = replace(HARNESSES["GREP"], m=4, v=0.6)
    a = simulate(h, m, Task(T=400, pneed=0.3), R=600, seed=8, stop_at_failure=False)
    s = 0.5 * 0.4 * 0.4
    assert abs(a.age_ok[1:].sum() / a.age_n[1:].sum() - Th.attempts(0.5, s, 4)) < 0.01


def test_stuck_retries_break_H6():
    m = Model(r=0, cx=0, pkey=0.5, u=0.0)
    h = replace(HARNESSES["GREP"], m=8)
    a = simulate(h, m, Task(T=400, pneed=0.3), R=400, seed=9, stop_at_failure=False,
                 st=Stress(retry_stuck=1.0))
    assert abs(a.age_ok[1:].sum() / a.age_n[1:].sum() - 0.5) < 0.015


def test_working_set_explodes_past_its_limit():
    rng = np.random.default_rng(3)
    lim = 10 / (1 - 0.8)
    a = S.working_set(rng, int(0.8 * lim), 10, 0.8, 300, 1000).mean()
    b = S.working_set(rng, int(1.4 * lim), 10, 0.8, 300, 1000).mean()
    assert a < 10 and b > 500


def test_vector_store_beats_chance_and_decays():
    rng = np.random.default_rng(5)
    q = []
    for n in (8, 512):
        hit = [S.VectorStore(rng, n).flat(rng.integers(0, n, 200)).mean() for _ in range(20)]
        q.append(np.mean(hit))
    assert q[0] > q[1] > 5 / 512


def test_key_store_matches_a_direct_scan():
    rng = np.random.default_rng(6)
    ks = S.KeyStore(rng, 50, vocab=10)
    tg = np.repeat(np.arange(50), 2000)
    hit = ks.search(tg).reshape(50, 2000).mean(1)
    same = np.array([(ks.key == k).sum() for k in ks.key])
    assert np.abs(hit - 1 / same).max() < 0.06
    assert S.KeyStore(rng, 300).search(np.arange(300)).all()


def test_checks_can_cost_tokens():
    h = replace(HARNESSES["GREP"], v=1.0, m=3)
    a = simulate(h, Model(r=1.0), Task(T=300), R=4, stop_at_failure=False)
    b = simulate(replace(h, c_check=500), Model(r=1.0), Task(T=300), R=4, stop_at_failure=False)
    assert a.tokens == 1000 and b.tokens == 1500 and b.compactions > a.compactions


def test_stuck_queries_formula():
    h = replace(HARNESSES["GREP"], v=1.0, m=4)
    m, task, st = Model(r=0.8, cx=0.2, pkey=0.6, u=0.3), Task(T=300), Stress(retry_stuck=0.3)
    a = simulate(h, m, task, R=4000, seed=12, st=st)
    P = 1 - np.searchsorted(np.sort(a.t_fail), np.arange(301), side="left") / 4000
    good = np.abs(P - Th.survival(Th.hazard_curve(h, m, task, st=st)[0])).max()
    bad = np.abs(P - Th.survival(Th.hazard_curve(h, m, task)[0])).max()
    assert good < 0.03 and bad > 0.2
