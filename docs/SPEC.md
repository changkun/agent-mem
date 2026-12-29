# Theory spec: horizon limits of agents with external memory

This file fixes notation, assumptions and claims. The Lean proofs, the
simulator, the Claude experiments and the paper all use these names.

## 0. The conjecture under test

> Agents forget more as more compactions happen, the rate of finding the right
> memory falls, so an agent with a specific setup has a finite horizon.

Split into four claims, tested separately:

- C1 (forgetting): recall of a fact falls with the number of compactions it went through.
- C2 (lookup decay): the chance that a lookup finds the right item falls as the store grows.
- C3 (acceleration): the per-step failure rate keeps growing with the horizon.
- C4 (limit): for a fixed model and harness there is a finite horizon.

These are claims about a **pair (model, harness)**, never about a model alone.

## 1. Harness

A harness is H = (W, theta, S, D, C, sigma, I, A, E, V, m, R):

| symbol | meaning | design choice it stands for |
|---|---|---|
| W | context window, tokens | model |
| theta | trigger: compact when the context reaches theta*W | early or late compaction |
| S, D | system prompt, tool descriptions, tokens | fixed overhead |
| C | compaction operator | recursive (summary of summary) or rebuild (summary from raw log) |
| sigma | summary budget, tokens | |
| I | index policy | none / flat append / bounded / hierarchical / content-addressed |
| A | lookup tool | open(file), grep(pattern), ... |
| E | externalisation | lossless transcript or selective notes |
| V | verification: probability v that an error is detected before it is used | tests, checks |
| m | lookup attempts allowed | |
| R | tokens reloaded after each compaction | re-reading plan, open files |

Derived: B = theta*W - S - D (usable budget). g = tokens produced per step.
Cycle = steps between two compactions. K = compactions so far. n = number of
externalised segments (n = K when each compaction writes one segment).
k = number of compactions a given fact has gone through (its age).

## 2. Fact state and access

At each compaction an *intact* fact stays intact with probability r, drops out
of the summary with probability a, or is corrupted (wrong or outdated value
kept) with probability x, r + a + x = 1. Absent and corrupt are absorbing.

phi_k, alpha_k, chi_k = probability of intact, absent, corrupt after k compactions.

Lookup of an absent fact: correct with probability q, wrong value accepted with
probability s (silent error), nothing found with probability 1-q-s (detected miss).
q and s may depend on n.

Success of one access: S(k) = phi_k + alpha_k * q. A corrupt fact is used without lookup.

### Assumptions
- A1 Independent facts and lookups (attacked in the simulator).
- A2 The lossless transcript is in the store (E lossless), so nothing is lost, only access to it.
- A3 The agent knows when a fact is absent from its summary and then looks it up.
- A4 The compactor does not know which facts will be needed.
- A5 A step needs d facts; lags (ages of needed facts) follow a distribution w_k.
- A6 A step that uses a wrong fact fails, and failure is permanent unless verified.
- A7 Baseline failure eps per step, unrelated to memory.

## 3. Theorems

### Retention (Lean: AgentMem/Retention.lean)
- R1 phi_k = r^k; alpha_k = a(1-r^k)/(1-r); chi_k = x(1-r^k)/(1-r).
- R2 With qt := q*a/(a+x): S(k) = qt + (1-qt) r^k. Antitone in k, tends to qt.
- R3 Without store (q=0): S(k) = r^k -> 0.
- R4 If x=0 and q=1 then S(k)=1 for all k, for any r. So C1 at task level does not
  follow from lossy summaries alone. (Counterexample to "forgetting implies worse".)
- R5 Heterogeneous facts: Phi(k) = sum_i w_i r_i^k is log-convex:
  Phi(k+1)^2 <= Phi(k) Phi(k+2). So the per-compaction survival ratio
  Phi(k+1)/Phi(k) is nondecreasing: average forgetting slows down.
- R6 If a class of weight p has r=1 then Phi(k) >= p for all k.
- R7 Stationary lag: if the needed fact's age in compactions is geometric,
  w_k = (1-omega) omega^k, then sum_k w_k r^k = (1-omega)/(1-omega r) > 0.
  So hazard from forgetting converges to a constant < 1. C3 fails for stationary lag and constant q.

### Capacity and addressing (Lean: AgentMem/Capacity.lean)
- K1 For enc : X -> Fin M, dec : Fin M -> X: #{x | dec(enc x) = x} <= M. A summary with M
  possible values recovers at most M of |X| possible histories.
- K1' (paper only, information theory) N independent facts uniform on V values, summary of
  sigma*beta bits, mean recall p: N * (log2 V - h2(p) - (1-p) log2(V-1)) <= sigma*beta.
- K2 Flat append index, e tokens per entry, B' = B - sigma - R: cycle j has (B' - e j)/g steps.
  Total steps over any number of cycles <= (B' + e/2)^2 / (2 e g). Finite horizon.
- K3 Bounded index with J labels over n files, at most m files opened per lookup: a uniformly
  random target is reachable with probability <= J m / n.
- K4 Hierarchical index, fan-out b, per-hop success p: depth d addresses at most b^d files;
  success p^(log_b n) = n^(-gamma), gamma = log_b(1/p). Polynomial, not exponential.
- K5 Content-addressed store: if the key function is injective, the set of files matching the
  target key is exactly {target} for every n. One probe suffices. C2 fails.

### Horizon (Lean: AgentMem/Horizon.lean)
h_t = failure probability of step t given success so far. P(T) = prod_{t<T} (1-h_t).
- H1 1 - sum h_t <= P(T) <= exp(-sum h_t).
- H2 (dichotomy) for 0 <= h_t < 1: P(T) has a positive limit iff sum h_t < infinity.
- H3 If h_t >= h > 0 for all t and P(T) >= tau then T <= ln(1/tau)/h.
- H4 If h_t >= c t then P(T) <= exp(-c T(T-1)/2).
- H5 h_t = 1/(t+2)^2: P(T) = (T+2)/(2(T+1)) >= 1/2 for all T. A nonzero failure rate at every
  step does not imply a finite horizon. (Counterexample to unconditional C4.)
- H6 Retries: success within m attempts = q(1-(1-q-s)^m)/(q+s) <= q/(q+s). Retries remove
  detected misses, never silent errors.
- H7 If a step's failures are detected and independent attempts fail with probability f<1, then
  m_t attempts with f^(m_t) <= 1/(t+2)^2, i.e. m_t = O(log t), give P(T) >= 1/2 for all T.
  So the limit is not fundamental: verification converts it into a log cost.

### Eviction (Lean: AgentMem/Eviction.lean), added after the first Claude pilot
R1 treats r as given. Here r is derived from the harness. The summary holds at most C facts
(C grows with sigma). Compaction j brings n_j new facts; at most C of the facts present are kept, uniformly.
- V1 (conservation) facts held after K compactions = min(C, sum_j n_j). Mean recall over all facts depends on
  how much was seen, not on how many compactions happened.
- V2 a given fact in a full summary survives one compaction with r = C/(C+x) = 1/(1+x/C), x = new facts per compaction.
- V3 (cadence) for the same volume of new facts, an old fact survives more, smaller compactions with lower
  probability than fewer, larger ones. This is the part of C1 that holds.
- V4 the cadence effect is bounded: survival >= exp(-x/C) for any number of compactions.
So "more compactions" and "more information per summary token" must be separated. Experiments `cadence`
(same information, different number of compactions) and `idle` (more compactions, no new information) do this.

### Policy (Lean: AgentMem/Policy.lean)
- P1 (square-root law) Context rot: hazard grows with fill, slope beta_rot per step in the cycle; each
  compaction costs loss ell. Mean hazard h(L) = h0 + beta_rot L/2 + ell/L >= h0 + sqrt(2 beta_rot ell),
  equality iff L = L* = sqrt(2 ell / beta_rot).
- P2 If L > L* then compacting more often lowers the hazard. So "more compactions = worse" is false
  in general. (Counterexample to the monotone reading of C1/C3.)
- P3 (contamination) derived facts read d facts; corrupted fraction x_{t+1} <= (1-v)(s + d x_t).
  If rho = d(1-v) < 1 then x_t <= max(x_0, (1-v)s/(1-rho)).
- P4 For d=2 and s=0 the map f(x) = (1-v)(1-(1-x)^2) has a positive fixed point
  x* = (1-2v)/(1-v) iff v < 1/2. Above the threshold corruption persists without any new errors.
- P5 (feedback) lookups consume context, which causes more compactions, which cause more lookups.
  Compactions per step y solves y = (g + M*y*l/(delta + y*l))/B' with l = 1-r, M = d*c (lookup tokens),
  lag Exp(delta). There is exactly one positive solution and y <= (g+M)/B'. So feedback amplifies cost by
  at most (g+M)/g; it does not cause collapse by itself. Collapse needs sigma + I + R >= B.

### Weaker assumptions (Lean: AgentMem/Weak.lean), added after the Claude runs showed that A1, A8 and A9 fail
A8 (constant retention, random eviction) and A9 (a fact in the summary is read correctly) were used above without being listed.
A = probability of a correct answer from the context, beta = share of the context failures that go unnoticed.
- W1 S >= A + q(1-beta)(1-A) >= q(1-beta), without A1, A3, A8, A9. R2 is the case A = r^k, beta = x/(a+x).
- W2 for any compactor, recall <= total demand on the C most needed facts; tends to 0 if the demand spreads. Replaces A4 and random eviction.
- W3 any fixed age distribution gives a limit; spreading ages give the success of very old facts. Replaces the geometric and uniform cases of R7.
- W4 for any dependence of the steps: 1 - sum u_t <= P(T) <= 1 - max u_t. Runs of different quality: P(T) >= prod(1-u_t).
  Counterexample: equal step failure rates and no finite horizon. C4 needs the rates given earlier success (H2).
- W5 H7 holds for dependent retries if each try fails with probability <= phi < 1 given that the earlier ones failed.

## 4. Harness classes and predicted horizon scaling

| class | harness | hazard with horizon | predicted horizon |
|---|---|---|---|
| FULL | no compaction | rot only | hard stop at B/g steps |
| SUM | recursive summary, no store | rises to a plateau set by the lag distribution; near 1 for long lags | ln(1/tau)/h_inf |
| IDX | summary + flat file index | plateau, then index overflow | min(plateau, (B'+e/2)^2/(2eg)) |
| BIDX | summary and pointers in one fixed budget | grows, reach <= Jm/n | sublinear in ln(1/tau) |
| HIER | hierarchical index | n^(-gamma) | polynomial |
| GREP | summary + search by content | plateau at 1-qt | ln(1/tau)/h_inf, longest without verification |
| +V | any with verified retries | summable | unbounded at O(log t) cost |

## 5. Predictions tested on Claude
- T1 Retention curve is decelerating, not geometric (R5).
- T2 With a store, success falls to a floor and stays there (R2).
- T3 Routing by index decays with n; search by content does not (K4/K5).
- T4 Harness effect is larger than model effect.
- T5 Mean recall at a fixed amount of information does not depend on the number of compactions (V1).
- T6 Compactions that bring no new information cost little (V1 with n_j = 0).
- T7 Parameters fitted on probe data predict end-to-end survival on new runs.

## 6. Corrections found by the formalisation

The sections above keep the first version of the claims. The Lean work showed that several were wrong or
incomplete. The paper uses the corrected forms.

| id | first version | corrected |
|---|---|---|
| R2 | limit is qt | needs r < 1; if q falls with n, the floor falls with it (limit q_inf*a/(a+x)) |
| R5, T1 | mixture decelerates | strict only if two classes differ; must be measured on the summary alone, because S(k) with a store decelerates even for identical facts |
| R7, C3 | hazard does not grow | hazard rises at every compaction but converges; unbounded growth fails |
| K2 | (B'+e/2)^2/(2eg) | the first cycle has the full budget: B/g + (B'-e/2)^2/(2eg) |
| K3 | reach <= Jm/n | only for a target spread over all files; for recent targets an index of the newest Jm files reaches 1-omega^(Jm) for every n |
| K4 | n^(-gamma) | exact when n is a power of b, else within a factor p; with one lookup per step the run succeeds with (T!)^(-gamma), so the horizon is short, not "polynomial" |
| K5 | for every n | key length must grow like log n, and the agent must know the exact key |
| H4 | h_t >= c t for all t | impossible for all t since h_t <= 1; holds for t < T |
| H6 | bound q/(q+s) | with s > 0 no retry schedule passes T <= ln(1/tau)(q+s)/s |
| H7 | verification removes the limit | only with no silent errors, independent attempts and no cap on attempts |
| C4 | finite horizon | fix tau: with summable hazard and limit p the horizon is infinite for tau <= p and finite for tau > p |
| P1 | constant ell | optimum moves if the loss per compaction depends on L; L must be feasible (L <= B'/g) |
| P2 | L > L*: compact more often helps | for L1 < L2 the shorter cycle is better iff L*^2 < L1*L2 |
| P5 | collapse needs sigma+I+R >= B | lookups alone can stall a harness; no stall iff g + M*l/(delta+l) < B' |
| table | horizon ln(1/tau)/h_inf | approximation for small h; exact for constant h is ln(1/tau)/(-ln(1-h)) |

## 7. Outcomes of the predictions in section 5

Numbers and conditions are in the section "Tests on Claude models" of the paper.

| id | outcome |
|---|---|
| T1 | weak support: for Haiku 5.5 a mixture fits held-out runs slightly better than r^k, a capacity that grows with demand fits best; for Sonnet 5.6 no model beats a constant |
| T2 | supported for Haiku 5.5: with an index 0.8 to 0.9 from 8 to 32 compactions, while the summary alone falls to 0.46 |
| T3 | supported in direction for Haiku 5.5, not for Opus 5.6 (Sonnet 5.6: too few questions); the decay by index depends on the reply format, and text search declines a little because the tool shows at most 20 lines |
| T4 | not decided: a store and a stronger model both help clearly, and there are too few runs to compare the two |
| T5 | holds from 2 compactions on for the same text; fails for a single large compaction, which was worst |
| T6 | zero for Sonnet 5.6 and Opus 5.6; for Haiku 5.5 most compactions lose nothing and a few lose many facts (mean 14 points in 28 compactions). A full summary of Haiku 5.5 loses 41 percent of its facts in 28 compactions without new facts |
| T7 | the retention part carried over to new runs; the time of the first failure was predicted too early |
