# Simulator

A mechanistic simulator of an agent with external memory. It tests the claims
of `docs/SPEC.md`. It does not use the closed forms. It moves tokens into a
context, compacts at the trigger, tracks the state of every fact, and finds
segments by picking the best match.

## Run

    python3 sim/run_all.py          # all experiments, fixed seeds
    python3 sim/run_all.py E3 E5    # a subset
    python3 -m pytest sim/test_sim.py

The full run needs 13 minutes of CPU time: about 4 minutes on 4 free cores. It
took 8 minutes on a machine shared with other jobs. It writes `sim/results/*.csv`, `sim/results/summary.json` and
`paper/figures/sim_*.pdf`.

## Files

| file | content |
|---|---|
| `agentsim.py` | the simulator |
| `theory.py` | closed forms of the spec; items marked `[ext]` are corrections or extensions |
| `run_all.py` | experiments E1 to E10, checks, figures |
| `test_sim.py` | mechanism tests and agreement tests |
| `results/summary.json` | every check: claim, prediction, observation, error, held or not |

## What is simulated

One step does this:

1. Draw which older facts the step needs (lag law: geometric, uniform, power).
2. Read the state of each fact: intact, absent or corrupt.
3. An absent fact is looked up in the store. A corrupt fact is used as it is.
4. Verification finds each error once with probability v. A found error opens a
   new attempt, up to m attempts.
5. Add the tokens of the step and of the lookups to the context.
6. If the context reaches theta*W, compact. Each intact fact stays, drops out or
   turns corrupt. The store gets one more segment. The new context holds the
   system prompt, the summary, the reload and the index.
7. If one step does not fit after a compaction, the run ends (overflow).

Lookup success is not a parameter for the noisy indexes:

- flat (IDX): the target score is N(d',1). It must beat the best of n-1
  distractors. `VectorStore` does the same with explicit vectors.
- hierarchical (HIER): one such choice per level, among b children.
- bounded (BIDX): J labels, m files opened at random under the chosen label.
- exact key (GREP): the key is right with probability `pkey`. Every other
  segment also matches with probability `kappa`. One match is opened at random.

Default sizes are scaled down (W = 40k tokens, 1k per step, 22 steps per cycle)
so that many compactions fit in a short run. Only ratios matter. All parameter
values are assumptions. None is fitted to data.

## Predictions that failed

The first column is the claim of the spec. "Spec 6" is its list of corrections.

| claim | what the simulator shows |
|---|---|
| R7 with a lag that is geometric in steps | R7 gives a loss that is 11% to 76% too low. R7 needs the age to be geometric in compactions. `R7_phase` averages over the place in the cycle and is within 2.3%. |
| P(T) = prod(1-h_t) with h_t taken from fresh accesses | Too pessimistic when facts are read again. With 2 reads per step the gap in P(T) is 0.16. With 0.2 reads per step it is 0.01. Success so far selects intact facts. |
| R5, loss slows down | True for a fixed rate per fact. False for a summary that is still filling up: it loses nothing, then starts to lose. A geometric fit is then too high, not too low. |
| R1 fitted early, used late | On mixed facts a fit to k <= 5 gives recall 0.005 at k = 40. The simulated value is 0.256. |
| K2 bound | Exceeded by 1% to 25%. The corrected form of Spec 6 is still exceeded by 1% to 8%, because the trigger is checked after a step. Adding B'/e steps gives a valid bound. |
| K4, n^(-gamma) | Holds if labels carry as much information near the root as at the leaves. If a label is the mean of what lies below it, q(4096) is 0.015 and K4 says 0.875. |
| K5, success does not depend on n | Only with an exact key. With collision rate kappa, q = (1-(1-kappa)^n)/(n kappa). At kappa = 1%, q(4096) = 0.025. |
| H7 with stuck queries | If 1% of the accesses repeat the same wrong query, the horizon is finite again: P(20000) = 0.22. |
| P1, L* = sqrt(2 ell/beta) | Up to 33% too long at r = 0.95. At r = 0.6 and mean lag 100 it is wrong: predicted 126, 89, 63, 45 and found 90, 44, 18, 2. |
| P4, corruption persists for v < 1/2 | Mean-field only. With 40 facts per generation it dies out in most runs at v = 0.40 and in all runs at v = 0.45. |
| P5, value of y | Up to 31% too high when the lookups of one step use a large share of the context. Within 5% while M <= 0.18 B'. |
| P5, collapse only if sigma+I+R >= B | A step that needs d facts at once also stalls the run if d c (1-r) > B'. The condition of Spec 6 (more than one compaction per step) is exact if a compaction drops the facts that were just looked up. If they can survive, the step still finishes. |
| P2 corrected, L*^2 < L1 L2 | Right for 97% of the pairs at r = 0.95 but for only 62% at r = 0.6. With the shifted law it is right for 99.7% and 97%. |
| table in section 4, horizon ln(1/tau)/h_inf | Only a lower bound. At tau = 1/2 it is close for GREP with recent demand (1783 against 1858 steps). It is far off for SUM (53 against 101) and for uniform lags (GREP 116 against 525, SUM 4 against 86). There most runs fail while the hazard still climbs. |
| T4, harness effect above model effect | True in 56% of the cells of E9. True in all cells with eps <= 0.002. False when the baseline error is large. |
| V1 and T6 if each rewrite also loses 2% of the facts | Then the number of compactions matters at fixed information. After 40 idle compactions recall falls from 0.294 to 0.131. With new facts in every compaction the loss is hidden, because freed slots are refilled, until a compaction brings fewer new facts than a rewrite loses. |
| independent steps (A6) | If a wrong step writes a wrong fact, errors grow with time. The share of wrong steps is 1.2 times the independent value at 0.2 reads per step, 7 times at 0.9 and about 40 times at 1.2. |

## Predictions that held

| claim | agreement |
|---|---|
| R1, R2 | max error 0.009 over 41 ages and three stores; chi-square p between 0.4 and 0.8 |
| hazard levels off (against C3) | with independent steps and constant q; max error 0.003 |
| R5 for mixtures | max error 0.009 |
| K3, K5 (exact key), K4 (topic tree) | no excess above 3 s.e.; q = 1; max error 0.002 |
| K2 exponent 2 | 1.96 to 1.98 |
| H2, H6, H7 | max error 0.004 for retries; tight case of H7 within 0.006 |
| P2 | cutting the cycle from 130 steps to the best length lowers the hazard in all 5 tested cases |
| P3, P4 with 1000 facts | max error 0.008 |
| V1 to V4, T6 (eviction is the only loss) | mean recall 0.294 for 1 to 240 compactions of the same information; max error 0.0014 for the oldest facts |
| Spec 6: K3 for recent targets, K4 run success, H6 horizon cap, C4 by tau | error 0.001; 18 against 17 steps; 63 against 63.1 lookups; the tight case has P(T) constant at 0.709 from T = 1000 on |
| survival curve built from R1, R2, H6, q(n) | median error of the 50% horizon 3.6% over 343 cells |

## Extensions found with the simulator

The functions are in `theory.py` with the mark `[ext]`.

- `R7_phase`: loss for a lag that is geometric in steps.
- `ell_pending`: loss of one compaction = d E[lag] (1-r)(1-qt). By Little's law
  d E[lag] accesses are pending at any time.
- `P1_shifted`: L* = sqrt(2 ell/(r beta)) - (1-r)/r E[lag]. If this is negative
  there is no inner optimum and the shortest cycle is best.
- `q_flat`, `vector_dprime`: success of a flat index from the vector geometry,
  without a fitted parameter. Max error 0.005 up to n = 4096.
- `q_grep`: success of a search with key collisions.
- False belief b (against A3): replace q by (1-b) q. Then R4 fails: a perfect
  store no longer protects the agent.
- Foresight f of the compactor (against A4): replace r by r + f(1-r).
- Contamination threshold for d inputs: v = 1 - 1/d. If facts read the whole log,
  old errors decay as t^-(1-rho), not exponentially.

## Which claims change under stress (E8)

C1 to C4 are the claims of the spec. "plain store" has a lossy summary and a good
search. "perfect store" has no corruption and q = 1. "verified" has v = 1 and a
number of attempts that grows with log t.

| stress | closed form against simulation | claims that change |
|---|---|---|
| correlated losses | pessimistic: T50 +13% | none |
| bursty tokens | pessimistic: +7% | none |
| stuck retries 5% | plain: no effect. verified: too optimistic | verified: C1 and C4 become true |
| foresight 50%, 90% | pessimistic: +58%, x3.7 | none, C1 gets weaker |
| refresh on access | no visible effect at 0.2 reads per step | none. With frequent reads it helps if a failed lookup returns nothing and hurts if it returns a wrong value |
| false belief 5%, 20% | optimistic: -21%, -42% | perfect store: C1 and C4 become true |
| key collisions 1% | optimistic: -11%, late hazard x2.3 | C2 and C3 become true. perfect store: C1 and C4 too |
| inherited errors | optimistic: see above | C3 becomes true at about one read per step |

In the "verified" world only stuck queries and key collisions still do harm.
Inherited errors were not run in that world.

## Harness and model (E9)

- `sim_e9_map`: 50% horizon by harness, loss and baseline error. Runs stop at
  6000 steps, so points at 6000 are lower limits.
- `sim_e9_knobs`: one change at a time from GREP, r = 0.9. The largest gain is
  checks plus attempts (about x9). The best single model change gives x1.6.
  In this comparison checks cost no tokens and there is no context rot, so an
  earlier trigger can only hurt.
- The index class matters only for long runs: the four stores differ by more
  than 25% in 16% of the cells.

## Figures

Marks are simulated. Lines are theory, unless the legend says otherwise.

| file | shows |
|---|---|
| `sim_e1_floor` | S(k) by age; failure rate against K. "limit" is the rate if every needed fact is old |
| `sim_e1_budget` | a summary with a fixed budget: recursive against rebuild |
| `sim_e2_extrapolation` | geometric fits to early compactions, for mixed facts and for a budget |
| `sim_e3_index` | lookup success against store size; 50% horizon against window |
| `sim_e4_verification` | survival with different checks (dots are theory here); success against attempts |
| `sim_e5_sqrt_law` | failure rate against cycle length (black tick: empirical best); best length against rot |
| `sim_e6_contamination` | steady state against v; decay of old errors |
| `sim_e7_feedback` | compaction rate against lookup demand; steps that outgrow the context |
| `sim_e8_stress` | one broken assumption at a time; inherited errors |
| `sim_e9_map`, `sim_e9_knobs` | harness and model effects |
| `sim_e10_cadence` | same information, different number of compactions |

## Limits

- Facts, steps and token counts are abstract. No text and no language model.
- The size of every effect depends on assumed parameters. The shape and the sign
  are the result, not the numbers.
- "Verification" here is a coin with probability v. It has no cost and no false
  alarms.
- The statement that the attempts of one step must fit in the window, so that a
  log schedule works only up to about exp(B' ln(1/f)/(2c)) steps, is an
  argument, not a simulated result.
- The checks use pass marks (for example 25% for the best trigger). They are a
  guide, and some were set after the first runs. Read the errors in the summary,
  not only held or failed.
