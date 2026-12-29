# Lean proofs

This folder holds the machine-checked part of the theory. The notation is fixed in
`docs/SPEC.md`. A proof here shows that a statement follows from its hypotheses. It does not
show that a real agent meets the hypotheses. That is the job of the experiments.

## Build

Lean 4.37.1 with Mathlib v4.37.1 (`lean-toolchain`, `lakefile.toml`).

```
cd lean
lake exe cache get     # first time only, fetches the compiled Mathlib
lake build             # checks everything
lake env lean AgentMem/Audit.lean   # prints the axioms of every theorem
```

The build prints a warning that Mathlib "is designed for use with the module system". It is about
packaging and has no effect on the proofs.

## Files

| file | content |
|---|---|
| `AgentMem/Retention.lean` | R1 to R7: what happens to one fact over many compactions |
| `AgentMem/Capacity.lean` | K1 to K5: what a summary can hold and what a lookup can find |
| `AgentMem/Horizon.lean` | H1 to H7: from step failure rates to the length of a run |
| `AgentMem/Policy.lean` | P1 to P5: when to compact, how much to verify, cost of lookups |
| `AgentMem/Eviction.lean` | V1 to V4: retention derived from summary capacity and inflow |
| `AgentMem/Weak.lean` | W1 to W5: the main results from weaker assumptions (no independence, no constant rate, any compactor) |
| `AgentMem/Audit.lean` | links between the files, counterexamples, concrete instances, axiom check |
| `AUDIT.txt` | saved build output of `Audit.lean` |

## Checks

- No `sorry`, no added axiom, no `native_decide`.
- `#print axioms` on all 158 theorems shows only `propext`, `Classical.choice`, `Quot.sound`.
- The last command of `Audit.lean` checks every declaration of the project, helpers included, and
  fails the build if another axiom is used. It was tested with a planted `sorry` and a planted
  axiom. Both were caught.
- The main theorems of every spec id are applied to concrete numbers in section 3 of
  `Audit.lean`, or have no hypotheses. So their hypotheses can hold together and the theorems are
  not vacuous.

## Definitions to read first

| name | meaning |
|---|---|
| `Retention.law r a x k` | probabilities (intact, absent, corrupt) after `k` compactions, by recursion |
| `Retention.success r a x q k` | `S(k)` = intact + absent * `q` |
| `Retention.qt a x q` | floor `q a / (a + x)` |
| `Retention.mixSurvival w r k` | `Phi(k)`, the sum of `w i * r i ^ k` |
| `Retention.cutMean w f K` | mean of `f` over ages `0..K-1` with weights `w`, rescaled |
| `Capacity.flatSteps B' e g j` | steps in cycle `j`, `max(0, B' - e j) / g` |
| `Capacity.reachable label opened` | files opened for their own label |
| `Capacity.treeExponent b p` | `gamma = log_b(1/p)` |
| `survival h T` | `P(T)`, the product of `1 - h t` for `t < T` |
| `retrySuccess q s m` | success within `m` attempts |
| `meanHazard h0 β ℓ L` | `h0 + β L / 2 + ℓ / L` |
| `optCycle β ℓ` | `L* = sqrt(2 ℓ / β)` |
| `contaminate v s d x` | `(1 - v)(1 - (1 - s)(1 - x)^d)` |
| `compactRate g M l δ B' y` | right side of the feedback equation |
| `Links.accessHazard ω r a x q c t` | hazard of step `t` when the harness compacts every `c` steps |
| `Links.cycleSurvival h0 β ℓ L N` | survival of `N` cycles with lengths `L j` |

## Theorems

Names in Retention, Capacity and Links are inside `AgentMem.Retention`, `AgentMem.Capacity` and
`AgentMem.Links`. Names in Horizon and Policy are inside `AgentMem`. The last column lists
hypotheses that the spec does not state. "Extra" marks results that are not in the spec.

### Retention

| id | theorem | plain statement | hypotheses beyond the spec |
|---|---|---|---|
| R1 | `phi_eq` | intact after `k` compactions with probability `r^k` | none |
| R1 | `alpha_eq`, `chi_eq` | absent `a(1-r^k)/(1-r)`, corrupt `x(1-r^k)/(1-r)` | `r ≠ 1` |
| R1 extra | `law_total`, `law_nonneg`, `transition_pow_row` | the three probabilities sum to one, stay nonnegative, and equal a row of the `k`-th power of the transition matrix | none |
| R2 | `success_eq` | `S(k) = qt + (1-qt) r^k` | `r ≠ 1` |
| R2 | `success_antitone` | `S(k)` never rises | `q ≤ 1`, `q` constant |
| R2 | `success_tendsto` | `S(k)` tends to `qt` | `0 ≤ r < 1`, `q` constant |
| R2 extra | `success_succ`, `success_strictAnti` | exact drop per compaction, and strict fall | `0 < r`, `0 < a(1-q)+x` for the strict form |
| R2 extra | `success_of_r_eq_one`, `qt_pos_iff` | `S = 1` at `r = 1`; the floor is positive iff `q > 0` and `a > 0` | |
| R2 extra | `success_antitone_of_lookup_antitone`, `success_tendsto_of_lookup_tendsto` | same results when `q` changes with age | |
| R3 | `success_no_store`, `success_no_store_tendsto` | without a store `S(k) = r^k`, which tends to 0 | `0 ≤ r < 1` for the limit |
| R4 | `success_perfect_store` | `x = 0`, `q = 1` gives `S(k) = 1` for all `k` | none |
| R4 extra | `success_eq_one_iff` | converse: `S = 1` at every age iff `x = 0` and (`a = 0` or `q = 1`) | `a, x ≥ 0`, `q ≤ 1` |
| R5 | `mixSurvival_logConvex` | `Phi(k+1)^2 ≤ Phi(k) Phi(k+2)` | weights and rates nonnegative |
| R5 | `mixSurvival_ratio_monotone`, `mixSurvival_pos` | the survival ratio never falls | `Phi(k) > 0` |
| R5 extra | `mixSurvival_gap`, `mixSurvival_logConvex_strict` | exact gap; strict if two classes differ | two classes with positive weight and different positive rates |
| R5 extra | `success_logConvex_strict` | one fact class with a partly useful store is already strictly log-convex | `0 < r < 1`, `0 < qt < 1` |
| R6 | `mixSurvival_ge_weight`, `mixSurvival_ge_permanent` | `Phi(k)` is at least the weight of the classes with `r = 1` | none |
| R6 extra | `mixSurvival_tendsto` | `Phi(k)` tends to exactly that weight | rates in `[0,1]` |
| R7 | `geomLag_survival_hasSum`, `geomLag_survival_tsum`, `geomLag_survival_pos` | mean survival under geometric lag is `(1-ω)/(1-ωr) > 0` | `0 ≤ ω < 1`, `0 ≤ r ≤ 1` |
| R7 extra | `geomLag_hasSum`, `geomLag_hazard`, `geomLag_hazard_eq_zero_iff` | limit hazard `ω(1-r)/(1-ωr)`, zero iff `ω = 0` or `r = 1` | |
| R7 extra | `geomLag_success_hasSum` | mean success with a store | |
| R7 | `geomLag_cut_tendsto`, `geomLag_success_cut_tendsto` | in finite runs the mean converges to these constants | |
| R7 extra | `cutMean_antitone`, `cutMean_strictAnti`, `geomLag_cut_strictAnti` | in finite runs the hazard rises strictly at every compaction, although it converges | `0 < ω < 1`, `0 < r < 1` |
| R7 extra | `uniformMean_tendsto`, `uniformLag_survival_tendsto`, `uniformLag_success_tendsto` | with lag uniform over the run, survival tends to 0 and success to `qt` | `0 ≤ r < 1` |

### Capacity

| id | theorem | plain statement | hypotheses beyond the spec |
|---|---|---|---|
| K1 | `recovered_card_le`, `recovered_ncard_le` | a summary with `M` values recovers at most `M` histories | none |
| K1 extra | `recovered_random_le` | same for the expected share with a random compactor | |
| K2 | `flat_horizon_le`, `flat_budget_le` | total steps at most `(B'+e/2)^2/(2eg)` | `e, g > 0`; every cycle, the first too, starts with budget `B' - e j` |
| K2 extra | `flat_horizon_floor_le`, `flat_horizon_sharp` | same with whole steps; the bound is reached up to `e/(8g)` | `B' ≥ 0` for the second |
| K2 fixed | `flat_horizon_full_le` | with a full first cycle: at most `B/g + (B'-e/2)^2/(2eg)` | |
| K3 | `reachable_card_le`, `reachable_prob_le` | at most `J m` files are reachable, so probability at most `J m / n` | the choice of files under one label does not use the target |
| K3 extra | `reachable_random_le` | same when the agent picks labels and files at random | expected number of opened files per label at most `m` |
| K3 extra | `exists_index_first`, `reachable_card_sharp` | some index reaches exactly `min(n, J m)` files | `J, m > 0` |
| K3 extra | `reachable_weight_le` | non-uniform target: at most `J m c` if no file has probability above `c` | |
| K3 extra | `recent_index_reach` | with geometric target age an index of recent files reaches `1 - ω^(Jm)` for every `n` | |
| K4 | `tree_capacity`, `tree_capacity_of_injective`, `tree_paths_exist` | depth `d` addresses `n` files iff `n ≤ b^d` | none |
| K4 | `tree_success_eq` | `p^(log_b n) = n^(-gamma)` | `b > 1`, `p > 0`, `n > 0`, real depth |
| K4 extra | `tree_success_clog`, `treeExponent_nonneg` | with whole depth the success is between `p n^(-gamma)` and `n^(-gamma)` | `0 < p ≤ 1` |
| K4 extra | `tree_beats_exponential`, `tree_success_tendsto_zero` | slower than any exponential, but still tends to 0 | `p < 1` for the second |
| K4 extra | `tree_run_success`, `tree_run_faster_than_geometric` | one lookup per step and one new file per step: run success `(T!)^(-gamma)` | `p < 1` for the second |
| K5 | `matchSet_eq_singleton`, `match_card_eq_one` | with distinct keys the search returns exactly the target | the agent knows the exact key |
| K5 extra | `injective_iff_matchSet`, `key_space_ge`, `exists_key_many_matches` | converse; `n` distinct keys need `n` possible keys; with `M` keys some key matches `n/M` files | |

### Eviction

| id | theorem | plain statement | hypotheses beyond the spec |
|---|---|---|---|
| V1 | `Eviction.held_eq_min_total` | facts held after any number of compactions equal `min(C, total facts seen)` | `C ≥ 0`, inflow nonnegative |
| V1 | `Eviction.mean_recall_schedule_free` | two compaction schedules that saw the same total have the same mean recall | |
| V2 | `Eviction.keep_eq`, `Eviction.keep_mono_capacity` | `r = 1/(1+x/C)`, and it rises with the capacity | full summary, uniform eviction |
| V3 | `Eviction.oldSurvival_antitone` | for the same volume of new facts, an old fact survives `c+1` compactions with at most the probability for `c` | full summary, equal batches |
| V4 | `Eviction.oldSurvival_ge_exp` | that probability is at least `exp(-x/C)` for every `c` | |

### Horizon

| id | theorem | plain statement | hypotheses beyond the spec |
|---|---|---|---|
| H1 | `one_sub_sum_le_survival`, `survival_le_exp_neg_sum` | `1 - sum h ≤ P(T) ≤ exp(-sum h)` | `0 ≤ h ≤ 1` |
| H2 | `survival_pos_limit_iff_summable` | `P(T)` has a positive limit iff the hazards have a finite sum | none |
| H2 extra | `finite_horizon_iff_not_summable` | every target fails at a finite length iff the sum is infinite | `0 ≤ h < 1` |
| H2 extra | `finite_horizon_of_tendsto_pos` | a hazard that tends to `c > 0` gives a finite horizon for every target | `0 ≤ h < 1` |
| H3 | `horizon_le_of_hazard_ge` | `T ≤ ln(1/τ)/c` | needs the bound only for `t < T` |
| H4 | `survival_le_of_linear_hazard` | `P(T) ≤ exp(-c T(T-1)/2)` | `h t ≥ c t` for `t < T` only |
| H4 extra | `horizon_sq_le_of_linear_hazard`, `linear_hazard_not_global` | `T(T-1) ≤ 2 ln(1/τ)/c`; the hypothesis cannot hold for all `t` | `c > 0` |
| H5 | `survival_inv_sq`, `half_le_survival_inv_sq` | `P(T) = (T+2)/(2(T+1)) ≥ 1/2` | none |
| H6 | `retrySuccess_eq`, `retrySuccess_le`, `retrySuccess_tendsto` | closed form, bound and limit `q/(q+s)` | `q + s > 0`; `q + s ≤ 1` for bound and limit; attempts independent |
| H6 extra | `retrySuccess_step`, `retry_outcomes_total` | the sum is the retry process; success, silent error and miss sum to one | |
| H6 extra | `retrySilent_monotone` | the chance of an accepted wrong value does not fall with more attempts | |
| H6 extra | `horizon_le_of_silent_error` | with `s > 0` no retry schedule passes `T ≤ ln(1/τ)(q+s)/s` | one lookup in every step |
| H7 | `exists_log_retries` | `O(log t)` attempts keep `P(T) ≥ 1/2` for all `T` | no silent errors, independent attempts, no cap on attempts, `0 < f < 1` |
| H7 extra | `total_log_retries_le`, `total_retries_ge` | total cost of order `T log T`, and this order is needed | |
| H7 extra | `horizon_le_of_bounded_retries`, `horizon_le_of_shared_fault` | a cap `M` on attempts, or a fault shared by all attempts, gives a finite horizon | |

### Policy

| id | theorem | plain statement | hypotheses beyond the spec |
|---|---|---|---|
| P1 | `meanHazard_ge`, `meanHazard_eq_iff` | mean hazard at least `h0 + sqrt(2 β ℓ)`, equality iff `L = L*` | `β, ℓ, L > 0` |
| P1 extra | `cycle_average` | with whole steps the same formula holds with base `h0 - β/2` | |
| P2 | `meanHazard_lt_of_optCycle_le` | for `L* ≤ L1 < L2` the shorter cycle has the lower hazard | the shorter cycle must be at least `L*` |
| P2 fixed | `meanHazard_lt_iff` | for `L1 < L2` the shorter cycle is better iff `L*^2 < L1 L2` | |
| P2 extra | `meanHazard_gt_of_le_optCycle` | for `L1 < L2 ≤ L*` the shorter cycle is worse | |
| P3 | `contaminate_le_linear`, `contamination_le_max`, `iterate_contaminate_le_max` | `x_t ≤ max(x_0, (1-v)s/(1-ρ))` if `ρ = d(1-v) < 1` | none |
| P3 extra | `contamination_le_geometric` | the start value is forgotten at rate `ρ^t` | |
| P4 | `contaminate_fixed_iff`, `exists_pos_fixed_iff` | for `d = 2`, `s = 0` a positive fixed point exists iff `v < 1/2` | `v < 1` for the formula |
| P4 | `corruption_persists` | below `v = 1/2` corruption stays above `min(x_0, x*)` | `x_0 > 0` |
| P4 extra | `corruption_tendsto_fix`, `corruption_tendsto_zero` | limits on both sides of the threshold | |
| P4 extra | `exists_pos_fixed_iff_general`, `corruption_persists_general` | threshold `d(1-v) > 1` for every `d ≥ 2` | |
| P5 | `existsUnique_compactRate`, `compactRate_bounds`, `compactRate_amplification` | exactly one positive rate; `g/B' ≤ y ≤ (g+M)/B'` | `B' > 0`, `g > 0`, `δ > 0` |
| P5 extra | `poisson_intact`, `lost_share_exp_lag` | the share `y l/(δ + y l)` follows from Poisson compactions and exponential lag | |
| P5 extra | `no_compactRate_of_budget_nonpos` | no solution if `B' ≤ 0` | |
| P5 fixed | `compactRate_lt_one_iff`, `feedback_can_stall` | less than one compaction per step iff `g + M l/(δ+l) < B'`; lookups alone can break this | |

### Links between the files (all extra, in `Audit.lean`)

| id | theorem | plain statement |
|---|---|---|
| R2, R4 | `qt_le_one_and_eq_iff` | the floor is one iff no corruption and perfect lookup |
| R7 | `accessHazard_mem`, `accessHazard_tendsto` | the hazard of a step in a run that compacts every `c` steps tends to `(1-qt) ω(1-r)/(1-ωr)` |
| C4 | `finite_horizon_iff_store_leaks` | with geometric lag, `r < 1` and fixed `q`, the horizon is finite for every target iff `x > 0` or `q < 1` |
| P1, H1 | `cycleSurvival_le`, `horizon_le_any_schedule` | for every compaction schedule fixed in advance, `T ≤ (ln(1/τ) + ℓ)/(h0 - β/2 + sqrt(2 β ℓ))` |
| K4, H2 | `tree_hazard_tendsto_one`, `tree_partial_finite_horizon` | the hazard of a tree lookup tends to one; if a share `u > 0` of steps needs one, the horizon is finite |

### Spec sentences that are false as written (`Audit.lean`, section 2)

| id | theorem | problem | correct form |
|---|---|---|---|
| P2 | `p2_literal_false` | a much shorter cycle can be worse even if `L > L*` | `meanHazard_lt_iff` |
| P5 | `feedback_can_stall` | "feedback does not cause collapse by itself" and "collapse needs `σ + I + R ≥ B`" fail if collapse means one or more compactions per step | `compactRate_lt_one_iff` |
| K2 | `k2_first_cycle_false` | the first cycle has budget `B`, not `B'` | `flat_horizon_full_le` |
| R2 | `r2_fails_at_one` | the closed form and the limit fail at `r = 1` | add `r < 1` |
| R5, T1 | `r5_equality_for_equal_rates` | log-convexity does not exclude a geometric curve | `mixSurvival_logConvex_strict` |
| table, SUM and GREP | `plateau_formula_not_upper_bound` | `ln(1/τ)/h_inf` is not an upper bound when the hazard rises to its plateau | it is an approximation for small `h_inf` and long runs |
| table, HIER | `tree_hazard_tendsto_one`, `tree_run_faster_than_geometric` | `n^(-gamma)` is the success of a lookup, not the hazard | hazard `1 - n^(-gamma)` |
| H4 | `linear_hazard_not_global` | `h t ≥ c t` for all `t` is impossible | `t < T` |
| C4 | `c4_depends_on_target` | the same hazard gives no limit for `τ = 1/2` and a finite one for `τ = 0.65` | state the target `τ` |

## What the proofs do not cover

- A1 (independent facts and lookups) is built into the formulas. It is not derived.
- A step with `d` needed facts is not modelled in the retention part. There each step has one access.
- K1' (information theory bound with mean recall) is not proved in Lean.
- P3 and P4 use the mean corrupted fraction and treat the `d` facts read as independent.
- P5 assumes Poisson compactions. With evenly spaced compactions the share is an approximation.
- P1 assumes a hazard that grows linearly inside a cycle and a fixed loss per compaction.
- The numbers `r`, `a`, `x`, `q`, `s`, `β`, `ℓ` depend on model and harness and must be measured.
