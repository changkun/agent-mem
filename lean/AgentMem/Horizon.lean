import Mathlib

/-!
# Horizon (spec items H1 to H7)

`h t` is the probability that step `t` fails, given that all earlier steps succeeded.
`survival h T` is the probability that the first `T` steps all succeed.

The hazard `h` is a property of a pair (model, harness). The theorems below say which
shapes of `h` give a finite horizon and which do not. Compaction policy, index, retries
and verification change the shape of `h`, so they decide which theorem applies.
-/

open Filter Topology Finset

namespace AgentMem

/-- Probability that the first `T` steps all succeed: the product of `1 - h t` for `t < T`. -/
noncomputable def survival (h : ℕ → ℝ) (T : ℕ) : ℝ := ∏ t ∈ range T, (1 - h t)

@[simp] lemma survival_zero (h : ℕ → ℝ) : survival h 0 = 1 := by simp [survival]

lemma survival_succ (h : ℕ → ℝ) (T : ℕ) :
    survival h (T + 1) = survival h T * (1 - h T) := by
  simp [survival, prod_range_succ]

/-- Survival is nonnegative when hazards are at most 1. -/
lemma survival_nonneg {h : ℕ → ℝ} {T : ℕ} (h1 : ∀ t < T, h t ≤ 1) : 0 ≤ survival h T :=
  prod_nonneg fun t ht => sub_nonneg.2 (h1 t (mem_range.1 ht))

/-- Survival is positive when hazards are below 1. -/
lemma survival_pos {h : ℕ → ℝ} {T : ℕ} (h1 : ∀ t < T, h t < 1) : 0 < survival h T :=
  prod_pos fun t ht => sub_pos.2 (h1 t (mem_range.1 ht))

/-- Survival is at most 1 when hazards are probabilities. -/
lemma survival_le_one {h : ℕ → ℝ} {T : ℕ} (h0 : ∀ t < T, 0 ≤ h t) (h1 : ∀ t < T, h t ≤ 1) :
    survival h T ≤ 1 :=
  prod_le_one₀ (fun t ht => sub_nonneg.2 (h1 t (mem_range.1 ht)))
    fun t ht => sub_le_self _ (h0 t (mem_range.1 ht))

/-- A larger hazard at each step gives a smaller survival. -/
lemma survival_anti_hazard {h h' : ℕ → ℝ} {T : ℕ} (hle : ∀ t < T, h t ≤ h' t)
    (h1 : ∀ t < T, h' t ≤ 1) : survival h' T ≤ survival h T :=
  prod_le_prod₀ (fun t ht => sub_nonneg.2 (h1 t (mem_range.1 ht)))
    fun t ht => sub_le_sub_left (hle t (mem_range.1 ht)) 1

/-- Survival does not increase with the number of steps. -/
lemma survival_antitone {h : ℕ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) :
    Antitone (survival h) := by
  refine antitone_nat_of_succ_le fun T => ?_
  rw [survival_succ]
  exact mul_le_of_le_one_right (survival_nonneg fun t _ => h1 t) (sub_le_self _ (h0 T))

/-! ### H1 -/

/-- H1, lower bound. The chance of any failure in `T` steps is at most the sum of the
step failure rates (union bound). -/
theorem one_sub_sum_le_survival {h : ℕ → ℝ} {T : ℕ} (h0 : ∀ t < T, 0 ≤ h t)
    (h1 : ∀ t < T, h t ≤ 1) : 1 - ∑ t ∈ range T, h t ≤ survival h T := by
  induction T with
  | zero => simp
  | succ T ih =>
    have ih' := ih (fun t ht => h0 t (by omega)) (fun t ht => h1 t (by omega))
    have hS : survival h T ≤ 1 :=
      survival_le_one (fun t ht => h0 t (by omega)) (fun t ht => h1 t (by omega))
    have hT := h0 T (by omega)
    rw [survival_succ, sum_range_succ]
    nlinarith

/-- H1, upper bound. Survival is at most `exp` of minus the summed hazard. -/
theorem survival_le_exp_neg_sum {h : ℕ → ℝ} {T : ℕ} (h1 : ∀ t < T, h t ≤ 1) :
    survival h T ≤ Real.exp (-∑ t ∈ range T, h t) := by
  rw [← sum_neg_distrib, Real.exp_sum]
  exact prod_le_prod₀ (fun t ht => sub_nonneg.2 (h1 t (mem_range.1 ht)))
    fun t _ => Real.one_sub_le_exp_neg (h t)

/-! ### H2 -/

/-- H2 (dichotomy). For hazards in `[0, 1)`, survival has a positive limit if and only if
the hazards have a finite sum. -/
theorem survival_pos_limit_iff_summable {h : ℕ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t < 1) :
    (∃ p > 0, Tendsto (survival h) atTop (𝓝 p)) ↔ Summable h := by
  have hanti := survival_antitone h0 fun t => (h1 t).le
  constructor
  · rintro ⟨p, hp, hlim⟩
    refine summable_of_sum_range_le (c := -Real.log p) h0 fun T => ?_
    have hpT : p ≤ survival h T := hanti.le_of_tendsto hlim T
    have hle := hpT.trans (survival_le_exp_neg_sum (T := T) fun t _ => (h1 t).le)
    have := (Real.log_le_iff_le_exp hp).2 hle
    linarith
  · intro hs
    -- choose `N` so that the hazard after `N` sums to less than 1/2
    obtain ⟨N, hN⟩ : ∃ N, ∑' i, h (i + N) < 1 / 2 :=
      ((tendsto_sum_nat_add h).eventually (gt_mem_nhds (by norm_num))).exists
    have hsN : Summable fun i => h (i + N) := (summable_nat_add_iff N).2 hs
    have hPN : 0 < survival h N := survival_pos fun t _ => h1 t
    have hsplit : ∀ T, survival h (N + T) = survival h N * survival (fun i => h (i + N)) T := by
      intro T
      simp only [survival, prod_range_add, add_comm]
    have hlow : ∀ T, survival h N / 2 ≤ survival h T := by
      intro T
      have h2 : (1 : ℝ) / 2 ≤ survival (fun i => h (i + N)) T := by
        have := one_sub_sum_le_survival (h := fun i => h (i + N)) (T := T)
          (fun t _ => h0 _) (fun t _ => (h1 _).le)
        have := hsN.sum_le_tsum (range T) fun i _ => h0 _
        linarith
      calc survival h N / 2 ≤ survival h (N + T) := by rw [hsplit]; nlinarith
        _ ≤ survival h T := hanti (by omega)
    have hbdd : BddBelow (Set.range (survival h)) := ⟨_, by rintro _ ⟨T, rfl⟩; exact hlow T⟩
    exact ⟨_, lt_of_lt_of_le (by positivity) (le_ciInf hlow), tendsto_atTop_ciInf hanti hbdd⟩

/-- H2, consequence for the horizon. For hazards in `[0, 1)`, survival falls below every
positive target after finitely many steps if and only if the hazards have an infinite sum. -/
theorem finite_horizon_iff_not_summable {h : ℕ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t < 1) :
    (∀ τ > 0, ∃ T, survival h T < τ) ↔ ¬ Summable h := by
  have hanti := survival_antitone h0 fun t => (h1 t).le
  rw [← survival_pos_limit_iff_summable h0 h1]
  constructor
  · rintro hfin ⟨p, hp, hlim⟩
    obtain ⟨T, hT⟩ := hfin p hp
    exact absurd (hanti.le_of_tendsto hlim T) (not_le.2 hT)
  · intro hno τ hτ
    by_contra hcon
    push Not at hcon
    exact hno ⟨_, lt_of_lt_of_le hτ (le_ciInf hcon),
      tendsto_atTop_ciInf hanti ⟨τ, by rintro _ ⟨T, rfl⟩; exact hcon T⟩⟩

/-- H2, consequence for a hazard that levels off. If the hazard tends to a constant `c > 0`,
survival falls below every positive target. The hazard may start at zero and rise, a case that
H3 does not cover. -/
theorem finite_horizon_of_tendsto_pos {h : ℕ → ℝ} {c : ℝ} (h0 : ∀ t, 0 ≤ h t)
    (h1 : ∀ t, h t < 1) (hc : 0 < c) (hlim : Tendsto h atTop (𝓝 c)) :
    ∀ τ > 0, ∃ T, survival h T < τ := by
  rw [finite_horizon_iff_not_summable h0 h1]
  intro hs
  exact hc.ne' (tendsto_nhds_unique hlim hs.tendsto_atTop_zero)

/-! ### H3 and H4 -/

/-- H3. If each of the first `T` steps fails with probability at least `c > 0`, and the
whole run still succeeds with probability at least `τ`, then `T ≤ ln(1/τ) / c`. -/
theorem horizon_le_of_hazard_ge {h : ℕ → ℝ} {T : ℕ} {c τ : ℝ} (hc : 0 < c) (hτ : 0 < τ)
    (hlow : ∀ t < T, c ≤ h t) (h1 : ∀ t < T, h t ≤ 1) (hP : τ ≤ survival h T) :
    (T : ℝ) ≤ Real.log (1 / τ) / c := by
  have hsum : (T : ℝ) * c ≤ ∑ t ∈ range T, h t := by
    simpa using card_nsmul_le_sum (range T) h c fun t ht => hlow t (mem_range.1 ht)
  have := (Real.log_le_iff_le_exp hτ).2 (hP.trans (survival_le_exp_neg_sum h1))
  rw [le_div_iff₀ hc, one_div, Real.log_inv]
  linarith

/-- H4. If the hazard of step `t` is at least `c * t` for every `t < T`, then survival at `T`
is at most `exp (-c T (T-1) / 2)`. The hypothesis is only on `t < T`, see
`linear_hazard_not_global`. -/
theorem survival_le_of_linear_hazard {h : ℕ → ℝ} {T : ℕ} {c : ℝ}
    (hlow : ∀ t < T, c * t ≤ h t) (h1 : ∀ t < T, h t ≤ 1) :
    survival h T ≤ Real.exp (-c * T * (T - 1) / 2) := by
  refine (survival_le_exp_neg_sum h1).trans (Real.exp_le_exp.2 ?_)
  have hgauss : ∀ n : ℕ, ∑ t ∈ range n, c * (t : ℝ) = c * n * (n - 1) / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
  have : ∑ t ∈ range T, c * (t : ℝ) ≤ ∑ t ∈ range T, h t :=
    sum_le_sum fun t ht => hlow t (mem_range.1 ht)
  rw [hgauss] at this
  linarith

/-- H4, horizon form. Under a linearly growing hazard `T (T - 1) ≤ 2 ln(1/τ) / c`, so the
horizon is at most of order `sqrt (ln(1/τ) / c)`. -/
theorem horizon_sq_le_of_linear_hazard {h : ℕ → ℝ} {T : ℕ} {c τ : ℝ} (hc : 0 < c) (hτ : 0 < τ)
    (hlow : ∀ t < T, c * t ≤ h t) (h1 : ∀ t < T, h t ≤ 1) (hP : τ ≤ survival h T) :
    (T : ℝ) * (T - 1) ≤ 2 * Real.log (1 / τ) / c := by
  have := (Real.log_le_iff_le_exp hτ).2 (hP.trans (survival_le_of_linear_hazard hlow h1))
  rw [le_div_iff₀ hc, one_div, Real.log_inv]
  linarith

/-- H4, scope. A failure probability cannot stay above `c * t` for all `t` when `c > 0`,
because it is at most 1. So H4 has content only on a finite range of steps. -/
theorem linear_hazard_not_global {h : ℕ → ℝ} {c : ℝ} (hc : 0 < c) (h1 : ∀ t, h t ≤ 1) :
    ¬ ∀ t : ℕ, c * t ≤ h t := by
  intro hall
  obtain ⟨n, hn⟩ := exists_nat_gt (1 / c)
  have := (div_lt_iff₀ hc).1 hn
  linarith [hall n, h1 n]

/-! ### H5 -/

/-- H5, closed form. With `h t = 1/(t+2)^2` the survival is `(T+2) / (2 (T+1))`. -/
theorem survival_inv_sq (T : ℕ) :
    survival (fun t => 1 / ((t : ℝ) + 2) ^ 2) T = (T + 2) / (2 * (T + 1)) := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [survival_succ, ih]
    push_cast
    have h1 : (T : ℝ) + 1 ≠ 0 := by positivity
    have h2 : (T : ℝ) + 2 ≠ 0 := by positivity
    have h3 : (T : ℝ) + 1 + 1 ≠ 0 := by positivity
    field_simp
    ring

/-- H5, bound. Every step can fail with positive probability and the run still succeeds with
probability at least 1/2 at every length. So a nonzero failure rate alone does not imply a
finite horizon. -/
theorem half_le_survival_inv_sq (T : ℕ) :
    1 / 2 ≤ survival (fun t => 1 / ((t : ℝ) + 2) ^ 2) T := by
  rw [survival_inv_sq, div_le_div_iff₀ (by norm_num) (by positivity)]
  linarith

/-! ### H6 -/

/-- Probability of success within `m` attempts. Each attempt finds the right value with
probability `q`, returns a wrong value that is accepted with probability `s`, and is a
detected miss with probability `1 - q - s`. Only a detected miss leads to another attempt. -/
noncomputable def retrySuccess (q s : ℝ) (m : ℕ) : ℝ := ∑ i ∈ range m, q * (1 - q - s) ^ i

/-- H6, model check. With one more attempt allowed, the first attempt succeeds with probability
`q`, and after a detected miss (probability `1 - q - s`) the other `m` attempts are used. The
sum in `retrySuccess` is this process. -/
theorem retrySuccess_step (q s : ℝ) (m : ℕ) :
    retrySuccess q s (m + 1) = q + (1 - q - s) * retrySuccess q s m := by
  rw [retrySuccess, sum_range_succ', retrySuccess, mul_sum, pow_zero, mul_one, add_comm]
  congr 1
  exact sum_congr rfl fun i _ => by ring

/-- H6, model check. Within `m` attempts a step ends in success, in an accepted wrong value
(`retrySuccess s q m`, the same sum with `q` and `s` exchanged), or in `m` detected misses. The
three probabilities sum to one. -/
theorem retry_outcomes_total (q s : ℝ) (m : ℕ) :
    retrySuccess q s m + retrySuccess s q m + (1 - q - s) ^ m = 1 := by
  have := mul_neg_geom_sum (1 - q - s) m
  have e : retrySuccess s q m = ∑ i ∈ range m, s * (1 - q - s) ^ i :=
    sum_congr rfl fun i _ => by ring
  rw [e, retrySuccess, ← mul_sum, ← mul_sum]
  linear_combination this

/-- H6, side effect of retries. The probability that a wrong value is accepted does not fall
with the number of attempts. More attempts give more chances of a silent error. -/
theorem retrySilent_monotone {q s : ℝ} (hs : 0 ≤ s) (hqs1 : q + s ≤ 1) :
    Monotone (retrySuccess s q) := by
  refine monotone_nat_of_le_succ fun m => ?_
  rw [retrySuccess, retrySuccess, sum_range_succ]
  have : 0 ≤ s * (1 - s - q) ^ m := mul_nonneg hs (pow_nonneg (by linarith) m)
  linarith

/-- H6, closed form. Success within `m` attempts is `q (1 - (1-q-s)^m) / (q+s)`. -/
theorem retrySuccess_eq {q s : ℝ} (hqs : q + s ≠ 0) (m : ℕ) :
    retrySuccess q s m = q * (1 - (1 - q - s) ^ m) / (q + s) := by
  have := mul_neg_geom_sum (1 - q - s) m
  rw [retrySuccess, ← mul_sum, eq_div_iff hqs, ← this]
  ring

/-- H6, upper bound. No number of attempts gives success above `q / (q+s)`. Retries remove
detected misses but not silent errors. -/
theorem retrySuccess_le {q s : ℝ} (hq : 0 ≤ q) (hqs : 0 < q + s) (hqs1 : q + s ≤ 1) (m : ℕ) :
    retrySuccess q s m ≤ q / (q + s) := by
  rw [retrySuccess_eq hqs.ne']
  have : 0 ≤ (1 - q - s) ^ m := pow_nonneg (by linarith) m
  gcongr
  nlinarith

/-- H6, limit. With more and more attempts the success probability tends to `q / (q+s)`. -/
theorem retrySuccess_tendsto {q s : ℝ} (hqs : 0 < q + s) (hqs1 : q + s ≤ 1) :
    Tendsto (retrySuccess q s) atTop (𝓝 (q / (q + s))) := by
  have hpow : Tendsto (fun m : ℕ => (1 - q - s) ^ m) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have := ((hpow.const_sub 1).const_mul q).div_const (q + s)
  simp only [sub_zero, mul_one] at this
  exact this.congr fun m => (retrySuccess_eq hqs.ne' m).symm

/-- H6 with H3. If each attempt has a silent error rate `s > 0`, then no retry schedule `m`
removes the finite horizon: `T ≤ ln(1/τ) (q+s) / s`. -/
theorem horizon_le_of_silent_error {q s τ : ℝ} (hq : 0 ≤ q) (hs : 0 < s) (hqs1 : q + s ≤ 1)
    (hτ : 0 < τ) (m : ℕ → ℕ) {T : ℕ}
    (hP : τ ≤ survival (fun t => 1 - retrySuccess q s (m t)) T) :
    (T : ℝ) ≤ Real.log (1 / τ) * (q + s) / s := by
  have hqs : 0 < q + s := by linarith
  have hfloor : ∀ t < T, s / (q + s) ≤ 1 - retrySuccess q s (m t) := by
    intro t _
    have h1 := retrySuccess_le hq hqs hqs1 (m t)
    have h2 : s / (q + s) = 1 - q / (q + s) := by field_simp; ring
    linarith
  have hle1 : ∀ t < T, 1 - retrySuccess q s (m t) ≤ 1 := by
    intro t _
    have : 0 ≤ retrySuccess q s (m t) :=
      sum_nonneg fun i _ => mul_nonneg hq (pow_nonneg (by linarith) i)
    linarith
  have := horizon_le_of_hazard_ge (div_pos hs hqs) hτ hfloor hle1 hP
  rwa [div_div_eq_mul_div] at this

/-! ### H7 -/

/-- H7. Suppose every failed attempt is detected and attempts at a step fail independently
with probability `f` in `(0, 1)`. Then `O(log t)` attempts at step `t` are enough to keep
the survival at least 1/2 at every length. -/
theorem exists_log_retries {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1) :
    ∃ m : ℕ → ℕ,
      (∀ t, (m t : ℝ) ≤ 2 * Real.log ((t : ℝ) + 2) / Real.log (1 / f) + 1) ∧
      ∀ T, 1 / 2 ≤ survival (fun t => f ^ m t) T := by
  have hL : 0 < Real.log (1 / f) := Real.log_pos (by rw [lt_div_iff₀ hf0]; linarith)
  refine ⟨fun t => ⌈2 * Real.log ((t : ℝ) + 2) / Real.log (1 / f)⌉₊, fun t => ?_, fun T => ?_⟩
  · have : 0 ≤ Real.log ((t : ℝ) + 2) := Real.log_nonneg (by linarith [t.cast_nonneg (α := ℝ)])
    exact (Nat.ceil_lt_add_one (by positivity)).le
  · refine (half_le_survival_inv_sq T).trans (survival_anti_hazard (fun t _ => ?_) fun t _ => ?_)
    · have ht : (0 : ℝ) < (t : ℝ) + 2 := by positivity
      have hceil := Nat.le_ceil (2 * Real.log ((t : ℝ) + 2) / Real.log (1 / f))
      rw [div_le_iff₀ hL, one_div, Real.log_inv] at hceil
      rw [← Real.log_le_log_iff (by positivity) (by positivity)]
      simp only [one_div, Real.log_inv, Real.log_pow, Nat.cast_ofNat] at hceil ⊢
      linarith
    · rw [div_le_one (by positivity)]
      nlinarith [t.cast_nonneg (α := ℝ)]

/-- H7, total cost. A retry schedule within the bound of H7 uses at most
`T (2 ln(T+1) / ln(1/f) + 1)` attempts in the first `T` steps. -/
theorem total_log_retries_le {f : ℝ} (hf0 : 0 < f) (hf1 : f < 1) {m : ℕ → ℕ}
    (hm : ∀ t, (m t : ℝ) ≤ 2 * Real.log ((t : ℝ) + 2) / Real.log (1 / f) + 1) (T : ℕ) :
    ∑ t ∈ range T, (m t : ℝ) ≤ T * (2 * Real.log ((T : ℝ) + 1) / Real.log (1 / f) + 1) := by
  have hL : 0 < Real.log (1 / f) := Real.log_pos (by rw [lt_div_iff₀ hf0]; linarith)
  have := sum_le_card_nsmul (range T) (fun t => (m t : ℝ))
    (2 * Real.log ((T : ℝ) + 1) / Real.log (1 / f) + 1) fun t ht => ?_
  · rwa [card_range, nsmul_eq_mul] at this
  · have ht' : (t : ℝ) + 1 ≤ T := by exact_mod_cast mem_range.1 ht
    refine (hm t).trans ?_
    gcongr ?_ + 1
    refine div_le_div_of_nonneg_right ?_ hL.le
    have : Real.log ((t : ℝ) + 2) ≤ Real.log ((T : ℝ) + 1) :=
      Real.log_le_log (by positivity) (by linarith)
    linarith

/-- H7, lower bound on cost. Any retry schedule that reaches survival `τ < 1` at length `T`
needs at least `T ln(T / ln(1/τ)) / ln(1/f)` attempts in total. So the logarithmic cost per
step in H7 cannot be improved in order. -/
theorem total_retries_ge {f τ : ℝ} (hf0 : 0 < f) (hf1 : f < 1) (hτ0 : 0 < τ) (hτ1 : τ < 1)
    {m : ℕ → ℕ} {T : ℕ} (hT : 0 < T) (hP : τ ≤ survival (fun t => f ^ m t) T) :
    T * Real.log (T / Real.log (1 / τ)) / Real.log (1 / f) ≤ ∑ t ∈ range T, (m t : ℝ) := by
  have hL : 0 < Real.log (1 / f) := Real.log_pos (by rw [lt_div_iff₀ hf0]; linarith)
  have hW : 0 < Real.log (1 / τ) := Real.log_pos (by rw [lt_div_iff₀ hτ0]; linarith)
  have hTr : (0 : ℝ) < T := by exact_mod_cast hT
  -- the summed hazard is at most `ln(1/τ)`
  have hsum : ∑ t ∈ range T, f ^ m t ≤ Real.log (1 / τ) := by
    have := (Real.log_le_iff_le_exp hτ0).2 (hP.trans
      (survival_le_exp_neg_sum fun t _ => pow_le_one₀ hf0.le hf1.le))
    rw [one_div, Real.log_inv]
    linarith
  -- Jensen for `exp`: an even split of the attempts has the least summed hazard
  have hjensen := convexOn_exp.map_sum_le (t := range T) (w := fun _ => (T : ℝ)⁻¹)
    (p := fun t => (m t : ℝ) * Real.log f) (fun _ _ => by positivity)
    (by simp [hTr.ne']) (fun _ _ => Set.mem_univ _)
  have hpow : ∀ t, Real.exp ((m t : ℝ) * Real.log f) = f ^ m t := fun t => by
    rw [Real.exp_natCast_mul, Real.exp_log hf0]
  simp only [smul_eq_mul, hpow, ← mul_sum, ← sum_mul] at hjensen
  have h1 : Real.exp ((T : ℝ)⁻¹ * ((∑ t ∈ range T, (m t : ℝ)) * Real.log f))
      ≤ Real.log (1 / τ) / T := by
    rw [div_eq_inv_mul]
    exact hjensen.trans (mul_le_mul_of_nonneg_left hsum (by positivity))
  have h2 := (Real.le_log_iff_exp_le (by positivity)).2 h1
  have h3 : Real.log (Real.log (1 / τ) / T) = -Real.log (T / Real.log (1 / τ)) := by
    rw [← Real.log_inv, inv_div]
  have h4 : Real.log (1 / f) = -Real.log f := by rw [one_div, Real.log_inv]
  rw [h3, inv_mul_le_iff₀ hTr] at h2
  rw [div_le_iff₀ hL, h4]
  linarith

/-- H7, converse for a bounded retry budget. If no step gets more than `M` attempts, the
hazard stays at least `f^M` and the horizon is at most `ln(1/τ) / f^M`. The bound is finite
for every `M` and grows exponentially in `M`. -/
theorem horizon_le_of_bounded_retries {f τ : ℝ} (hf0 : 0 < f) (hf1 : f ≤ 1) (hτ : 0 < τ)
    {M : ℕ} {m : ℕ → ℕ} {T : ℕ} (hm : ∀ t < T, m t ≤ M)
    (hP : τ ≤ survival (fun t => f ^ m t) T) :
    (T : ℝ) ≤ Real.log (1 / τ) / f ^ M :=
  horizon_le_of_hazard_ge (pow_pos hf0 M) hτ
    (fun t ht => pow_le_pow_of_le_one hf0.le hf1 (hm t ht))
    (fun _ _ => pow_le_one₀ hf0.le hf1) hP

/-- H7, scope. Suppose that at each step, with probability `c > 0`, there is a fault shared
by all attempts (for example a corrupt fact in the summary that every attempt reads), and
otherwise attempts fail independently with probability `f`. Then no retry schedule removes
the finite horizon: `T ≤ ln(1/τ) / c`. -/
theorem horizon_le_of_shared_fault {c f τ : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hf0 : 0 ≤ f)
    (hf1 : f ≤ 1) (hτ : 0 < τ) (m : ℕ → ℕ) {T : ℕ}
    (hP : τ ≤ survival (fun t => c + (1 - c) * f ^ m t) T) :
    (T : ℝ) ≤ Real.log (1 / τ) / c := by
  refine horizon_le_of_hazard_ge hc hτ (fun t _ => ?_) (fun t _ => ?_) hP
  · have : 0 ≤ (1 - c) * f ^ m t := mul_nonneg (by linarith) (pow_nonneg hf0 _)
    linarith
  · have : (1 - c) * f ^ m t ≤ (1 - c) * 1 :=
      mul_le_mul_of_nonneg_left (pow_le_one₀ hf0 hf1) (by linarith)
    linarith

end AgentMem
