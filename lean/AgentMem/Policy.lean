import Mathlib

/-!
# Policy (spec items P1 to P5)

These items are about harness choices: how often to compact (P1, P2), how strongly to
verify derived facts (P3, P4), and how much context lookups may use (P5).
-/

open Filter Topology Set

namespace AgentMem

/-! ### P1 and P2: when to compact -/

/-- Mean hazard per step when the harness compacts every `L` steps. `h0` is the base rate,
`β` is the growth of the hazard per step inside a cycle (context rot), and `ℓ` is the loss
caused by one compaction. -/
noncomputable def meanHazard (h0 β ℓ L : ℝ) : ℝ := h0 + β * L / 2 + ℓ / L

/-- The cycle length `sqrt (2 ℓ / β)`. -/
noncomputable def optCycle (β ℓ : ℝ) : ℝ := √(2 * ℓ / β)

lemma optCycle_pos {β ℓ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) : 0 < optCycle β ℓ :=
  Real.sqrt_pos.2 (by positivity)

lemma optCycle_sq {β ℓ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) : β * optCycle β ℓ ^ 2 = 2 * ℓ := by
  rw [optCycle, Real.sq_sqrt (by positivity)]
  field_simp

lemma mul_optCycle {β ℓ : ℝ} (hβ : 0 < β) : β * optCycle β ℓ = √(2 * β * ℓ) := by
  have h : 2 * β * ℓ = β ^ 2 * (2 * ℓ / β) := by field_simp
  rw [h, Real.sqrt_mul (sq_nonneg β), Real.sqrt_sq hβ.le, optCycle]

/-- P1, model check. In a cycle of `L` whole steps with hazard `h0 + β t` at position `t`,
plus one loss `ℓ`, the average per step is `meanHazard` with base rate `h0 - β/2`. So the
continuous formula has the right shape and only the base rate is shifted. -/
theorem cycle_average (h0 β ℓ : ℝ) {L : ℕ} (hL : 0 < L) :
    (∑ t ∈ Finset.range L, (h0 + β * t) + ℓ) / L = meanHazard (h0 - β / 2) β ℓ L := by
  have hsum : ∀ n : ℕ, ∑ t ∈ Finset.range n, (h0 + β * (t : ℝ))
      = n * h0 + β * n * (n - 1) / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  have : (L : ℝ) ≠ 0 := by positivity
  rw [hsum, meanHazard]
  field_simp
  ring

/-- The gap between the mean hazard and its minimum is an explicit square. -/
lemma meanHazard_sub_min (h0 : ℝ) {β ℓ L : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) (hL : 0 < L) :
    meanHazard h0 β ℓ L - (h0 + √(2 * β * ℓ)) = β / (2 * L) * (L - optCycle β ℓ) ^ 2 := by
  have hsq := optCycle_sq hβ hℓ
  rw [← mul_optCycle hβ, meanHazard]
  field_simp
  linear_combination -hsq

/-- P1 (square-root law), bound. No cycle length gives a mean hazard below
`h0 + sqrt (2 β ℓ)`. -/
theorem meanHazard_ge (h0 : ℝ) {β ℓ L : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) (hL : 0 < L) :
    h0 + √(2 * β * ℓ) ≤ meanHazard h0 β ℓ L := by
  have := meanHazard_sub_min h0 hβ hℓ hL
  have : 0 ≤ β / (2 * L) * (L - optCycle β ℓ) ^ 2 := by positivity
  linarith

/-- P1 (square-root law), equality case. The minimum is reached exactly at
`L = sqrt (2 ℓ / β)`. -/
theorem meanHazard_eq_iff (h0 : ℝ) {β ℓ L : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) (hL : 0 < L) :
    meanHazard h0 β ℓ L = h0 + √(2 * β * ℓ) ↔ L = optCycle β ℓ := by
  rw [← sub_eq_zero, meanHazard_sub_min h0 hβ hℓ hL, mul_eq_zero, pow_eq_zero_iff two_ne_zero,
    sub_eq_zero, or_iff_right (by positivity)]

/-- Difference of the mean hazard at two cycle lengths. -/
lemma meanHazard_sub (h0 ℓ : ℝ) {β L₁ L₂ : ℝ} (h₁ : 0 < L₁) (h₂ : 0 < L₂) :
    meanHazard h0 β ℓ L₂ - meanHazard h0 β ℓ L₁
      = (L₂ - L₁) * (β * (L₁ * L₂) - 2 * ℓ) / (2 * (L₁ * L₂)) := by
  rw [meanHazard, meanHazard]
  field_simp
  ring

/-- P2, exact rule. A shorter cycle `L₁ < L₂` has a strictly lower hazard if and only if
`2 ℓ / β < L₁ L₂`, that is `L*^2 < L₁ L₂`. So cutting a long cycle helps only if the new cycle is
longer than `L*^2 / L₂`. -/
theorem meanHazard_lt_iff (h0 : ℝ) {β ℓ L₁ L₂ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ)
    (h₁ : 0 < L₁) (h₁₂ : L₁ < L₂) :
    meanHazard h0 β ℓ L₁ < meanHazard h0 β ℓ L₂ ↔ optCycle β ℓ ^ 2 < L₁ * L₂ := by
  have h₂ : 0 < L₂ := h₁.trans h₁₂
  have hd := sub_pos.2 h₁₂
  rw [← sub_pos, meanHazard_sub h0 ℓ h₁ h₂, ← optCycle_sq hβ hℓ, ← mul_sub,
    div_pos_iff_of_pos_right (by positivity), mul_pos_iff_of_pos_left hd,
    mul_pos_iff_of_pos_left hβ, sub_pos]

/-- P2. Above the optimal cycle length, a shorter cycle (more compactions) has a strictly
lower hazard, as long as it is not shorter than `L*`. So "more compactions are always worse" is
false. -/
theorem meanHazard_lt_of_optCycle_le (h0 : ℝ) {β ℓ L₁ L₂ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ)
    (h₁ : optCycle β ℓ ≤ L₁) (h₁₂ : L₁ < L₂) :
    meanHazard h0 β ℓ L₁ < meanHazard h0 β ℓ L₂ := by
  have hpos := optCycle_pos hβ hℓ
  have hL₁ : 0 < L₁ := hpos.trans_le h₁
  have hL₂ : 0 < L₂ := hL₁.trans h₁₂
  have hprod : optCycle β ℓ ^ 2 < L₁ * L₂ := by nlinarith
  have hgap : 0 < β * (L₁ * L₂) - 2 * ℓ := by
    rw [← optCycle_sq hβ hℓ, ← mul_sub]
    exact mul_pos hβ (sub_pos.2 hprod)
  rw [← sub_pos, meanHazard_sub h0 ℓ hL₁ hL₂]
  have := sub_pos.2 h₁₂
  positivity

/-- P2, other side. Below the optimal cycle length, a shorter cycle has a strictly higher
hazard. So the sign of the effect of extra compactions depends on the harness setting. -/
theorem meanHazard_gt_of_le_optCycle (h0 : ℝ) {β ℓ L₁ L₂ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ)
    (hL₁ : 0 < L₁) (h₁₂ : L₁ < L₂) (h₂ : L₂ ≤ optCycle β ℓ) :
    meanHazard h0 β ℓ L₂ < meanHazard h0 β ℓ L₁ := by
  have hL₂ : 0 < L₂ := hL₁.trans h₁₂
  have hprod : L₁ * L₂ < optCycle β ℓ ^ 2 := by nlinarith
  have hgap : 0 < 2 * ℓ - β * (L₁ * L₂) := by
    rw [← optCycle_sq hβ hℓ, ← mul_sub]
    exact mul_pos hβ (sub_pos.2 hprod)
  have hneg := meanHazard_sub h0 ℓ (β := β) hL₂ hL₁
  rw [← sub_pos, hneg, show (L₁ - L₂) * (β * (L₂ * L₁) - 2 * ℓ)
    = (L₂ - L₁) * (2 * ℓ - β * (L₁ * L₂)) by ring]
  have := sub_pos.2 h₁₂
  positivity

/-! ### P3 and P4: contamination of derived facts -/

/-- One round of contamination. `x` is the corrupted fraction. A new fact is correct if its
own derivation is correct (probability `1 - s`) and the `d` facts it reads are correct. An
error is detected with probability `v`. -/
noncomputable def contaminate (v s : ℝ) (d : ℕ) (x : ℝ) : ℝ :=
  (1 - v) * (1 - (1 - s) * (1 - x) ^ d)

/-- The contamination map sends fractions to fractions. -/
lemma contaminate_mem {v s x : ℝ} (hv : v ∈ Icc (0 : ℝ) 1) (hs : s ∈ Icc (0 : ℝ) 1)
    (hx : x ∈ Icc (0 : ℝ) 1) (d : ℕ) : contaminate v s d x ∈ Icc (0 : ℝ) 1 := by
  obtain ⟨hv0, hv1⟩ := hv
  obtain ⟨hs0, hs1⟩ := hs
  obtain ⟨hx0, hx1⟩ := hx
  have hp0 : 0 ≤ (1 - x) ^ d := pow_nonneg (by linarith) d
  have hp1 : (1 - x) ^ d ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hA0 : 0 ≤ (1 - s) * (1 - x) ^ d := mul_nonneg (by linarith) hp0
  have hA1 : (1 - s) * (1 - x) ^ d ≤ 1 :=
    (mul_le_of_le_one_left hp0 (by linarith)).trans hp1
  constructor
  · exact mul_nonneg (by linarith) (by linarith)
  · exact (mul_le_of_le_one_left (by linarith) (by linarith)).trans (by linarith)

/-- P3, linear bound (Bernoulli). The next corrupted fraction is at most
`(1 - v) (s + d x)`. -/
theorem contaminate_le_linear {v s x : ℝ} (hv : v ≤ 1) (hs : s ∈ Icc (0 : ℝ) 1)
    (hx : x ∈ Icc (0 : ℝ) 1) (d : ℕ) :
    contaminate v s d x ≤ (1 - v) * (s + d * x) := by
  obtain ⟨hs0, hs1⟩ := hs
  obtain ⟨hx0, hx1⟩ := hx
  have hB : 1 + (d : ℝ) * (-x) ≤ (1 + -x) ^ d := one_add_mul_le_pow (by linarith) d
  have hB' : 1 - d * x ≤ (1 - x) ^ d := by
    simpa [sub_eq_add_neg] using hB
  have hdx : 0 ≤ s * (d * x) := by positivity
  refine mul_le_mul_of_nonneg_left ?_ (by linarith)
  nlinarith [mul_le_mul_of_nonneg_left hB' (sub_nonneg.2 hs1)]

/-- P3, invariant bound for any sequence obeying the linear recursion. If
`ρ = d (1 - v) < 1`, corruption never exceeds the larger of its start value and
`(1 - v) s / (1 - ρ)`. -/
theorem contamination_le_max {v s : ℝ} {d : ℕ} {x : ℕ → ℝ} (hv : v ≤ 1)
    (hρ : d * (1 - v) < 1) (hrec : ∀ t, x (t + 1) ≤ (1 - v) * (s + d * x t)) (t : ℕ) :
    x t ≤ max (x 0) ((1 - v) * s / (1 - d * (1 - v))) := by
  set K := max (x 0) ((1 - v) * s / (1 - d * (1 - v)))
  have h1ρ : 0 < 1 - d * (1 - v) := by linarith
  have hK : (1 - v) * s ≤ K * (1 - d * (1 - v)) := (div_le_iff₀ h1ρ).1 (le_max_right _ _)
  have hρ0 : 0 ≤ d * (1 - v) := mul_nonneg d.cast_nonneg (by linarith)
  induction t with
  | zero => exact le_max_left _ _
  | succ t ih =>
    have := mul_le_mul_of_nonneg_left ih hρ0
    linarith [hrec t]

/-- P3, rate. If `ρ = d (1 - v) < 1`, the start value is forgotten at rate `ρ^t`:
corruption is at most `ρ^t x_0 + (1 - v) s / (1 - ρ)`. -/
theorem contamination_le_geometric {v s : ℝ} {d : ℕ} {x : ℕ → ℝ} (hv : v ≤ 1) (hs : 0 ≤ s)
    (hρ : d * (1 - v) < 1) (hrec : ∀ t, x (t + 1) ≤ (1 - v) * (s + d * x t)) (t : ℕ) :
    x t ≤ (d * (1 - v)) ^ t * x 0 + (1 - v) * s / (1 - d * (1 - v)) := by
  have h1ρ : 0 < 1 - d * (1 - v) := by linarith
  have hρ0 : 0 ≤ d * (1 - v) := mul_nonneg d.cast_nonneg (by linarith)
  set K := (1 - v) * s / (1 - d * (1 - v)) with hKdef
  have hK : K * (1 - d * (1 - v)) = (1 - v) * s := div_mul_cancel₀ _ h1ρ.ne'
  have hK0 : 0 ≤ K := div_nonneg (mul_nonneg (by linarith) hs) h1ρ.le
  induction t with
  | zero => simpa using hK0
  | succ t ih =>
    have := mul_le_mul_of_nonneg_left ih hρ0
    rw [pow_succ]
    linarith [hrec t]

/-- Iterates of the contamination map stay in `[0, 1]`. -/
lemma iterate_contaminate_mem {v s x₀ : ℝ} (hv : v ∈ Icc (0 : ℝ) 1) (hs : s ∈ Icc (0 : ℝ) 1)
    (hx : x₀ ∈ Icc (0 : ℝ) 1) (d t : ℕ) : (contaminate v s d)^[t] x₀ ∈ Icc (0 : ℝ) 1 := by
  induction t with
  | zero => simpa using hx
  | succ t ih =>
    rw [Function.iterate_succ_apply']
    exact contaminate_mem hv hs ih d

/-- P3 for the actual contamination map. If `d (1 - v) < 1`, repeated rounds keep the
corrupted fraction below the larger of `x_0` and `(1 - v) s / (1 - ρ)`. -/
theorem iterate_contaminate_le_max {v s x₀ : ℝ} {d : ℕ} (hv : v ∈ Icc (0 : ℝ) 1)
    (hs : s ∈ Icc (0 : ℝ) 1) (hx : x₀ ∈ Icc (0 : ℝ) 1) (hρ : d * (1 - v) < 1) (t : ℕ) :
    (contaminate v s d)^[t] x₀ ≤ max x₀ ((1 - v) * s / (1 - d * (1 - v))) := by
  refine contamination_le_max (x := fun t => (contaminate v s d)^[t] x₀) hv.2 hρ (fun t => ?_) t
  simp only [Function.iterate_succ_apply']
  exact contaminate_le_linear hv.2 hs (iterate_contaminate_mem hv hs hx d t) d

/-- The positive fixed point of the contamination map for `d = 2`, `s = 0`. -/
noncomputable def corruptFix (v : ℝ) : ℝ := (1 - 2 * v) / (1 - v)

/-- P4, fixed points. For `d = 2`, `s = 0` and `v < 1`, the fixed points of the
contamination map are exactly `0` and `(1 - 2v)/(1 - v)`. -/
theorem contaminate_fixed_iff {v x : ℝ} (hv : v < 1) :
    contaminate v 0 2 x = x ↔ x = 0 ∨ x = corruptFix v := by
  have h1v : 1 - v ≠ 0 := by linarith
  have key : contaminate v 0 2 x - x = x * ((1 - 2 * v) - x * (1 - v)) := by
    rw [contaminate]; ring
  rw [← sub_eq_zero, key, mul_eq_zero, sub_eq_zero, corruptFix, eq_div_iff h1v]
  exact or_congr_right eq_comm

/-- P4. For `d = 2` and `s = 0`, a positive corrupted fraction can persist unchanged if and
only if `v < 1/2`. -/
theorem exists_pos_fixed_iff {v : ℝ} (hv : v ∈ Icc (0 : ℝ) 1) :
    (∃ x ∈ Ioc (0 : ℝ) 1, contaminate v 0 2 x = x) ↔ v < 1 / 2 := by
  constructor
  · rintro ⟨x, ⟨hx0, hx1⟩, hfix⟩
    rcases hv.2.lt_or_eq with h | rfl
    · have hx := ((contaminate_fixed_iff h).1 hfix).resolve_left hx0.ne'
      rw [hx, corruptFix] at hx0
      have := (div_pos_iff_of_pos_right (by linarith)).1 hx0
      linarith
    · simp [contaminate] at hfix
      linarith
  · intro h
    have h1v : 0 < 1 - v := by linarith
    refine ⟨corruptFix v, ⟨div_pos (by linarith) h1v, ?_⟩,
      (contaminate_fixed_iff (by linarith)).2 (Or.inr rfl)⟩
    rw [corruptFix, div_le_one h1v]
    linarith [hv.1]

/-- P4, persistence. For `d = 2`, `s = 0` and `v < 1/2`, corruption that starts at `x_0 > 0`
never falls below `min x_0 x*`, although no new errors are made. -/
theorem corruption_persists {v x₀ : ℝ} (hv0 : 0 ≤ v) (hv : v < 1 / 2)
    (hx : x₀ ∈ Ioc (0 : ℝ) 1) (t : ℕ) :
    min x₀ (corruptFix v) ≤ (contaminate v 0 2)^[t] x₀ := by
  have hvI : v ∈ Icc (0 : ℝ) 1 := ⟨hv0, by linarith⟩
  have h1v : 0 < 1 - v := by linarith
  set z := corruptFix v with hz
  have hz0 : 0 < z := div_pos (by linarith) h1v
  have hzeq : z * (1 - v) = 1 - 2 * v := div_mul_cancel₀ _ h1v.ne'
  set c := min x₀ z with hc
  have hc0 : 0 < c := lt_min hx.1 hz0
  have hcz : c ≤ z := min_le_right _ _
  induction t with
  | zero => exact min_le_left _ _
  | succ t ih =>
    rw [Function.iterate_succ_apply']
    set y := (contaminate v 0 2)^[t] x₀
    have hy : y ∈ Icc (0 : ℝ) 1 :=
      iterate_contaminate_mem hvI (by simp) ⟨hx.1.le, hx.2⟩ 2 t
    -- the map is increasing on `[0, 1]`, and it does not decrease points below `z`
    have hmono : contaminate v 0 2 c ≤ contaminate v 0 2 y := by
      have : contaminate v 0 2 y - contaminate v 0 2 c = (1 - v) * ((y - c) * (2 - y - c)) := by
        simp only [contaminate]; ring
      have h2 : 0 ≤ (y - c) * (2 - y - c) :=
        mul_nonneg (sub_nonneg.2 ih) (by linarith [hy.2, ih])
      nlinarith [mul_nonneg h1v.le h2]
    have hup : c ≤ contaminate v 0 2 c := by
      have : contaminate v 0 2 c - c = c * ((z - c) * (1 - v)) := by
        simp only [contaminate]; linear_combination -c * hzeq
      have h2 : 0 ≤ c * ((z - c) * (1 - v)) :=
        mul_nonneg hc0.le (mul_nonneg (sub_nonneg.2 hcz) h1v.le)
      linarith
    exact hup.trans hmono

/-- P4, limit above the threshold. For `d = 2`, `s = 0` and `v < 1/2`, any positive start
value leads to the same corrupted fraction `(1 - 2v)/(1 - v)`. -/
theorem corruption_tendsto_fix {v x₀ : ℝ} (hv0 : 0 ≤ v) (hv : v < 1 / 2)
    (hx : x₀ ∈ Ioc (0 : ℝ) 1) :
    Tendsto (fun t => (contaminate v 0 2)^[t] x₀) atTop (𝓝 (corruptFix v)) := by
  have hvI : v ∈ Icc (0 : ℝ) 1 := ⟨hv0, by linarith⟩
  have h1v : 0 < 1 - v := by linarith
  have hzeq : corruptFix v * (1 - v) = 1 - 2 * v := div_mul_cancel₀ _ h1v.ne'
  set z := corruptFix v with hz
  have hz0 : 0 < z := div_pos (by linarith) h1v
  set c := min x₀ z with hc
  have hc0 : 0 < c := lt_min hx.1 hz0
  have hc1 : c ≤ 1 := (min_le_left _ _).trans hx.2
  set κ := 1 - (1 - v) * c with hκ
  have hκ0 : 0 ≤ κ := by nlinarith
  have hκ1 : κ < 1 := by nlinarith [mul_pos h1v hc0]
  have hcontr : ∀ t, |(contaminate v 0 2)^[t] x₀ - z| ≤ κ ^ t * |x₀ - z| := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      rw [Function.iterate_succ_apply']
      have hlow := corruption_persists hv0 hv hx t
      have hy : (contaminate v 0 2)^[t] x₀ ∈ Icc (0 : ℝ) 1 :=
        iterate_contaminate_mem hvI (by simp) ⟨hx.1.le, hx.2⟩ 2 t
      set y := (contaminate v 0 2)^[t] x₀
      have hfac : contaminate v 0 2 y - z = (1 - (1 - v) * y) * (y - z) := by
        simp only [contaminate]; linear_combination -y * hzeq
      have hf0 : 0 ≤ 1 - (1 - v) * y := by nlinarith [hy.1, hy.2]
      have hfκ : 1 - (1 - v) * y ≤ κ := by
        have := mul_le_mul_of_nonneg_left hlow h1v.le
        linarith
      rw [hfac, abs_mul, abs_of_nonneg hf0, pow_succ, mul_comm (κ ^ t) κ, mul_assoc]
      exact mul_le_mul hfκ ih (abs_nonneg _) hκ0
  have hlim : Tendsto (fun t : ℕ => κ ^ t * |x₀ - z|) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hκ0 hκ1).mul_const |x₀ - z|
  exact tendsto_iff_norm_sub_tendsto_zero.2
    (squeeze_zero (fun _ => norm_nonneg _) hcontr hlim)

/-- P4, limit at and below the threshold. For `d = 2`, `s = 0` and `v ≥ 1/2`, corruption
dies out from every start value. -/
theorem corruption_tendsto_zero {v x₀ : ℝ} (hv : 1 / 2 ≤ v) (hv1 : v ≤ 1)
    (hx : x₀ ∈ Icc (0 : ℝ) 1) :
    Tendsto (fun t => (contaminate v 0 2)^[t] x₀) atTop (𝓝 0) := by
  have hvI : v ∈ Icc (0 : ℝ) 1 := ⟨by linarith, hv1⟩
  have hmem := fun t => iterate_contaminate_mem hvI (by simp : (0 : ℝ) ∈ Icc (0 : ℝ) 1) hx 2 t
  have hanti : Antitone fun t => (contaminate v 0 2)^[t] x₀ := by
    refine antitone_nat_of_succ_le fun t => ?_
    rw [Function.iterate_succ_apply']
    obtain ⟨hy0, hy1⟩ := hmem t
    set y := (contaminate v 0 2)^[t] x₀
    have : contaminate v 0 2 y - y = -(y * ((2 * v - 1) + y * (1 - v))) := by
      simp only [contaminate]; ring
    have h2 : 0 ≤ y * ((2 * v - 1) + y * (1 - v)) :=
      mul_nonneg hy0 (add_nonneg (by linarith) (mul_nonneg hy0 (by linarith)))
    linarith
  have hlim := tendsto_atTop_ciInf hanti ⟨0, by rintro _ ⟨t, rfl⟩; exact (hmem t).1⟩
  set L := ⨅ t, (contaminate v 0 2)^[t] x₀
  have hL : L ∈ Icc (0 : ℝ) 1 := isClosed_Icc.mem_of_tendsto hlim (Eventually.of_forall hmem)
  have hcont : Continuous (contaminate v 0 2) := by unfold contaminate; fun_prop
  have hfix : contaminate v 0 2 L = L :=
    isFixedPt_of_tendsto_iterate hlim hcont.continuousAt
  have hL0 : L = 0 := by
    by_contra hne
    have := (exists_pos_fixed_iff hvI).1 ⟨L, ⟨lt_of_le_of_ne hL.1 (Ne.symm hne), hL.2⟩, hfix⟩
    linarith
  rwa [hL0] at hlim

/-- P4 for general `d`, growth from low levels. With `s = 0`, a corrupted fraction in
`(0, (ρ - 1)/d]`, where `ρ = d (1 - v)`, does not shrink in one round. -/
lemma le_contaminate_of_le {v x : ℝ} {d : ℕ} (hd : 0 < d) (hv : v ≤ 1) (hx0 : 0 ≤ x)
    (hx1 : x ≤ 1) (hx : x ≤ (d * (1 - v) - 1) / d) : x ≤ contaminate v 0 d x := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hxd : 1 + d * x ≤ d * (1 - v) := by
    have := (le_div_iff₀ hd').1 hx
    linarith
  have hD : 0 < 1 + d * x := by positivity
  -- `(1 - x)^d (1 + d x) ≤ (1 - x)^d (1 + x)^d = (1 - x^2)^d ≤ 1`
  have hB : 1 + (d : ℝ) * x ≤ (1 + x) ^ d := one_add_mul_le_pow (by linarith) d
  have hp0 : 0 ≤ (1 - x) ^ d := pow_nonneg (by linarith) d
  have hle : (1 - x) ^ d * (1 + d * x) ≤ 1 := by
    calc (1 - x) ^ d * (1 + d * x) ≤ (1 - x) ^ d * (1 + x) ^ d :=
          mul_le_mul_of_nonneg_left hB hp0
      _ = ((1 - x) * (1 + x)) ^ d := (mul_pow _ _ _).symm
      _ ≤ 1 := pow_le_one₀ (mul_nonneg (by linarith) (by linarith)) (by nlinarith)
  have h1 : d * x ≤ (1 - (1 - x) ^ d) * (1 + d * x) := by linarith
  have h2 : x * (1 + d * x) ≤ (1 - v) * (1 - (1 - x) ^ d) * (1 + d * x) := by
    have h3 := mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 hv)
    have h4 := mul_le_mul_of_nonneg_left hxd hx0
    linarith
  have := le_of_mul_le_mul_right h2 hD
  simpa [contaminate] using this

/-- P4 for general `d ≥ 2`. With `s = 0`, a positive corrupted fraction can persist unchanged
if and only if `ρ = d (1 - v) > 1`, that is `v < 1 - 1/d`. -/
theorem exists_pos_fixed_iff_general {v : ℝ} {d : ℕ} (hd : 2 ≤ d) (hv : v ∈ Icc (0 : ℝ) 1) :
    (∃ x ∈ Ioc (0 : ℝ) 1, contaminate v 0 d x = x) ↔ 1 < d * (1 - v) := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast (by omega : 0 < d)
  constructor
  · rintro ⟨x, ⟨hx0, hx1⟩, hfix⟩
    -- strict Bernoulli inequality for `d ≥ 2`
    obtain ⟨k, rfl⟩ : ∃ k, d = k + 1 := ⟨d - 1, by omega⟩
    have hk : (1 : ℝ) ≤ k := by exact_mod_cast (by omega : 1 ≤ k)
    have hB : 1 + (k : ℝ) * (-x) ≤ (1 + -x) ^ k := one_add_mul_le_pow (by linarith) k
    have hstrict : 1 - (k + 1) * x < (1 - x) ^ (k + 1) := by
      have h1 := mul_le_mul_of_nonneg_left hB (sub_nonneg.2 hx1)
      have h2 : (1 - x) ^ (k + 1) = (1 - x) * (1 + -x) ^ k := by rw [pow_succ]; ring
      have h3 : 0 < k * (x * x) := by positivity
      rw [h2]
      linarith
    have hv1 : v < 1 := by
      rcases hv.2.lt_or_eq with h | rfl
      · exact h
      · simp [contaminate] at hfix
        linarith
    have h4 : x < (1 - v) * ((k + 1) * x) := by
      calc x = contaminate v 0 (k + 1) x := hfix.symm
        _ = (1 - v) * (1 - (1 - x) ^ (k + 1)) := by simp [contaminate]
        _ < (1 - v) * ((k + 1) * x) := mul_lt_mul_of_pos_left (by linarith) (by linarith)
    push_cast
    by_contra hcon
    push Not at hcon
    have := mul_le_mul_of_nonneg_right hcon hx0.le
    linarith
  · intro hρ
    have ha0 : 0 < (d * (1 - v) - 1) / d := div_pos (by linarith) hd'
    have ha1 : (d * (1 - v) - 1) / d ≤ 1 := by
      rw [div_le_one hd']
      nlinarith [hv.1]
    have hcont : Continuous fun x => x - contaminate v 0 d x := by
      unfold contaminate
      fun_prop
    have hlo : (d * (1 - v) - 1) / d - contaminate v 0 d ((d * (1 - v) - 1) / d) ≤ 0 :=
      sub_nonpos.2 (le_contaminate_of_le (by omega) hv.2 ha0.le ha1 le_rfl)
    have hhi : 0 ≤ 1 - contaminate v 0 d 1 :=
      sub_nonneg.2 (contaminate_mem hv (by simp) (by simp) d).2
    obtain ⟨x, hx, hx0⟩ := intermediate_value_Icc ha1 hcont.continuousOn ⟨hlo, hhi⟩
    exact ⟨x, ⟨ha0.trans_le hx.1, hx.2⟩, (sub_eq_zero.1 hx0).symm⟩

/-- P4 for general `d`, persistence. With `s = 0`, corruption that starts at `x_0 > 0` never
falls below `min x_0 ((ρ - 1)/d)`. This is a positive floor when `ρ = d (1 - v) > 1`. -/
theorem corruption_persists_general {v x₀ : ℝ} {d : ℕ} (hd : 0 < d) (hv : v ∈ Icc (0 : ℝ) 1)
    (hρ : 1 ≤ d * (1 - v)) (hx : x₀ ∈ Icc (0 : ℝ) 1) (t : ℕ) :
    min x₀ ((d * (1 - v) - 1) / d) ≤ (contaminate v 0 d)^[t] x₀ := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  set c := min x₀ ((d * (1 - v) - 1) / d)
  have hc0 : 0 ≤ c := le_min hx.1 (div_nonneg (by linarith) hd'.le)
  have hc1 : c ≤ 1 := (min_le_left _ _).trans hx.2
  induction t with
  | zero => exact min_le_left _ _
  | succ t ih =>
    rw [Function.iterate_succ_apply']
    have hy := (iterate_contaminate_mem hv (by simp : (0 : ℝ) ∈ Icc (0 : ℝ) 1) hx d t).2
    refine (le_contaminate_of_le hd hv.2 hc0 hc1 (min_le_right _ _)).trans ?_
    have hpow : (1 - (contaminate v 0 d)^[t] x₀) ^ d ≤ (1 - c) ^ d :=
      pow_le_pow_left₀ (by linarith) (by linarith) d
    exact mul_le_mul_of_nonneg_left (by linarith) (sub_nonneg.2 hv.2)

/-! ### P5: feedback between lookups and compactions -/

/-- P5, model check, first part. If the number of compactions since a fact was written is
Poisson with mean `μ`, the fact is still intact with probability `exp (-μ (1 - r))`. -/
theorem poisson_intact (r μ : ℝ) :
    HasSum (fun k : ℕ => Real.exp (-μ) * μ ^ k / k.factorial * r ^ k)
      (Real.exp (-(μ * (1 - r)))) := by
  have h := (NormedSpace.expSeries_div_hasSum_exp (μ * r)).mul_left (Real.exp (-μ))
  rw [← Real.exp_eq_exp_ℝ, ← Real.exp_add] at h
  have e1 : -μ + μ * r = -(μ * (1 - r)) := by ring
  rw [e1] at h
  refine h.congr_fun fun k => ?_
  rw [mul_pow]
  ring

/-- P5, model check, second part. If compactions arrive at rate `y` per step, each loses a share
`l`, and the time since the needed fact was written is exponential with rate `δ`, then the fact
is no longer intact with probability `y l / (δ + y l)`. This is the share used in
`compactRate`. -/
theorem lost_share_exp_lag {y l δ : ℝ} (hδ : 0 < δ) (hyl : 0 ≤ y * l) :
    ∫ t in Ioi (0 : ℝ), δ * Real.exp (-δ * t) * (1 - Real.exp (-(y * t * l))) =
      y * l / (δ + y * l) := by
  have hD : 0 < δ + y * l := by linarith
  have e : ∀ t : ℝ, δ * Real.exp (-δ * t) * (1 - Real.exp (-(y * t * l))) =
      δ * Real.exp (-δ * t) - δ * Real.exp (-(δ + y * l) * t) := by
    intro t
    have : Real.exp (-(δ + y * l) * t) = Real.exp (-δ * t) * Real.exp (-(y * t * l)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [this]; ring
  simp only [e]
  rw [MeasureTheory.integral_sub
      ((integrableOn_exp_mul_Ioi (by linarith : -δ < 0) 0).const_mul δ)
      ((integrableOn_exp_mul_Ioi (by linarith : -(δ + y * l) < 0) 0).const_mul δ),
    MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul,
    integral_exp_mul_Ioi (by linarith : -δ < 0), integral_exp_mul_Ioi (by linarith)]
  simp only [mul_zero, Real.exp_zero]
  field_simp
  ring

/-- Right side of the feedback equation. `y` is the number of compactions per step, `g` the
tokens written per step, `M` the lookup tokens per step if every needed fact were looked up,
`l = 1 - r` the loss per compaction, `δ` the rate of the exponential lag, and `B'` the free
budget per cycle. The share `y l / (δ + y l)` counts all facts that are no longer intact. If
corrupt facts are not looked up, `M` must be multiplied by `a / (a + x)`. -/
noncomputable def compactRate (g M l δ B' y : ℝ) : ℝ :=
  (g + M * (y * l / (δ + y * l))) / B'

/-- The lost share `y l / (δ + y l)` lies in `[0, 1]`. -/
lemma lostShare_mem {l δ y : ℝ} (hl : 0 ≤ l) (hδ : 0 < δ) (hy : 0 ≤ y) :
    y * l / (δ + y * l) ∈ Icc (0 : ℝ) 1 := by
  have h : 0 ≤ y * l := mul_nonneg hy hl
  exact ⟨by positivity, (div_le_one (by positivity)).2 (by linarith)⟩

/-- P5, bound. Every nonnegative solution of the feedback equation lies between `g/B'` (no
lookups) and `(g + M)/B'` (every needed fact is looked up). -/
theorem compactRate_bounds {g M l δ B' y : ℝ} (hM : 0 ≤ M) (hl : 0 ≤ l) (hδ : 0 < δ)
    (hB : 0 < B') (hy : 0 ≤ y) (hsol : y = compactRate g M l δ B' y) :
    g / B' ≤ y ∧ y ≤ (g + M) / B' := by
  obtain ⟨h0, h1⟩ := lostShare_mem hl hδ hy
  constructor
  · refine le_of_le_of_eq ?_ hsol.symm
    unfold compactRate
    gcongr
    nlinarith
  · refine hsol.le.trans ?_
    unfold compactRate
    gcongr
    nlinarith

/-- P5, amplification. Feedback multiplies the compaction rate by at most `(g + M)/g`
compared with the rate `g/B'` without lookups. -/
theorem compactRate_amplification {g M l δ B' y : ℝ} (hg : 0 < g) (hM : 0 ≤ M) (hl : 0 ≤ l)
    (hδ : 0 < δ) (hB : 0 < B') (hy : 0 ≤ y) (hsol : y = compactRate g M l δ B' y) :
    y ≤ (g + M) / g * (g / B') := by
  have := (compactRate_bounds hM hl hδ hB hy hsol).2
  rwa [div_mul_div_cancel₀ hg.ne']

/-- The feedback equation without fractions. -/
lemma compactRate_sol_iff {g M l δ B' y : ℝ} (hl : 0 ≤ l) (hδ : 0 < δ) (hB : 0 < B')
    (hy : 0 ≤ y) : y = compactRate g M l δ B' y ↔
      y * B' * (δ + y * l) - g * (δ + y * l) - M * (y * l) = 0 := by
  have hD : δ + y * l ≠ 0 := by positivity
  have e : g + M * (y * l / (δ + y * l)) = (g * (δ + y * l) + M * (y * l)) / (δ + y * l) := by
    field_simp
  rw [compactRate, eq_div_iff hB.ne', e, eq_div_iff hD, ← sub_eq_zero, sub_sub]

/-- Existence part of P5, by the intermediate value theorem. -/
lemma exists_compactRate {g M l δ B' : ℝ} (hg : 0 < g) (hM : 0 ≤ M) (hl : 0 ≤ l)
    (hδ : 0 < δ) (hB : 0 < B') : ∃ y : ℝ, 0 < y ∧ y = compactRate g M l δ B' y := by
  let F : ℝ → ℝ := fun y => y * B' * (δ + y * l) - g * (δ + y * l) - M * (y * l)
  have hb : (0 : ℝ) ≤ (g + M) / B' := by positivity
  have hcont : Continuous F := by fun_prop
  have h0 : F 0 ≤ 0 := by
    have : 0 < g * δ := mul_pos hg hδ
    simp only [F]
    linarith
  have h1 : 0 ≤ F ((g + M) / B') := by
    have e : F ((g + M) / B') = M * δ := by
      simp only [F]
      rw [div_mul_cancel₀ _ hB.ne']
      ring
    rw [e]
    positivity
  obtain ⟨y, hy, hy0⟩ := intermediate_value_Icc hb hcont.continuousOn ⟨h0, h1⟩
  have hsol : y = compactRate g M l δ B' y := (compactRate_sol_iff hl hδ hB hy.1).2 hy0
  exact ⟨y, lt_of_lt_of_le (div_pos hg hB) (compactRate_bounds hM hl hδ hB hy.1 hsol).1, hsol⟩

/-- At a positive solution the free budget equals the tokens written and looked up per
compaction. -/
lemma budget_eq_of_sol {g M l δ B' y : ℝ} (hl : 0 ≤ l) (hδ : 0 < δ) (hB : 0 < B')
    (hy : 0 < y) (hsol : y = compactRate g M l δ B' y) :
    B' = g / y + M * l / (δ + y * l) := by
  have hD : 0 < δ + y * l := by positivity
  have := (compactRate_sol_iff hl hδ hB hy.le).1 hsol
  rw [div_add_div _ _ hy.ne' hD.ne', eq_div_iff (by positivity)]
  linear_combination this

/-- P5, existence and uniqueness. With a positive budget `B'` there is exactly one positive
compaction rate consistent with the feedback. -/
theorem existsUnique_compactRate {g M l δ B' : ℝ} (hg : 0 < g) (hM : 0 ≤ M) (hl : 0 ≤ l)
    (hδ : 0 < δ) (hB : 0 < B') : ∃! y : ℝ, 0 < y ∧ y = compactRate g M l δ B' y := by
  -- two different solutions would need two different budgets
  have hlt : ∀ a b : ℝ, 0 < a → a < b → a = compactRate g M l δ B' a →
      b = compactRate g M l δ B' b → False := by
    intro a b ha hab hsa hsb
    have hb : 0 < b := ha.trans hab
    have ea := budget_eq_of_sol hl hδ hB ha hsa
    have eb := budget_eq_of_sol hl hδ hB hb hsb
    have h1 : g / b < g / a := div_lt_div_of_pos_left hg ha hab
    have h2 : M * l / (δ + b * l) ≤ M * l / (δ + a * l) := by gcongr
    linarith
  obtain ⟨y, hy, hsol⟩ := exists_compactRate hg hM hl hδ hB
  refine ⟨y, ⟨hy, hsol⟩, fun z ⟨hz, hzsol⟩ => ?_⟩
  rcases lt_trichotomy z y with h | h | h
  · exact (hlt z y hz h hzsol hsol).elim
  · exact h
  · exact (hlt y z hy h hsol hzsol).elim

/-- P5, no budget. If the summary, index and reloaded tokens fill the whole budget
(`B' ≤ 0`), no positive compaction rate is consistent with the feedback. -/
theorem no_compactRate_of_budget_nonpos {g M l δ B' : ℝ} (hg : 0 < g) (hM : 0 ≤ M)
    (hl : 0 ≤ l) (hδ : 0 < δ) (hB : B' ≤ 0) :
    ¬ ∃ y : ℝ, 0 < y ∧ y = compactRate g M l δ B' y := by
  rintro ⟨y, hy, hsol⟩
  have h0 := (lostShare_mem hl hδ hy.le).1
  have : compactRate g M l δ B' y ≤ 0 :=
    div_nonpos_of_nonneg_of_nonpos (by positivity) hB
  linarith

/-- P5, stall condition. The rate is below one compaction per step if and only if
`g + M l / (δ + l) < B'`. So a harness can stall although `B' > 0`: one step and its lookups
must also fit in the free budget. -/
theorem compactRate_lt_one_iff {g M l δ B' y : ℝ} (hg : 0 < g) (hM : 0 ≤ M) (hl : 0 ≤ l)
    (hδ : 0 < δ) (hB : 0 < B') (hy : 0 < y) (hsol : y = compactRate g M l δ B' y) :
    y < 1 ↔ g + M * l / (δ + l) < B' := by
  have hD : 0 < δ + y * l := by positivity
  have hD1 : 0 < δ + l := by positivity
  have ey := budget_eq_of_sol hl hδ hB hy hsol
  constructor
  · intro h
    have h1 : g < g / y := by rw [lt_div_iff₀ hy]; nlinarith
    have h2 : M * l / (δ + l) ≤ M * l / (δ + y * l) := by
      gcongr
      nlinarith
    linarith
  · intro h
    by_contra hcon
    push Not at hcon
    have h1 : g / y ≤ g := div_le_self hg.le hcon
    have h2 : M * l / (δ + y * l) ≤ M * l / (δ + l) := by
      gcongr
      nlinarith
    linarith

/-- P5, limit of the claim. Feedback alone can stall a harness. There is a setting with a positive
free budget where compaction is rarer than once per step without lookups (`g / B' < 1`), and
more than once per step when lookups are counted (`1 < y`). -/
theorem feedback_can_stall : ∃ g M l δ B' y : ℝ, 0 < g ∧ 0 < M ∧ 0 < l ∧ l < 1 ∧ 0 < δ ∧ 0 < B' ∧
    0 < y ∧ y = compactRate g M l δ B' y ∧ g / B' < 1 ∧ 1 < y := by
  refine ⟨1, 9, 1 / 2, 1, 11 / 4, 2, ?_⟩
  norm_num [compactRate]

end AgentMem
