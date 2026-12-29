import Mathlib

/-!
# Eviction from a summary of fixed capacity (spec ids V1 to V4)

The summary holds at most `C` facts. Each compaction adds `n j` new facts and then
keeps at most `C` of all facts present, chosen uniformly. Quantities are expected
counts, so they are real numbers.
-/

namespace AgentMem.Eviction

open Finset Filter

/-- Expected number of facts held after `K` compactions, when compaction `j` brings `n j` new facts. -/
noncomputable def held (C : ℝ) (n : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | K + 1 => min C (held C n K + n K)

/-- V1 (conservation). The number of facts held depends only on the total number of facts seen,
not on how many compactions there were or how the facts were spread over them. -/
theorem held_eq_min_total {C : ℝ} (hC : 0 ≤ C) {n : ℕ → ℝ} (hn : ∀ j, 0 ≤ n j) (K : ℕ) :
    held C n K = min C (∑ j ∈ range K, n j) := by
  induction K with
  | zero => simp [held, hC]
  | succ K ih =>
    rw [held, ih, sum_range_succ]
    have h := hn K
    rcases le_total C (∑ j ∈ range K, n j) with h1 | h1
    · rw [min_eq_left h1, min_eq_left (by linarith), min_eq_left (by linarith)]
    · rw [min_eq_right h1]

/-- V1, stated for two harnesses. Two compaction schedules that saw the same total number of
facts have the same mean recall, whatever the number of compactions `K₁` and `K₂`. -/
theorem mean_recall_schedule_free {C : ℝ} (hC : 0 ≤ C) {n m : ℕ → ℝ} (hn : ∀ j, 0 ≤ n j)
    (hm : ∀ j, 0 ≤ m j) {K₁ K₂ : ℕ} (hS : ∑ j ∈ range K₁, n j = ∑ j ∈ range K₂, m j) :
    held C n K₁ / (∑ j ∈ range K₁, n j) = held C m K₂ / (∑ j ∈ range K₂, m j) := by
  rw [held_eq_min_total hC hn, held_eq_min_total hC hm, hS]

/-- Chance that a given fact in a full summary survives one compaction that brings `x` new facts,
under uniform eviction: `C` slots for `C + x` candidates. -/
noncomputable def keep (C x : ℝ) : ℝ := C / (C + x)

/-- V2. The per-compaction retention rate `r` of the geometric model is set by the harness and the
workload: `r = 1 / (1 + x / C)`. It rises with the summary budget and falls with the inflow. -/
theorem keep_eq {C x : ℝ} (hC : 0 < C) (hx : 0 ≤ x) : keep C x = 1 / (1 + x / C) := by
  unfold keep; field_simp

/-- V2, budget side: a larger summary budget keeps each fact with higher probability. -/
theorem keep_mono_capacity {C C' x : ℝ} (hC : 0 < C) (hCC : C ≤ C') (hx : 0 ≤ x) :
    keep C x ≤ keep C' x := by
  unfold keep
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- Survival of one old fact while a volume `x` of new facts arrives in `c` equal compactions. -/
noncomputable def oldSurvival (C x : ℝ) (c : ℕ) : ℝ := keep C (x / c) ^ c

/-- V3 (cadence). For the same volume of new facts, an old fact survives `c + 1` compactions
with at most the probability that it survives `c`. This is the part of the forgetting claim that is true. -/
theorem oldSurvival_antitone {C x : ℝ} (hC : 0 < C) (hx : 0 ≤ x) {c : ℕ} (hc : 1 ≤ c) :
    oldSurvival C x (c + 1) ≤ oldSurvival C x c := by
  have hc0 : (0 : ℝ) < c := by exact_mod_cast hc
  set y := x / C with hy
  have hy0 : 0 ≤ y := div_nonneg hx hC.le
  have e : ∀ d : ℕ, 1 ≤ d → oldSurvival C x d = 1 / (1 + y / d) ^ d := by
    intro d hd
    have hd0 : (0 : ℝ) < d := by exact_mod_cast hd
    unfold oldSurvival
    rw [keep_eq hC (div_nonneg hx hd0.le), one_div_pow]
    congr 3
    rw [hy]; field_simp
  rw [e c hc, e (c + 1) (by omega)]
  apply one_div_le_one_div_of_le (by positivity)
  -- AM-GM: `c` copies of `1 + y / c` and one copy of `1`
  have key := Real.geom_mean_le_arith_mean2_weighted
    (w₁ := c / (c + 1)) (w₂ := 1 / (c + 1)) (p₁ := 1 + y / c) (p₂ := 1)
    (by positivity) (by positivity) (by positivity) zero_le_one (by field_simp)
  rw [Real.one_rpow, mul_one] at key
  have rhs : (c / (c + 1) * (1 + y / c) + 1 / (c + 1) * 1 : ℝ) = 1 + y / ((c + 1 : ℕ) : ℝ) := by
    push_cast; field_simp; ring
  rw [rhs] at key
  have base : (0 : ℝ) ≤ 1 + y / c := by positivity
  calc (1 + y / c) ^ c = ((1 + y / c) ^ ((c : ℝ) / (c + 1))) ^ (c + 1) := by
        rw [← Real.rpow_natCast (_ ^ _), ← Real.rpow_mul base]
        push_cast
        rw [div_mul_cancel₀ _ (by positivity), Real.rpow_natCast]
    _ ≤ (1 + y / ((c + 1 : ℕ) : ℝ)) ^ (c + 1) :=
        pow_le_pow_left₀ (by positivity) key _

/-- V4 (the effect of cadence is bounded). However often the harness compacts, an old fact survives
a volume `x` of new facts with probability at least `exp (-x / C)`. -/
theorem oldSurvival_ge_exp {C x : ℝ} (hC : 0 < C) (hx : 0 ≤ x) {c : ℕ} (hc : 1 ≤ c) :
    Real.exp (-(x / C)) ≤ oldSurvival C x c := by
  have hc0 : (0 : ℝ) < c := by exact_mod_cast hc
  unfold oldSurvival
  rw [keep_eq hC (div_nonneg hx hc0.le), one_div_pow, Real.exp_neg, ← one_div]
  apply one_div_le_one_div_of_le (by positivity)
  have h1 : 1 + x / c / C ≤ Real.exp (x / c / C) := by
    linarith [Real.add_one_le_exp (x / c / C)]
  calc (1 + x / c / C) ^ c ≤ Real.exp (x / c / C) ^ c := pow_le_pow_left₀ (by positivity) h1 _
    _ = Real.exp (x / C) := by
        rw [← Real.exp_natCast_mul]; congr 1; field_simp

end AgentMem.Eviction
