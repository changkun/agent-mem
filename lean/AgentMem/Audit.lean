import Mathlib
import AgentMem.Retention
import AgentMem.Capacity
import AgentMem.Horizon
import AgentMem.Policy
import AgentMem.Eviction
import AgentMem.Weak

/-!
# Audit

1. Links: theorems that join the files. They turn statements on facts, lookups and cycles into
   statements on the horizon of a run.
2. Counterexamples: spec sentences that are false as written.
3. Instances: each main theorem is applied to concrete numbers. This shows that its hypotheses
   can hold together, so the theorem is not vacuous.
4. Axioms: `#print axioms` for every main theorem, and a check over all declarations of the
   project that fails the build if any other axiom is used.
-/

open Filter Topology Finset

namespace AgentMem.Links

open AgentMem.Retention

/-! ## 1. Links -/

/-- Hazard of step `t` for a harness that compacts once every `c` steps, when each step needs one
fact. Before step `t` there were `t / c` compactions. The age of the needed fact is geometric
with parameter `ω`, cut to the ages `0, ..., t / c` that exist. -/
noncomputable def accessHazard (ω r a x q : ℝ) (c t : ℕ) : ℝ :=
  1 - cutMean (geomLag ω) (success r a x q) (t / c + 1)

/-- The floor `qt` is at most one, and it is one only without corruption and with perfect
lookup. -/
theorem qt_le_one_and_eq_iff {r a x q : ℝ} (hr1 : r < 1) (ha : 0 ≤ a) (hx : 0 ≤ x)
    (h : r + a + x = 1) (hq1 : q ≤ 1) : qt a x q ≤ 1 ∧ (qt a x q = 1 ↔ x = 0 ∧ q = 1) := by
  have hs : 0 < a + x := by linarith
  have h1 : q * a ≤ a := mul_le_of_le_one_left ha hq1
  refine ⟨by rw [qt, div_le_one hs]; linarith, ?_⟩
  rw [qt, div_eq_one_iff_eq hs.ne']
  constructor
  · intro he
    have hx0 : x = 0 := by linarith
    subst hx0
    have ha0 : a ≠ 0 := by linarith
    exact ⟨rfl, mul_right_cancel₀ ha0 (by linarith)⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-- The access hazard is a probability below one. -/
theorem accessHazard_mem {ω r a x q : ℝ} (hω0 : 0 < ω) (hω1 : ω < 1) (hr0 : 0 ≤ r)
    (ha : 0 ≤ a) (hx : 0 ≤ x) (h : r + a + x = 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (c t : ℕ) :
    0 ≤ accessHazard ω r a x q c t ∧ accessHazard ω r a x q c t < 1 := by
  have hw : ∀ k, 0 < geomLag ω k := fun k => by
    have : 0 < 1 - ω := by linarith
    unfold geomLag; positivity
  have hS0 : ∀ k, 0 ≤ success r a x q k := fun k => by
    obtain ⟨h1, h2, -⟩ := law_nonneg hr0 ha hx k
    exact add_nonneg h1 (mul_nonneg h2 hq0)
  have hzero : success r a x q 0 = 1 := by simp [success, law, start]
  have hS1 : ∀ k, success r a x q k ≤ 1 := fun k =>
    hzero ▸ success_antitone hr0 ha hx h hq1 (Nat.zero_le k)
  have hD : 0 < ∑ k ∈ range (t / c + 1), geomLag ω k :=
    Finset.sum_pos (fun k _ => hw k) ⟨0, by simp⟩
  unfold accessHazard cutMean
  constructor
  · rw [sub_nonneg, div_le_one hD]
    exact Finset.sum_le_sum fun k _ => mul_le_of_le_one_right (hw k).le (hS1 k)
  · refine sub_lt_self _ (div_pos (Finset.sum_pos' (fun k _ => mul_nonneg (hw k).le (hS0 k))
      ⟨0, by simp, ?_⟩) hD)
    rw [hzero, mul_one]
    exact hw 0

/-- R7 as a hazard. The access hazard tends to `(1 - qt) ω (1 - r) / (1 - ω r)`. -/
theorem accessHazard_tendsto {ω r a x : ℝ} (q : ℝ) (hω0 : 0 < ω) (hω1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r < 1) (h : r + a + x = 1) {c : ℕ} (hc : 0 < c) :
    Tendsto (accessHazard ω r a x q c) atTop
      (𝓝 ((1 - qt a x q) * (ω * (1 - r) / (1 - ω * r)))) := by
  have hlim := geomLag_success_cut_tendsto (ω := ω) q hω0.le hω1 hr0 hr1 h
  have hidx : Tendsto (fun t : ℕ => t / c + 1) atTop atTop :=
    (tendsto_add_atTop_nat 1).comp (Nat.tendsto_div_const_atTop hc.ne')
  have hne : 1 - ω * r ≠ 0 := by nlinarith
  have e : (1 - qt a x q) * (ω * (1 - r) / (1 - ω * r)) =
      1 - (qt a x q + (1 - qt a x q) * ((1 - ω) / (1 - ω * r))) := by
    field_simp
    ring
  rw [e]
  exact (hlim.comp hidx).const_sub 1

/-- C4 for the classes SUM (`q = 0`) and GREP, with geometric lag and a lookup rate that does not
change. Survival falls below every target if and only if the store leaks: some facts are
corrupted, or lookup is not perfect. So the finite horizon is a property of the harness. Lossy
summaries alone (`r < 1`) do not give it. -/
theorem finite_horizon_iff_store_leaks {ω r a x q : ℝ} (hω0 : 0 < ω) (hω1 : ω < 1)
    (hr0 : 0 ≤ r) (hr1 : r < 1) (ha : 0 ≤ a) (hx : 0 ≤ x) (h : r + a + x = 1) (hq0 : 0 ≤ q)
    (hq1 : q ≤ 1) {c : ℕ} (hc : 0 < c) :
    (∀ τ > 0, ∃ T, survival (accessHazard ω r a x q c) T < τ) ↔ ¬ (x = 0 ∧ q = 1) := by
  obtain ⟨hle, hiff⟩ := qt_le_one_and_eq_iff hr1 ha hx h hq1
  rw [← hiff]
  constructor
  · intro hfin hqt
    obtain ⟨T, hT⟩ := hfin 1 one_pos
    have hS : ∀ k, success r a x q k = 1 := fun k => by
      rw [success_eq q h hr1.ne, hqt]; ring
    have hz : ∀ t, accessHazard ω r a x q c t = 0 := fun t => by
      have hD : 0 < ∑ k ∈ range (t / c + 1), geomLag ω k :=
        Finset.sum_pos (fun k _ => by
          have : 0 < 1 - ω := by linarith
          unfold geomLag; positivity) ⟨0, by simp⟩
      simp only [accessHazard, cutMean, hS, mul_one]
      rw [div_self hD.ne', sub_self]
    simp [survival, hz] at hT
  · intro hqt
    have hpos : 0 < (1 - qt a x q) * (ω * (1 - r) / (1 - ω * r)) := by
      have h1 : 0 < 1 - qt a x q := sub_pos.2 (lt_of_le_of_ne hle hqt)
      have h2 : 0 < 1 - r := by linarith
      have h3 : 0 < 1 - ω * r := by nlinarith
      positivity
    exact finite_horizon_of_tendsto_pos
      (fun t => (accessHazard_mem hω0 hω1 hr0 ha hx h hq0 hq1 c t).1)
      (fun t => (accessHazard_mem hω0 hω1 hr0 ha hx h hq0 hq1 c t).2) hpos
      (accessHazard_tendsto q hω0 hω1 hr0 hr1 h hc)

/-- Survival of a run of `N` cycles. Cycle `j` has `L j` steps with hazard `h0 + β t` at position
`t`, and ends with a compaction that fails the run with probability `ℓ`. -/
noncomputable def cycleSurvival (h0 β ℓ : ℝ) (L : ℕ → ℕ) (N : ℕ) : ℝ :=
  ∏ j ∈ range N, ((1 - ℓ) * survival (fun t => h0 + β * t) (L j))

/-- P1 as a statement on survival. For every choice of cycle lengths, equal or not, survival is
at most `exp (-T (h0 - β/2 + sqrt (2 β ℓ)))`, where `T` is the total number of steps. -/
theorem cycleSurvival_le {h0 β ℓ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) (hℓ1 : ℓ ≤ 1) (L : ℕ → ℕ)
    (N : ℕ) (hL : ∀ j < N, 0 < L j) (h1 : ∀ j < N, ∀ t < L j, h0 + β * (t : ℝ) ≤ 1) :
    cycleSurvival h0 β ℓ L N ≤
      Real.exp (-(((∑ j ∈ range N, L j : ℕ) : ℝ) * (h0 - β / 2 + √(2 * β * ℓ)))) := by
  have hcyc : ∀ j ∈ range N, (1 - ℓ) * survival (fun t => h0 + β * t) (L j) ≤
      Real.exp (-((L j : ℝ) * (h0 - β / 2 + √(2 * β * ℓ)))) := by
    intro j hj
    have hj' := mem_range.1 hj
    have hLj : (0 : ℝ) < L j := by exact_mod_cast hL j hj'
    have hs := survival_le_exp_neg_sum (h := fun t => h0 + β * t) (h1 j hj')
    have hs0 := survival_nonneg (h := fun t => h0 + β * t) (h1 j hj')
    have hav := cycle_average h0 β ℓ (hL j hj')
    rw [div_eq_iff hLj.ne'] at hav
    have hge := mul_le_mul_of_nonneg_right (meanHazard_ge (h0 - β / 2) hβ hℓ hLj) hLj.le
    calc (1 - ℓ) * survival (fun t => h0 + β * t) (L j)
        ≤ Real.exp (-ℓ) * Real.exp (-∑ t ∈ range (L j), (h0 + β * t)) :=
          mul_le_mul (Real.one_sub_le_exp_neg ℓ) hs hs0 (Real.exp_pos _).le
      _ = Real.exp (-(∑ t ∈ range (L j), (h0 + β * t) + ℓ)) := by
          rw [← Real.exp_add]; congr 1; ring
      _ ≤ _ := Real.exp_le_exp.2 (by linarith)
  refine (Finset.prod_le_prod₀ (fun j hj => mul_nonneg (by linarith)
    (survival_nonneg (h1 j (mem_range.1 hj)))) hcyc).trans ?_
  rw [← Real.exp_sum, sum_neg_distrib, ← sum_mul]
  push_cast
  exact le_rfl

/-- P1 as a horizon. The run has `N` complete cycles of lengths `L j` and then `M` steps that are
not yet compacted. If it survives with probability at least `τ`, its length is at most
`(ln(1/τ) + ℓ) / (h0 - β/2 + sqrt (2 β ℓ))`, for every compaction schedule fixed in advance. In
this model no trigger rule passes this limit. One has to change `h0`, `β` or `ℓ`. -/
theorem horizon_le_any_schedule {h0 β ℓ τ : ℝ} (hβ : 0 < β) (hℓ : 0 < ℓ) (hℓ1 : ℓ ≤ 1)
    (hrate : 0 < h0 - β / 2 + √(2 * β * ℓ)) (hτ : 0 < τ) (L : ℕ → ℕ) (N M : ℕ)
    (hL : ∀ j < N, 0 < L j) (h1 : ∀ j < N, ∀ t < L j, h0 + β * (t : ℝ) ≤ 1)
    (hM : ∀ t < M, h0 + β * (t : ℝ) ≤ 1)
    (hP : τ ≤ cycleSurvival h0 β ℓ L N * survival (fun t => h0 + β * t) M) :
    ((∑ j ∈ range N, L j + M : ℕ) : ℝ) ≤
      (Real.log (1 / τ) + ℓ) / (h0 - β / 2 + √(2 * β * ℓ)) := by
  set ρ := h0 - β / 2 + √(2 * β * ℓ) with hρ
  have hlast : survival (fun t => h0 + β * t) M ≤ Real.exp (ℓ - M * ρ) := by
    refine (survival_le_exp_neg_sum (h := fun t => h0 + β * t) hM).trans (Real.exp_le_exp.2 ?_)
    rcases Nat.eq_zero_or_pos M with rfl | hMpos
    · simpa using hℓ.le
    · have hMr : (0 : ℝ) < M := by exact_mod_cast hMpos
      have hav := cycle_average h0 β ℓ hMpos
      rw [div_eq_iff hMr.ne'] at hav
      have hge := mul_le_mul_of_nonneg_right (meanHazard_ge (h0 - β / 2) hβ hℓ hMr) hMr.le
      rw [← hρ] at hge
      linarith
  have hprod := hP.trans (mul_le_mul (cycleSurvival_le hβ hℓ hℓ1 L N hL h1) hlast
    (survival_nonneg (h := fun t => h0 + β * t) hM) (Real.exp_pos _).le)
  rw [← hρ, ← Real.exp_add] at hprod
  have := (Real.log_le_iff_le_exp hτ).2 hprod
  rw [le_div_iff₀ hrate, one_div, Real.log_inv]
  push_cast at this ⊢
  linarith

/-- Table row HIER. If hops can fail, the hazard of one tree lookup, `1 - n^(-γ)`, tends to one as
the store grows. The spec lists `n^(-γ)` as the hazard, but that is the success. -/
theorem tree_hazard_tendsto_one {b p : ℝ} (hb : 1 < b) (hp : 0 < p) (hp1 : p < 1) :
    Tendsto (fun n : ℝ => 1 - n ^ (-Capacity.treeExponent b p)) atTop (𝓝 1) := by
  simpa using (Capacity.tree_success_tendsto_zero hb hp hp1).const_sub 1

/-- Table row HIER over a run. If only a share `u` of steps needs a tree lookup, the hazard
`u (1 - n^(-γ))` tends to `u`, so the horizon is finite for every target. -/
theorem tree_partial_finite_horizon {b p u : ℝ} (hb : 1 < b) (hp : 0 < p) (hp1 : p < 1)
    (hu0 : 0 < u) (hu1 : u ≤ 1) : ∀ τ > 0, ∃ T,
      survival (fun t => u * (1 - ((t : ℝ) + 1) ^ (-Capacity.treeExponent b p))) T < τ := by
  have hγ := (Capacity.treeExponent_nonneg hb hp hp1.le).1
  have hpos : ∀ t : ℕ, 0 < ((t : ℝ) + 1) ^ (-Capacity.treeExponent b p) := fun t => by positivity
  have hle : ∀ t : ℕ, ((t : ℝ) + 1) ^ (-Capacity.treeExponent b p) ≤ 1 := fun t =>
    Real.rpow_le_one_of_one_le_of_nonpos (by linarith [t.cast_nonneg (α := ℝ)]) (by linarith)
  refine finite_horizon_of_tendsto_pos (c := u) (fun t => ?_) (fun t => ?_) hu0 ?_
  · exact mul_nonneg hu0.le (by linarith [hle t])
  · nlinarith [hpos t, hle t]
  · have h1 : Tendsto (fun t : ℕ => (t : ℝ) + 1) atTop atTop :=
      tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    simpa using ((tree_hazard_tendsto_one hb hp hp1).comp h1).const_mul u

/-! ## 2. Counterexamples to spec sentences as written -/

/-- P2 as written says that for `L > L*` more frequent compaction lowers the hazard. This is false
without a limit on how much more frequent: here `L* = 1`, `L = 2`, and cycles of length `1/4` have
a higher hazard. -/
theorem p2_literal_false : ∃ β ℓ L₁ L₂ : ℝ, 0 < β ∧ 0 < ℓ ∧ 0 < L₁ ∧ L₁ < L₂ ∧
    optCycle β ℓ < L₂ ∧ meanHazard 0 β ℓ L₂ < meanHazard 0 β ℓ L₁ := by
  refine ⟨2, 1, 1 / 4, 2, by norm_num, by norm_num, by norm_num, by norm_num, ?_, ?_⟩
  · norm_num [optCycle]
  · norm_num [meanHazard]

/-- K2 as written fails if the first cycle has the full budget `B` and not `B'`. -/
theorem k2_first_cycle_false : ∃ B B' e g : ℝ, 0 < e ∧ 0 < g ∧ 0 < B' ∧ B' < B ∧ ∃ J : ℕ,
    (B' + e / 2) ^ 2 / (2 * e * g) < ∑ j ∈ range J, Capacity.flatStepsFull B B' e g j := by
  refine ⟨2, 1, 1, 1, by norm_num, by norm_num, by norm_num, by norm_num, 1, ?_⟩
  norm_num [Capacity.flatStepsFull]

/-- R2 needs `r ≠ 1`. At `r = 1` the success is one at every age, but the formula `q a / (a + x)`
reads `0 / 0`, which Lean sets to zero. -/
theorem r2_fails_at_one (k : ℕ) : success 1 0 0 0 k = 1 ∧ qt 0 0 0 = 0 :=
  ⟨success_of_r_eq_one 0 le_rfl le_rfl (by norm_num) k, by simp [qt]⟩

/-- R5 does not say that the curve is not geometric. With equal survival rates the inequality is
an equality. -/
theorem r5_equality_for_equal_rates (r : ℝ) (k : ℕ) :
    mixSurvival (fun _ : Fin 2 => 1 / 2) (fun _ => r) (k + 1) ^ 2 =
      mixSurvival (fun _ : Fin 2 => 1 / 2) (fun _ => r) k *
        mixSurvival (fun _ : Fin 2 => 1 / 2) (fun _ => r) (k + 2) := by
  simp only [mixSurvival, Fin.sum_univ_two]
  ring

/-- Table rows SUM and GREP. `ln(1/τ) / h_inf` is not an upper bound on the horizon when the
hazard rises to its plateau. Here the plateau is `1/2`, the hazard of step 0 is zero, and two
steps succeed with probability `1/2`, but `ln 2 / (1/2) < 2`. -/
theorem plateau_formula_not_upper_bound : ∃ (h : ℕ → ℝ) (c τ : ℝ) (T : ℕ), Monotone h ∧
    (∀ t, 0 ≤ h t ∧ h t < 1) ∧ Tendsto h atTop (𝓝 c) ∧ 0 < c ∧ 0 < τ ∧ τ < 1 ∧
    τ ≤ survival h T ∧ Real.log (1 / τ) / c < T := by
  refine ⟨fun t => if t = 0 then 0 else 1 / 2, 1 / 2, 1 / 2, 2, ?_, fun t => ?_, ?_, by norm_num,
    by norm_num, by norm_num, ?_, ?_⟩
  · refine monotone_nat_of_le_succ fun t => ?_
    by_cases ht : t = 0 <;> simp [ht]
  · by_cases ht : t = 0 <;> norm_num [ht]
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    simp [ht.ne']
  · norm_num [survival, prod_range_succ]
  · have := Real.log_two_lt_d9
    norm_num
    linarith

/-- C4 depends on the target. With the H5 hazard survival is at least `1/2` at every length, but
it is below `0.65` after three steps. -/
theorem c4_depends_on_target :
    (∀ T, 1 / 2 ≤ survival (fun t => 1 / ((t : ℝ) + 2) ^ 2) T) ∧
      survival (fun t => 1 / ((t : ℝ) + 2) ^ 2) 3 < 0.65 :=
  ⟨half_le_survival_inv_sq, by rw [survival_inv_sq]; norm_num⟩

end AgentMem.Links

/-! ## 3. Instances

Each example applies a theorem to concrete numbers, so its hypotheses can be met together. -/

section Instances

open AgentMem AgentMem.Retention AgentMem.Capacity

-- R1, R2, R3, R4
example := alpha_eq (r := 1 / 2) (1 / 4) (1 / 4) (by norm_num) 3
example := chi_eq (r := 1 / 2) (1 / 4) (1 / 4) (by norm_num) 3
example := success_eq (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (1 / 2) (by norm_num) (by norm_num) 3
example := success_antitone (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (q := 1 / 2) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)
example := success_strictAnti (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (q := 1 / 2) (by norm_num)
  (by norm_num) (by norm_num)
example := success_tendsto (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (1 / 2) (by norm_num)
  (by norm_num) (by norm_num)
example := success_no_store_tendsto (r := 1 / 2) (1 / 4) (1 / 4) (by norm_num) (by norm_num)
example := success_perfect_store (r := 1 / 2) (a := 1 / 2) (by norm_num) 3
example := success_eq_one_iff (r := 1 / 2) (a := 1 / 2) (x := 0) (q := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)
example := success_antitone_of_lookup_antitone (r := 1 / 2) (a := 1 / 4) (x := 1 / 4)
  (q := fun _ => 1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num) antitone_const
  (fun _ => by norm_num)

-- R5, R6
example := mixSurvival_logConvex_strict (w := ![1 / 2, 1 / 2]) (r := ![1 / 2, 1])
  (by intro i; fin_cases i <;> norm_num) (by intro i; fin_cases i <;> norm_num) (i := 0) (j := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 3
example := mixSurvival_ratio_monotone (w := ![1 / 2, 1 / 2]) (r := ![1 / 2, 1])
  (by intro i; fin_cases i <;> norm_num) (by intro i; fin_cases i <;> norm_num)
  (mixSurvival_pos (by intro i; fin_cases i <;> norm_num) (by intro i; fin_cases i <;> norm_num)
    ⟨0, by norm_num, by norm_num⟩)
example : (1 : ℝ) / 2 ≤ mixSurvival ![1 / 2, 1 / 2] ![1 / 2, 1] 3 := by
  simpa using mixSurvival_ge_weight (w := ![1 / 2, 1 / 2]) (r := ![1 / 2, 1])
    (by intro i; fin_cases i <;> norm_num) (by intro i; fin_cases i <;> norm_num) (i := 1) rfl 3
example := success_logConvex_strict (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (q := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num [qt]) (by norm_num [qt]) 3

-- R7
example := geomLag_survival_tsum (ω := 1 / 2) (r := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)
example := geomLag_cut_strictAnti (ω := 1 / 2) (r := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)
example := geomLag_success_cut_tendsto (ω := 1 / 2) (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
example := uniformLag_success_tendsto (r := 1 / 2) (a := 1 / 4) (x := 1 / 4) (1 / 2) (by norm_num)
  (by norm_num) (by norm_num)

-- K2, K3, K4, K5
example := flat_horizon_le (e := 1) (g := 1) (by norm_num) (by norm_num) 10 5
example := flat_horizon_sharp (e := 1) (g := 1) (B' := 10) (by norm_num) (by norm_num) (by norm_num)
example := flat_horizon_full_le (e := 1) (g := 1) (by norm_num) (by norm_num) 12 10 5
example := reachable_card_le (n := 4) (J := 2) (m := 1) (fun i => ⟨i % 2, by omega⟩)
  (fun l => {⟨l, by omega⟩}) (fun _ => by simp)
example := reachable_random_le (n := 4) (J := 2) (m := 1) (fun _ _ => 1 / 2) (fun _ _ => 1 / 4)
  (fun _ _ => by norm_num) (fun _ _ => by norm_num) (fun _ => by norm_num)
example := reachable_weight_le (n := 4) (J := 2) (m := 1) (fun i => ⟨i % 2, by omega⟩)
  (fun l => {⟨l, by omega⟩}) (fun _ => by simp) (fun _ => 1 / 4) (c := 1 / 4) (by norm_num)
  (fun _ => le_rfl)
example := recent_index_reach (ω := 1 / 2) (by norm_num) (by norm_num) (J := 2) (m := 1)
  (by norm_num) (by norm_num) 10 (by norm_num)
example := tree_capacity (n := 4) (b := 4) (d := 1) (fun f => f 0) (fun i => ⟨fun _ => i, rfl⟩)
example := tree_success_eq (b := 4) (p := 1 / 2) (n := 16) (by norm_num) (by norm_num) (by norm_num)
example := tree_success_clog (b := 4) (n := 10) (p := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)
example := tree_run_faster_than_geometric (b := 4) (p := 1 / 2) (c := 1 / 10) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)
example (n : ℕ) (t : Fin n) := match_card_eq_one (key := (id : Fin n → Fin n))
  Function.injective_id t

-- H1 to H4
example := one_sub_sum_le_survival (h := fun _ => 1 / 10) (T := 3) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num)
example := survival_pos_limit_iff_summable (h := fun _ => 1 / 10) (fun _ => by norm_num)
  (fun _ => by norm_num)
example := finite_horizon_of_tendsto_pos (h := fun _ => 1 / 10) (c := 1 / 10) (fun _ => by norm_num)
  (fun _ => by norm_num) (by norm_num) tendsto_const_nhds
example := horizon_le_of_hazard_ge (h := fun _ => 1 / 10) (T := 3) (c := 1 / 10) (τ := 1 / 2)
  (by norm_num) (by norm_num) (fun _ _ => le_rfl) (fun _ _ => by norm_num)
  (by norm_num [survival, prod_range_succ])
example := horizon_sq_le_of_linear_hazard (h := fun t => 1 / 10 * t) (T := 3) (c := 1 / 10)
  (τ := 1 / 2) (by norm_num) (by norm_num) (fun _ _ => le_rfl)
  (fun t ht => by interval_cases t <;> norm_num) (by norm_num [survival, prod_range_succ])

-- H6, H7
example := retrySuccess_le (q := 1 / 2) (s := 1 / 10) (by norm_num) (by norm_num) (by norm_num) 3
example := retrySuccess_tendsto (q := 1 / 2) (s := 1 / 10) (by norm_num) (by norm_num)
example := horizon_le_of_silent_error (q := 1 / 2) (s := 1 / 10) (τ := 1 / 4) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (fun _ => 1) (T := 2)
  (by norm_num [survival, prod_range_succ, retrySuccess])
example := exists_log_retries (f := 1 / 2) (by norm_num) (by norm_num)
example := total_retries_ge (f := 1 / 2) (τ := 1 / 4) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (m := fun _ => 1) (T := 2) (by norm_num)
  (by norm_num [survival, prod_range_succ])
example := horizon_le_of_bounded_retries (f := 1 / 2) (τ := 1 / 4) (by norm_num) (by norm_num)
  (by norm_num) (M := 1) (m := fun _ => 1) (T := 2) (fun _ _ => le_rfl)
  (by norm_num [survival, prod_range_succ])
example := horizon_le_of_shared_fault (c := 1 / 10) (f := 1 / 2) (τ := 1 / 10) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (fun _ => 1) (T := 2)
  (by norm_num [survival, prod_range_succ])

-- P1, P2
example := meanHazard_eq_iff 0 (β := 2) (ℓ := 1) (L := 1) (by norm_num) (by norm_num) (by norm_num)
example := meanHazard_lt_of_optCycle_le 0 (β := 2) (ℓ := 1) (L₁ := 1) (L₂ := 2) (by norm_num)
  (by norm_num) (by norm_num [optCycle]) (by norm_num)
example := meanHazard_gt_of_le_optCycle 0 (β := 2) (ℓ := 1) (L₁ := 1 / 2) (L₂ := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num [optCycle])
example := meanHazard_lt_iff 0 (β := 2) (ℓ := 1) (L₁ := 1) (L₂ := 2) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)

-- P3, P4
example := iterate_contaminate_le_max (v := 3 / 4) (s := 1 / 10) (x₀ := 0) (d := 2)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) 5
example := contamination_le_geometric (v := 3 / 4) (s := 1 / 10) (d := 2) (x := fun _ => 0)
  (by norm_num) (by norm_num) (by norm_num) (fun _ => by norm_num) 5
example := corruption_persists (v := 1 / 4) (x₀ := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) 5
example := corruption_persists_general (v := 1 / 2) (x₀ := 1 / 2) (d := 3) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 5
example := corruption_tendsto_fix (v := 1 / 4) (x₀ := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num)
example := corruption_tendsto_zero (v := 3 / 4) (x₀ := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num)
example := exists_pos_fixed_iff_general (v := 1 / 2) (d := 3) (by norm_num) (by norm_num)

-- P5, with the exact solution `y = 1/2` for `g = 1`, `M = 3`, `l = 1/2`, `δ = 1/4`, `B' = 5`
example := existsUnique_compactRate (g := 1) (M := 3) (l := 1 / 2) (δ := 1 / 4) (B' := 5)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
example := no_compactRate_of_budget_nonpos (g := 1) (M := 3) (l := 1 / 2) (δ := 1 / 4) (B' := -1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
example := lost_share_exp_lag (y := 1 / 2) (l := 1 / 2) (δ := 1 / 4) (by norm_num) (by norm_num)
example := compactRate_bounds (g := 1) (M := 3) (l := 1 / 2) (δ := 1 / 4) (B' := 5) (y := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num [compactRate])
example := (compactRate_lt_one_iff (g := 1) (M := 3) (l := 1 / 2) (δ := 1 / 4) (B' := 5)
  (y := 1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num [compactRate])).1 (by norm_num)

-- Links
example := AgentMem.Links.finite_horizon_iff_store_leaks (ω := 1 / 2) (r := 1 / 2) (a := 1 / 4)
  (x := 1 / 4) (q := 1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (c := 10) (by norm_num)
example := AgentMem.Links.horizon_le_any_schedule (h0 := 1 / 10) (β := 1 / 50) (ℓ := 1 / 100)
  (τ := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  (add_pos_of_pos_of_nonneg (by norm_num) (Real.sqrt_nonneg _)) (by norm_num) (fun _ => 1) 2 1
  (fun _ _ => by norm_num) (fun _ _ t ht => by interval_cases t; norm_num)
  (fun t ht => by interval_cases t; norm_num)
  (by norm_num [AgentMem.Links.cycleSurvival, survival, prod_range_succ])
example := AgentMem.Links.tree_partial_finite_horizon (b := 4) (p := 1 / 2) (u := 1 / 10)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Instances

/-! ## 4. Axioms

The only axioms allowed are the three standard ones of Lean and Mathlib: `propext`,
`Classical.choice` and `Quot.sound`. -/

-- Retention.lean
#print axioms AgentMem.Retention.phi_eq
#print axioms AgentMem.Retention.alpha_eq
#print axioms AgentMem.Retention.chi_eq
#print axioms AgentMem.Retention.law_total
#print axioms AgentMem.Retention.law_nonneg
#print axioms AgentMem.Retention.transition_pow_row
#print axioms AgentMem.Retention.success_eq
#print axioms AgentMem.Retention.success_of_r_eq_one
#print axioms AgentMem.Retention.success_succ
#print axioms AgentMem.Retention.success_antitone
#print axioms AgentMem.Retention.success_strictAnti
#print axioms AgentMem.Retention.success_tendsto
#print axioms AgentMem.Retention.success_antitone_of_lookup_antitone
#print axioms AgentMem.Retention.success_tendsto_of_lookup_tendsto
#print axioms AgentMem.Retention.success_no_store
#print axioms AgentMem.Retention.success_no_store_tendsto
#print axioms AgentMem.Retention.success_perfect_store
#print axioms AgentMem.Retention.success_eq_one_iff
#print axioms AgentMem.Retention.mixSurvival_logConvex
#print axioms AgentMem.Retention.mixSurvival_pos
#print axioms AgentMem.Retention.mixSurvival_ratio_monotone
#print axioms AgentMem.Retention.mixSurvival_gap
#print axioms AgentMem.Retention.mixSurvival_logConvex_strict
#print axioms AgentMem.Retention.mixSurvival_ge_permanent
#print axioms AgentMem.Retention.mixSurvival_ge_weight
#print axioms AgentMem.Retention.mixSurvival_tendsto
#print axioms AgentMem.Retention.success_logConvex_strict
#print axioms AgentMem.Retention.geomLag_hasSum
#print axioms AgentMem.Retention.geomLag_survival_hasSum
#print axioms AgentMem.Retention.geomLag_survival_tsum
#print axioms AgentMem.Retention.geomLag_survival_pos
#print axioms AgentMem.Retention.geomLag_hazard
#print axioms AgentMem.Retention.geomLag_hazard_eq_zero_iff
#print axioms AgentMem.Retention.geomLag_success_hasSum
#print axioms AgentMem.Retention.cutMean_antitone
#print axioms AgentMem.Retention.cutMean_strictAnti
#print axioms AgentMem.Retention.geomLag_cut_tendsto
#print axioms AgentMem.Retention.geomLag_success_cut_tendsto
#print axioms AgentMem.Retention.geomLag_cut_strictAnti
#print axioms AgentMem.Retention.uniformMean_tendsto
#print axioms AgentMem.Retention.uniformLag_survival_tendsto
#print axioms AgentMem.Retention.uniformLag_success_tendsto
#print axioms AgentMem.Retention.qt_pos_iff

-- Capacity.lean
#print axioms AgentMem.Capacity.recovered_ncard_le
#print axioms AgentMem.Capacity.recovered_card_le
#print axioms AgentMem.Capacity.recovered_random_le
#print axioms AgentMem.Capacity.flat_budget_le
#print axioms AgentMem.Capacity.flat_horizon_le
#print axioms AgentMem.Capacity.flat_horizon_floor_le
#print axioms AgentMem.Capacity.flat_horizon_sharp
#print axioms AgentMem.Capacity.flat_horizon_full_le
#print axioms AgentMem.Capacity.reachable_card_le
#print axioms AgentMem.Capacity.reachable_prob_le
#print axioms AgentMem.Capacity.reachable_random_le
#print axioms AgentMem.Capacity.reachable_weight_le
#print axioms AgentMem.Capacity.exists_index_first
#print axioms AgentMem.Capacity.reachable_card_sharp
#print axioms AgentMem.Capacity.recent_index_reach
#print axioms AgentMem.Capacity.tree_capacity
#print axioms AgentMem.Capacity.tree_capacity_of_injective
#print axioms AgentMem.Capacity.tree_paths_exist
#print axioms AgentMem.Capacity.tree_success_eq
#print axioms AgentMem.Capacity.treeExponent_nonneg
#print axioms AgentMem.Capacity.tree_success_clog
#print axioms AgentMem.Capacity.tree_beats_exponential
#print axioms AgentMem.Capacity.tree_success_tendsto_zero
#print axioms AgentMem.Capacity.tree_run_success
#print axioms AgentMem.Capacity.tree_run_faster_than_geometric
#print axioms AgentMem.Capacity.matchSet_eq_singleton
#print axioms AgentMem.Capacity.match_card_eq_one
#print axioms AgentMem.Capacity.injective_iff_matchSet
#print axioms AgentMem.Capacity.key_space_ge
#print axioms AgentMem.Capacity.exists_key_many_matches

-- Horizon.lean
#print axioms AgentMem.one_sub_sum_le_survival
#print axioms AgentMem.survival_le_exp_neg_sum
#print axioms AgentMem.survival_pos_limit_iff_summable
#print axioms AgentMem.finite_horizon_iff_not_summable
#print axioms AgentMem.finite_horizon_of_tendsto_pos
#print axioms AgentMem.horizon_le_of_hazard_ge
#print axioms AgentMem.survival_le_of_linear_hazard
#print axioms AgentMem.horizon_sq_le_of_linear_hazard
#print axioms AgentMem.linear_hazard_not_global
#print axioms AgentMem.survival_inv_sq
#print axioms AgentMem.half_le_survival_inv_sq
#print axioms AgentMem.retrySuccess_step
#print axioms AgentMem.retry_outcomes_total
#print axioms AgentMem.retrySilent_monotone
#print axioms AgentMem.retrySuccess_eq
#print axioms AgentMem.retrySuccess_le
#print axioms AgentMem.retrySuccess_tendsto
#print axioms AgentMem.horizon_le_of_silent_error
#print axioms AgentMem.exists_log_retries
#print axioms AgentMem.total_log_retries_le
#print axioms AgentMem.total_retries_ge
#print axioms AgentMem.horizon_le_of_bounded_retries
#print axioms AgentMem.horizon_le_of_shared_fault

-- Policy.lean
#print axioms AgentMem.cycle_average
#print axioms AgentMem.meanHazard_ge
#print axioms AgentMem.meanHazard_eq_iff
#print axioms AgentMem.meanHazard_lt_iff
#print axioms AgentMem.meanHazard_lt_of_optCycle_le
#print axioms AgentMem.meanHazard_gt_of_le_optCycle
#print axioms AgentMem.contaminate_le_linear
#print axioms AgentMem.contamination_le_max
#print axioms AgentMem.contamination_le_geometric
#print axioms AgentMem.iterate_contaminate_le_max
#print axioms AgentMem.contaminate_fixed_iff
#print axioms AgentMem.exists_pos_fixed_iff
#print axioms AgentMem.corruption_persists
#print axioms AgentMem.corruption_tendsto_fix
#print axioms AgentMem.corruption_tendsto_zero
#print axioms AgentMem.exists_pos_fixed_iff_general
#print axioms AgentMem.corruption_persists_general
#print axioms AgentMem.poisson_intact
#print axioms AgentMem.lost_share_exp_lag
#print axioms AgentMem.compactRate_bounds
#print axioms AgentMem.compactRate_amplification
#print axioms AgentMem.existsUnique_compactRate
#print axioms AgentMem.no_compactRate_of_budget_nonpos
#print axioms AgentMem.compactRate_lt_one_iff
#print axioms AgentMem.feedback_can_stall

-- Links and counterexamples in this file
#print axioms AgentMem.Links.qt_le_one_and_eq_iff
#print axioms AgentMem.Links.accessHazard_mem
#print axioms AgentMem.Links.accessHazard_tendsto
#print axioms AgentMem.Links.finite_horizon_iff_store_leaks
#print axioms AgentMem.Links.cycleSurvival_le
#print axioms AgentMem.Links.horizon_le_any_schedule
#print axioms AgentMem.Links.tree_hazard_tendsto_one
#print axioms AgentMem.Links.tree_partial_finite_horizon
#print axioms AgentMem.Links.p2_literal_false
#print axioms AgentMem.Links.k2_first_cycle_false
#print axioms AgentMem.Links.r2_fails_at_one
#print axioms AgentMem.Links.r5_equality_for_equal_rates
#print axioms AgentMem.Links.plateau_formula_not_upper_bound
#print axioms AgentMem.Links.c4_depends_on_target

/- Check of every declaration in the five files, helper lemmas and definitions included. The build
fails if one of them uses an axiom outside the three allowed ones. -/
open Lean in
run_cmd do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mine : Name → Bool := fun n => (`AgentMem).isPrefixOf (privateToUserName n)
  let names := env.constants.fold (init := #[]) fun acc n _ => if mine n then acc.push n else acc
  let mut bad : Array (Name × Name) := #[]
  for n in names do
    for ax in ← Elab.Command.liftCoreM (collectAxioms n) do
      unless allowed.contains ax do bad := bad.push (n, ax)
  if bad.isEmpty then
    logInfo m!"checked {names.size} declarations: only propext, Classical.choice, Quot.sound"
  else
    throwError "axioms that are not allowed: {bad}"

/-! ## Eviction (V1 to V4) -/
#print axioms AgentMem.Eviction.held_eq_min_total
#print axioms AgentMem.Eviction.mean_recall_schedule_free
#print axioms AgentMem.Eviction.keep_eq
#print axioms AgentMem.Eviction.keep_mono_capacity
#print axioms AgentMem.Eviction.oldSurvival_antitone
#print axioms AgentMem.Eviction.oldSurvival_ge_exp
#print axioms AgentMem.Weak.access_ge
#print axioms AgentMem.Weak.access_floor
#print axioms AgentMem.Weak.access_le
#print axioms AgentMem.Weak.constant_rate_is_special_case
#print axioms AgentMem.Weak.held_demand_le_top
#print axioms AgentMem.Weak.random_compactor_le
#print axioms AgentMem.Weak.informed_compactor_le
#print axioms AgentMem.Weak.recall_tendsto_zero
#print axioms AgentMem.Weak.fixed_lag_tendsto
#print axioms AgentMem.Weak.spreading_lag_tendsto
#print axioms AgentMem.Weak.allOk_ge
#print axioms AgentMem.Weak.allOk_le
#print axioms AgentMem.Weak.step_rates_do_not_bound_horizon
#print axioms AgentMem.Weak.covariance_nonneg
#print axioms AgentMem.Weak.product_le_shared_quality
#print axioms AgentMem.Weak.dependent_retries_le
#print axioms AgentMem.Weak.exists_log_dependent_retries
