import Mathlib
import AgentMem.Retention
import AgentMem.Horizon

/-!
# The main results from weaker assumptions (spec ids W1 to W5)

The other files assume independent facts, a constant retention rate and uniform eviction. These assumptions
give exact formulas. This file shows which conclusions survive without them.
-/

namespace AgentMem.Weak

open Finset Filter Topology

/-! ## W1: one access

`A`: probability that the agent answers correctly from its context. `E`: probability that it uses a wrong value
and does not notice. Otherwise it notices a gap and looks the fact up. `S = A + q * (1 - A - E)`.
Nothing is assumed about how `A` changes with the number of compactions. -/

/-- W1, lower bound. If at most a share `β` of the accesses that the context fails to answer goes unnoticed, and a noticed gap
is filled with probability at least `q`, then success is at least `A + q (1 - β) (1 - A)`. -/
theorem access_ge {A E S q q' β : ℝ} (hS : S = A + q' * (1 - A - E)) (hE : E ≤ β * (1 - A)) (hG : 0 ≤ 1 - A - E)
    (hq : 0 ≤ q) (hqq : q ≤ q') : A + q * (1 - β) * (1 - A) ≤ S := by
  have h1 : q * (1 - A - E) ≤ q' * (1 - A - E) := mul_le_mul_of_nonneg_right hqq hG
  have h2 : q * (β * (1 - A) - E) ≥ 0 := mul_nonneg hq (by linarith)
  rw [hS]; nlinarith

/-- W1, floor. Success never falls below `q (1 - β)`, whatever the summary forgets. -/
theorem access_floor {A E S q q' β : ℝ} (hS : S = A + q' * (1 - A - E)) (hE : E ≤ β * (1 - A)) (hG : 0 ≤ 1 - A - E)
    (hq : 0 ≤ q) (hqq : q ≤ q') (hA : 0 ≤ A) (hq1 : q ≤ 1) (hβ : 0 ≤ β) : q * (1 - β) ≤ S := by
  have h := access_ge hS hE hG hq hqq
  have h1 : q * (1 - β) ≤ 1 := by nlinarith [mul_nonneg hq hβ]
  nlinarith [mul_nonneg hA (sub_nonneg.2 h1)]

/-- W1, upper bound. If at least a share `β` goes unnoticed and a gap is filled with probability at most `q`,
then success is at most `A + q (1 - β) (1 - A)`. So the bound is tight. -/
theorem access_le {A E S q q' β : ℝ} (hS : S = A + q' * (1 - A - E)) (hE : β * (1 - A) ≤ E) (hG : 0 ≤ 1 - A - E)
    (hq : 0 ≤ q) (hqq : q' ≤ q) : S ≤ A + q * (1 - β) * (1 - A) := by
  have h1 : q' * (1 - A - E) ≤ q * (1 - A - E) := mul_le_mul_of_nonneg_right hqq hG
  have h2 : q * (E - β * (1 - A)) ≥ 0 := mul_nonneg hq (by linarith)
  rw [hS]; nlinarith

/-- The model with a constant retention rate (R2) is the special case `A = r ^ k`, `β = x / (a + x)`, with equality. -/
theorem constant_rate_is_special_case {r a x : ℝ} (q : ℝ) (h : r + a + x = 1) (hr : r ≠ 1) (k : ℕ) :
    Retention.success r a x q k = r ^ k + q * (1 - x / (a + x)) * (1 - r ^ k) := by
  have hax : a + x ≠ 0 := fun h0 => hr (by linarith)
  rw [Retention.success_eq q h hr k, Retention.qt]
  field_simp
  ring

/-! ## W2: capacity for any compactor

`p i`: probability that fact `i` is needed next. `H`: the facts that the summary holds. The compactor may use any rule
and may know `p`. -/

variable {ι : Type*}

/-- W2. A summary with at most as many facts as `T` recalls at most the demand on `T`, if `T` holds the most needed facts. -/
theorem held_demand_le_top [DecidableEq ι] {p : ι → ℝ} {H T : Finset ι} {θ : ℝ} (hθ : 0 ≤ θ) (hcard : #H ≤ #T)
    (hin : ∀ i ∈ T, θ ≤ p i) (hout : ∀ i, i ∉ T → p i ≤ θ) : ∑ i ∈ H, p i ≤ ∑ i ∈ T, p i := by
  have h1 : ∑ i ∈ H \ T, p i ≤ #(H \ T) • θ := sum_le_card_nsmul _ _ _ fun i hi => hout i (mem_sdiff.1 hi).2
  have h2 : #(T \ H) • θ ≤ ∑ i ∈ T \ H, p i := card_nsmul_le_sum _ _ _ fun i hi => hin i (mem_sdiff.1 hi).1
  have h3 : #(H \ T) ≤ #(T \ H) := by
    have a := card_sdiff_add_card_inter H T
    have b := card_sdiff_add_card_inter T H
    rw [inter_comm T H] at b
    omega
  have h4 : #(H \ T) • θ ≤ #(T \ H) • θ := by
    simp only [nsmul_eq_mul]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast h3) hθ
  have e1 := sum_inter_add_sum_sdiff H T p
  have e2 := sum_inter_add_sum_sdiff T H p
  rw [inter_comm T H] at e2
  linarith

/-- W2 for a random compactor. If no fact is needed with probability above `c`, a summary of at most `C` facts
answers the next access with probability at most `C * c`. With uniform demand over `N` facts, `c = 1 / N`. -/
theorem random_compactor_le {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1)
    {p : ι → ℝ} {H : Ω → Finset ι} {C : ℕ} {c : ℝ} (hc : 0 ≤ c) (hH : ∀ ω, #(H ω) ≤ C) (hp : ∀ i, p i ≤ c) :
    ∑ ω, μ ω * ∑ i ∈ H ω, p i ≤ C * c := by
  have h : ∀ ω, ∑ i ∈ H ω, p i ≤ C * c := fun ω => by
    refine (sum_le_card_nsmul _ _ c fun i _ => hp i).trans ?_
    rw [nsmul_eq_mul]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hH ω) hc
  calc ∑ ω, μ ω * ∑ i ∈ H ω, p i ≤ ∑ ω, μ ω * (C * c) := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h ω) (hμ ω)
    _ = C * c := by rw [← sum_mul, hμ1, one_mul]

/-- W2 for a compactor with information. The need probabilities `p ω i` may depend on everything the compactor knows (`ω`).
If none of them is above `c`, the bound `C * c` still holds. -/
theorem informed_compactor_le {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1)
    {p : Ω → ι → ℝ} {H : Ω → Finset ι} {C : ℕ} {c : ℝ} (hc : 0 ≤ c) (hH : ∀ ω, #(H ω) ≤ C) (hp : ∀ ω i, p ω i ≤ c) :
    ∑ ω, μ ω * ∑ i ∈ H ω, p ω i ≤ C * c := by
  have h : ∀ ω, ∑ i ∈ H ω, p ω i ≤ C * c := fun ω => by
    refine (sum_le_card_nsmul _ _ c fun i _ => hp ω i).trans ?_
    rw [nsmul_eq_mul]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hH ω) hc
  calc ∑ ω, μ ω * ∑ i ∈ H ω, p ω i ≤ ∑ ω, μ ω * (C * c) := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h ω) (hμ ω)
    _ = C * c := by rw [← sum_mul, hμ1, one_mul]

/-- W2, consequence. If the demand spreads over more and more facts, recall from any summary of fixed capacity tends to 0. -/
theorem recall_tendsto_zero {p : ℕ → ι → ℝ} {H : ℕ → Finset ι} {C : ℕ} {c : ℕ → ℝ} (hc : Tendsto c atTop (𝓝 0))
    (h0 : ∀ n i, 0 ≤ p n i) (hp : ∀ n i, p n i ≤ c n) (hH : ∀ n, #(H n) ≤ C) :
    Tendsto (fun n => ∑ i ∈ H n, p n i) atTop (𝓝 0) := by
  have hb : Tendsto (fun n => (C : ℝ) * |c n|) atTop (𝓝 0) := by simpa using (hc.abs).const_mul (C : ℝ)
  refine squeeze_zero (fun n => sum_nonneg fun i _ => h0 n i) (fun n => ?_) hb
  refine (sum_le_card_nsmul _ _ |c n| fun i _ => (hp n i).trans (le_abs_self _)).trans ?_
  rw [nsmul_eq_mul]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hH n) (abs_nonneg _)

/-! ## W3: which facts are needed, for any distribution of ages -/

/-- W3 (i). If the ages of needed facts follow any fixed distribution `w`, the mean success in a run with `K` compactions
converges to a constant. The geometric distribution (R7) is a special case. -/
theorem fixed_lag_tendsto {w f : ℕ → ℝ} {M : ℝ} (hw : ∀ k, 0 ≤ w k) (hw1 : HasSum w 1) (hf : ∀ k, |f k| ≤ M) :
    Tendsto (fun K => (∑ k ∈ range K, w k * f k) / ∑ k ∈ range K, w k) atTop (𝓝 (∑' k, w k * f k)) := by
  have hs : Summable fun k => w k * f k := by
    refine Summable.of_norm_bounded (hw1.summable.mul_right M) fun k => ?_
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hw k)]
    exact mul_le_mul_of_nonneg_left (hf k) (hw k)
  have h := hs.hasSum.tendsto_sum_nat.div hw1.tendsto_sum_nat one_ne_zero
  rw [div_one] at h
  exact h

/-- W3 (ii). If the needed ages spread out, so that every fixed age gets a vanishing share, the mean success tends to the
success for very old facts. The uniform distribution (R7) is a special case. -/
theorem spreading_lag_tendsto {W : ℕ → ℕ → ℝ} {N : ℕ → ℕ} {f : ℕ → ℝ} {l M : ℝ} (hW : ∀ K k, 0 ≤ W K k)
    (hW1 : ∀ K, ∑ k ∈ range (N K), W K k = 1) (hv : ∀ k, Tendsto (fun K => W K k) atTop (𝓝 0))
    (hM : ∀ k, |f k - l| ≤ M) (hf : Tendsto f atTop (𝓝 l)) :
    Tendsto (fun K => ∑ k ∈ range (N K), W K k * f k) atTop (𝓝 l) := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨m, hm⟩ := Metric.tendsto_atTop.1 hf (ε / 2) (by linarith)
  have hs : Tendsto (fun K => ∑ k ∈ range m, W K k * M) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (range m) fun k _ => (hv k).mul_const M
  obtain ⟨K₀, hK₀⟩ := Metric.tendsto_atTop.1 hs (ε / 2) (by linarith)
  refine ⟨K₀, fun K hK => ?_⟩
  have h1 := hK₀ K hK
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (sum_nonneg fun k _ => mul_nonneg (hW K k) hM0)] at h1
  have e : ∑ k ∈ range (N K), W K k * f k - l = ∑ k ∈ range (N K), W K k * (f k - l) := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hW1, one_mul]
  have hb : ∀ k ∈ range (N K), W K k * |f k - l| ≤ (if k < m then W K k * M else 0) + W K k * (ε / 2) := by
    intro k _
    by_cases hk : k < m
    · rw [ite_eq_left hk]
      nlinarith [mul_le_mul_of_nonneg_left (hM k) (hW K k), mul_nonneg (hW K k) hε.le]
    · rw [ite_eq_right hk, zero_add]
      have := hm k (not_lt.1 hk)
      rw [Real.dist_eq] at this
      exact mul_le_mul_of_nonneg_left this.le (hW K k)
  have h2 : ∑ k ∈ range (N K), (if k < m then W K k * M else 0) ≤ ∑ k ∈ range m, W K k * M := by
    rw [← sum_filter]
    refine sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (mem_filter.1 hk).2) fun k _ _ => mul_nonneg (hW K k) hM0
  rw [Real.dist_eq, e]
  calc |∑ k ∈ range (N K), W K k * (f k - l)| ≤ ∑ k ∈ range (N K), W K k * |f k - l| := by
        refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
        rw [abs_mul, abs_of_nonneg (hW K k)]
    _ ≤ ∑ k ∈ range (N K), ((if k < m then W K k * M else 0) + W K k * (ε / 2)) := sum_le_sum hb
    _ = ∑ k ∈ range (N K), (if k < m then W K k * M else 0) + ε / 2 := by
        rw [sum_add_distrib, ← sum_mul, hW1, one_mul]
    _ < ε := by linarith

/-! ## W4: runs whose steps depend on each other

`Ω`: all possible courses of a run, with probabilities `μ`. `bad t`: the courses in which step `t` fails. -/

variable {Ω : Type*} [Fintype Ω] [DecidableEq Ω]

/-- Probability that steps `0, ..., T-1` all succeed. -/
def allOk (μ : Ω → ℝ) (bad : ℕ → Finset Ω) (T : ℕ) : ℝ := ∑ ω ∈ univ \ (range T).biUnion bad, μ ω

/-- W4, lower bound for any dependence between the steps. -/
theorem allOk_ge {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1) (bad : ℕ → Finset Ω) (T : ℕ) :
    1 - ∑ t ∈ range T, ∑ ω ∈ bad t, μ ω ≤ allOk μ bad T := by
  have h : ∑ ω ∈ (range T).biUnion bad, μ ω ≤ ∑ t ∈ range T, ∑ ω ∈ bad t, μ ω := by
    induction T with
    | zero => simp
    | succ T ih =>
      rw [range_add_one, biUnion_insert, sum_insert notMem_range_self]
      have := sum_union_inter (s₁ := bad T) (s₂ := (range T).biUnion bad) (f := μ)
      have h0 : 0 ≤ ∑ ω ∈ bad T ∩ (range T).biUnion bad, μ ω := sum_nonneg fun ω _ => hμ ω
      linarith
  have e := sum_sdiff (f := μ) (subset_univ ((range T).biUnion bad))
  unfold allOk; linarith

/-- W4, upper bound for any dependence between the steps. -/
theorem allOk_le {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1) (bad : ℕ → Finset Ω) {T t : ℕ} (ht : t < T) :
    allOk μ bad T ≤ 1 - ∑ ω ∈ bad t, μ ω := by
  have h : ∑ ω ∈ bad t, μ ω ≤ ∑ ω ∈ (range T).biUnion bad, μ ω :=
    sum_le_sum_of_subset_of_nonneg (subset_biUnion_of_mem bad (mem_range.2 ht)) fun ω _ _ => hμ ω
  have e := sum_sdiff (f := μ) (subset_univ ((range T).biUnion bad))
  unfold allOk; linarith

omit [Fintype Ω] [DecidableEq Ω] in
/-- W4, counterexample. Every step fails with the same probability `h`, and still the run survives any number of steps with
probability `1 - h`, because all steps fail together. So the failure rate of single steps alone does not imply a finite horizon.
The rate given that all earlier steps succeeded is needed (`finite_horizon_iff_not_summable`). -/
theorem step_rates_do_not_bound_horizon {h : ℝ} (h0 : 0 < h) (h1 : h < 1) :
    ∃ (μ : Bool → ℝ) (bad : ℕ → Finset Bool), (∀ ω, 0 ≤ μ ω) ∧ ∑ ω, μ ω = 1 ∧ (∀ t, ∑ ω ∈ bad t, μ ω = h) ∧
      ∀ T, 0 < T → allOk μ bad T = 1 - h := by
  refine ⟨fun b => if b then h else 1 - h, fun _ => {true}, fun ω => ?_, by simp, fun t => by simp, fun T hT => ?_⟩
  · cases ω <;> simp <;> linarith
  · have : (range T).biUnion (fun _ => ({true} : Finset Bool)) = {true} := by
      ext b; simp only [mem_biUnion, mem_range, mem_singleton]
      exact ⟨fun ⟨_, _, h⟩ => h, fun h => ⟨0, hT, h⟩⟩
    rw [allOk, this]
    have : (univ : Finset Bool) \ {true} = {false} := by decide
    rw [this]; simp

omit [Fintype Ω] [DecidableEq Ω] in
/-- Weighted Chebyshev inequality: two quantities that rise together have a nonnegative covariance. -/
theorem covariance_nonneg {κ : Type*} [Fintype κ] [LinearOrder κ] {w f g : κ → ℝ} (hw : ∀ z, 0 ≤ w z)
    (hw1 : ∑ z, w z = 1) (hf : Monotone f) (hg : Monotone g) :
    (∑ z, w z * f z) * (∑ z, w z * g z) ≤ ∑ z, w z * (f z * g z) := by
  have h : 0 ≤ ∑ y, ∑ z, w y * w z * ((f y - f z) * (g y - g z)) := by
    refine sum_nonneg fun y _ => sum_nonneg fun z _ => mul_nonneg (mul_nonneg (hw y) (hw z)) ?_
    rcases le_total y z with hyz | hyz
    · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.2 (hf hyz)) (sub_nonpos.2 (hg hyz))
    · exact mul_nonneg (sub_nonneg.2 (hf hyz)) (sub_nonneg.2 (hg hyz))
  have e : ∑ y, ∑ z, w y * w z * ((f y - f z) * (g y - g z)) =
      2 * ((∑ z, w z) * ∑ z, w z * (f z * g z)) - 2 * ((∑ z, w z * f z) * ∑ z, w z * g z) := by
    have a1 : (∑ z, w z) * ∑ z, w z * (f z * g z) = ∑ y, ∑ z, w y * (w z * (f z * g z)) := sum_mul_sum _ _ _ _
    have a2 : (∑ z, w z) * ∑ z, w z * (f z * g z) = ∑ y, ∑ z, w y * (f y * g y) * w z := by
      rw [mul_comm]; exact sum_mul_sum _ _ _ _
    have a3 : (∑ z, w z * f z) * ∑ z, w z * g z = ∑ y, ∑ z, w y * f y * (w z * g z) := sum_mul_sum _ _ _ _
    have a4 : (∑ z, w z * f z) * ∑ z, w z * g z = ∑ y, ∑ z, w y * g y * (w z * f z) := by
      rw [mul_comm]; exact sum_mul_sum _ _ _ _
    have : 2 * ((∑ z, w z) * ∑ z, w z * (f z * g z)) - 2 * ((∑ z, w z * f z) * ∑ z, w z * g z) =
        (∑ y, ∑ z, w y * (w z * (f z * g z)) + ∑ y, ∑ z, w y * (f y * g y) * w z) -
        (∑ y, ∑ z, w y * f y * (w z * g z) + ∑ y, ∑ z, w y * g y * (w z * f z)) := by
      rw [← a1, ← a2, ← a3, ← a4]; ring
    rw [this]
    simp only [← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun y _ => sum_congr rfl fun z _ => by ring
  rw [e, hw1, one_mul] at h
  linarith

omit [Fintype Ω] [DecidableEq Ω] in
/-- W4, runs of different quality. Let each run have a quality `z` (for example how dense its summary is), let steps be independent
only given `z`, and let every step succeed more often in a better run. Then a run without errors is at least as likely as
the product of the average success rates. The product formula is therefore a lower estimate. -/
theorem product_le_shared_quality {κ : Type*} [Fintype κ] [LinearOrder κ] {w : κ → ℝ} {s : ℕ → κ → ℝ} (hw : ∀ z, 0 ≤ w z)
    (hw1 : ∑ z, w z = 1) (hs : ∀ t z, 0 ≤ s t z) (hm : ∀ t, Monotone (s t)) (T : ℕ) :
    ∏ t ∈ range T, ∑ z, w z * s t z ≤ ∑ z, w z * ∏ t ∈ range T, s t z := by
  induction T with
  | zero => simp [hw1]
  | succ T ih =>
    have hP : Monotone fun z => ∏ t ∈ range T, s t z := fun y z hyz => prod_le_prod₀ (fun t _ => hs t y) fun t _ => hm t hyz
    have hm0 : 0 ≤ ∑ z, w z * s T z := sum_nonneg fun z _ => mul_nonneg (hw z) (hs T z)
    rw [prod_range_succ]
    calc (∏ t ∈ range T, ∑ z, w z * s t z) * ∑ z, w z * s T z
        ≤ (∑ z, w z * ∏ t ∈ range T, s t z) * ∑ z, w z * s T z := mul_le_mul_of_nonneg_right ih hm0
      _ ≤ ∑ z, w z * ((∏ t ∈ range T, s t z) * s T z) := covariance_nonneg hw hw1 hP (hm T)
      _ = ∑ z, w z * ∏ t ∈ range (T + 1), s t z := by simp only [prod_range_succ]

/-! ## W5: retries that depend on each other -/

/-- W5. Independence of the retries is not needed. It is enough that each try fails with probability at most `φ < 1`
given that all earlier tries failed: `f i` is that conditional probability. -/
theorem dependent_retries_le {f : ℕ → ℝ} {φ : ℝ} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ φ) (m : ℕ) :
    ∏ i ∈ range m, f i ≤ φ ^ m := by
  calc ∏ i ∈ range m, f i ≤ ∏ _i ∈ range m, φ := prod_le_prod₀ (fun i _ => h0 i) fun i _ => h1 i
    _ = φ ^ m := by simp

/-- W5, consequence for H7. Logarithmically many tries keep the survival at least 1/2 at every length, also if the tries of a
step depend on each other. `f t i`: probability that try `i` of step `t` fails, given that the earlier tries failed. -/
theorem exists_log_dependent_retries {φ : ℝ} (hφ0 : 0 < φ) (hφ1 : φ < 1) :
    ∃ m : ℕ → ℕ, (∀ t, (m t : ℝ) ≤ 2 * Real.log ((t : ℝ) + 2) / Real.log (1 / φ) + 1) ∧
      ∀ f : ℕ → ℕ → ℝ, (∀ t i, 0 ≤ f t i) → (∀ t i, f t i ≤ φ) →
        ∀ T, 1 / 2 ≤ survival (fun t => ∏ i ∈ range (m t), f t i) T := by
  obtain ⟨m, hm, hs⟩ := exists_log_retries hφ0 hφ1
  refine ⟨m, hm, fun f h0 h1 T => (hs T).trans ?_⟩
  exact survival_anti_hazard (fun t _ => dependent_retries_le (h0 t) (h1 t) (m t))
    fun t _ => pow_le_one₀ hφ0.le hφ1.le

end AgentMem.Weak
