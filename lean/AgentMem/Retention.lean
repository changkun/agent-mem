import Mathlib

/-!
# Retention

This file proves the spec items R1 to R7.

A fact is intact, absent or corrupt. One compaction keeps an intact fact with
probability `r`, drops it with probability `a`, and corrupts it with
probability `x`. Absent and corrupt facts never recover inside the summary.
An absent fact can be looked up in the store, with success probability `q`.

The statements only use real numbers. The link to a Markov chain is
`transition_pow_row`.
-/

open Filter Finset
open scoped Topology

namespace AgentMem.Retention

/-! ## R1: the state of one fact after `k` compactions -/

/-- Probabilities that a fact is intact (`phi`), absent (`alpha`) or corrupt (`chi`). -/
structure FactLaw where
  /-- probability that the fact is intact in the summary -/
  phi : ℝ
  /-- probability that the fact is absent from the summary -/
  alpha : ℝ
  /-- probability that the summary holds a wrong or outdated value -/
  chi : ℝ

/-- A new fact is intact with probability one. -/
def start : FactLaw := ⟨1, 0, 0⟩

/-- One compaction. Only the intact part moves. Absent and corrupt are absorbing. -/
def compact (r a x : ℝ) (s : FactLaw) : FactLaw :=
  ⟨r * s.phi, s.alpha + a * s.phi, s.chi + x * s.phi⟩

/-- The law of a fact after `k` compactions. -/
def law (r a x : ℝ) : ℕ → FactLaw
  | 0 => start
  | k + 1 => compact r a x (law r a x k)

/-- R1. After `k` compactions a fact is intact with probability `r ^ k`. -/
theorem phi_eq (r a x : ℝ) (k : ℕ) : (law r a x k).phi = r ^ k := by
  induction k with
  | zero => simp [law, start]
  | succ k ih => simp [law, compact, ih, pow_succ, mul_comm]

/-- R1. After `k` compactions a fact is absent with probability `a (1 - r^k) / (1 - r)`.
Only `r ≠ 1` is needed, so this covers `r < 1`. -/
theorem alpha_eq {r : ℝ} (a x : ℝ) (hr : r ≠ 1) (k : ℕ) :
    (law r a x k).alpha = a * (1 - r ^ k) / (1 - r) := by
  have h : (1 - r) ≠ 0 := sub_ne_zero.mpr (Ne.symm hr)
  induction k with
  | zero => simp [law, start]
  | succ k ih =>
    simp only [law, compact, ih, phi_eq]
    field_simp
    ring

/-- R1. After `k` compactions a fact is corrupt with probability `x (1 - r^k) / (1 - r)`. -/
theorem chi_eq {r : ℝ} (a x : ℝ) (hr : r ≠ 1) (k : ℕ) :
    (law r a x k).chi = x * (1 - r ^ k) / (1 - r) := by
  have h : (1 - r) ≠ 0 := sub_ne_zero.mpr (Ne.symm hr)
  induction k with
  | zero => simp [law, start]
  | succ k ih =>
    simp only [law, compact, ih, phi_eq]
    field_simp
    ring

/-- R1, sanity check. If `r + a + x = 1` then the three probabilities sum to one at every age. -/
theorem law_total {r a x : ℝ} (h : r + a + x = 1) (k : ℕ) :
    (law r a x k).phi + (law r a x k).alpha + (law r a x k).chi = 1 := by
  induction k with
  | zero => simp [law, start]
  | succ k ih =>
    simp only [law, compact]
    linear_combination ih + (law r a x k).phi * h

/-- R1, sanity check. With nonnegative rates all three probabilities stay nonnegative. -/
theorem law_nonneg {r a x : ℝ} (hr : 0 ≤ r) (ha : 0 ≤ a) (hx : 0 ≤ x) (k : ℕ) :
    0 ≤ (law r a x k).phi ∧ 0 ≤ (law r a x k).alpha ∧ 0 ≤ (law r a x k).chi := by
  induction k with
  | zero => simp [law, start]
  | succ k ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    simp only [law, compact]
    exact ⟨by positivity, by positivity, by positivity⟩

/-- Transition matrix of one compaction. States: 0 intact, 1 absent, 2 corrupt. -/
def transition (r a x : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![r, a, x; 0, 1, 0; 0, 0, 1]

/-- R1, link to the Markov chain. The first row of the `k`-th power of the transition matrix is
the law defined by the recursion. -/
theorem transition_pow_row (r a x : ℝ) (k : ℕ) :
    (transition r a x ^ k) 0 0 = (law r a x k).phi ∧
    (transition r a x ^ k) 0 1 = (law r a x k).alpha ∧
    (transition r a x ^ k) 0 2 = (law r a x k).chi := by
  induction k with
  | zero => simp [law, start]
  | succ k ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    refine ⟨?_, ?_, ?_⟩ <;>
      rw [pow_succ, Matrix.mul_apply, Fin.sum_univ_three, h1, h2, h3] <;>
      simp [transition, law, compact] <;> ring

/-! ## R2: success of one access -/

/-- Success of one access to a fact of age `k`: the fact is intact, or it is absent and the
lookup finds it. A corrupt fact is used without lookup and counts as a failure. -/
def success (r a x q : ℝ) (k : ℕ) : ℝ :=
  (law r a x k).phi + (law r a x k).alpha * q

/-- The spec's `qt = q a / (a + x)`: the share of lost facts that the store gives back. -/
noncomputable def qt (a x q : ℝ) : ℝ := q * a / (a + x)

/-- R2. `S(k) = qt + (1 - qt) r^k`. The case `r = 1` is excluded because `qt` is then `0 / 0`. -/
theorem success_eq {r a x : ℝ} (q : ℝ) (h : r + a + x = 1) (hr : r ≠ 1) (k : ℕ) :
    success r a x q k = qt a x q + (1 - qt a x q) * r ^ k := by
  have h1 : (1 - r) ≠ 0 := sub_ne_zero.mpr (Ne.symm hr)
  have h2 : a + x = 1 - r := by linarith
  simp only [success, qt, phi_eq, alpha_eq a x hr, h2]
  field_simp
  ring

/-- R2, boundary case. If `r = 1` then nothing is ever lost and `S(k) = 1`, whatever `q` is. -/
theorem success_of_r_eq_one {a x : ℝ} (q : ℝ) (ha : 0 ≤ a) (hx : 0 ≤ x)
    (h : 1 + a + x = 1) (k : ℕ) : success 1 a x q k = 1 := by
  obtain rfl : a = 0 := by linarith
  have hal : (law 1 0 x k).alpha = 0 := by
    induction k with
    | zero => simp [law, start]
    | succ k ih => simp [law, compact, ih]
  simp [success, phi_eq, hal]

/-- R2, helper. One more compaction lowers the success by exactly `(a (1 - q) + x) r^k`. -/
theorem success_succ {r a x : ℝ} (q : ℝ) (h : r + a + x = 1) (k : ℕ) :
    success r a x q (k + 1) = success r a x q k - (a * (1 - q) + x) * r ^ k := by
  simp only [success, law, compact, phi_eq]
  linear_combination r ^ k * h

/-- R2. The success never rises with the age `k` (for a lookup rate `q ≤ 1` that does not
change). This also holds at `r = 1`. -/
theorem success_antitone {r a x q : ℝ} (hr : 0 ≤ r) (ha : 0 ≤ a) (hx : 0 ≤ x)
    (h : r + a + x = 1) (hq : q ≤ 1) : Antitone (success r a x q) := by
  refine antitone_nat_of_succ_le fun k => ?_
  rw [success_succ q h k]
  have h1 : 0 ≤ 1 - q := by linarith
  have : 0 ≤ (a * (1 - q) + x) * r ^ k := by positivity
  linarith

/-- R2, strict form. The success falls strictly at every compaction if `0 < r` and either some
loss is not repaired by lookup or some corruption happens. -/
theorem success_strictAnti {r a x q : ℝ} (hr : 0 < r) (h : r + a + x = 1)
    (hloss : 0 < a * (1 - q) + x) : StrictAnti (success r a x q) := by
  refine strictAnti_nat_of_succ_lt fun k => ?_
  rw [success_succ q h k]
  have : 0 < (a * (1 - q) + x) * r ^ k := by positivity
  linarith

/-- R2. The success tends to `qt`, not to zero, as the age grows. -/
theorem success_tendsto {r a x : ℝ} (q : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) (h : r + a + x = 1) :
    Tendsto (success r a x q) atTop (𝓝 (qt a x q)) := by
  have hp : Tendsto (fun k : ℕ => r ^ k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1
  have h2 := (hp.const_mul (1 - qt a x q)).const_add (qt a x q)
  rw [mul_zero, add_zero] at h2
  exact h2.congr fun k => (success_eq q h hr1.ne k).symm

/-- R2, extension to a lookup rate `q k` that falls while the fact ages (claim C2). The success
still never rises. -/
theorem success_antitone_of_lookup_antitone {r a x : ℝ} {q : ℕ → ℝ} (hr : 0 ≤ r) (ha : 0 ≤ a)
    (hx : 0 ≤ x) (h : r + a + x = 1) (hq : Antitone q) (hq1 : ∀ k, q k ≤ 1) :
    Antitone fun k => success r a x (q k) k := by
  refine antitone_nat_of_succ_le fun k => ?_
  have h1 : success r a x (q (k + 1)) (k + 1) ≤ success r a x (q (k + 1)) k :=
    success_antitone hr ha hx h (hq1 _) (Nat.le_succ k)
  have h2 : success r a x (q (k + 1)) k ≤ success r a x (q k) k := by
    have := mul_le_mul_of_nonneg_left (hq (Nat.le_succ k)) (law_nonneg hr ha hx k).2.1
    simpa only [success] using add_le_add_right this _
  exact h1.trans h2

/-- R2, extension. If the lookup rate `q k` tends to `qinf`, the success tends to
`qinf a / (a + x)`. -/
theorem success_tendsto_of_lookup_tendsto {r a x qinf : ℝ} {q : ℕ → ℝ} (hr0 : 0 ≤ r)
    (hr1 : r < 1) (h : r + a + x = 1) (hq : Tendsto q atTop (𝓝 qinf)) :
    Tendsto (fun k => success r a x (q k) k) atTop (𝓝 (qt a x qinf)) := by
  have hp : Tendsto (fun k : ℕ => r ^ k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1
  have hqt : Tendsto (fun k => qt a x (q k)) atTop (𝓝 (qt a x qinf)) :=
    (hq.mul_const a).div_const (a + x)
  have h2 := hqt.add ((hqt.const_sub 1).mul hp)
  rw [mul_zero, add_zero] at h2
  exact h2.congr fun k => (success_eq (q k) h hr1.ne k).symm

/-! ## R3 and R4: no store, and a perfect store -/

/-- R3. Without a store (`q = 0`) the success is `r^k`. -/
theorem success_no_store (r a x : ℝ) (k : ℕ) : success r a x 0 k = r ^ k := by
  simp [success, phi_eq]

/-- R3. Without a store the success tends to zero when `r < 1`. -/
theorem success_no_store_tendsto {r : ℝ} (a x : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    Tendsto (success r a x 0) atTop (𝓝 0) :=
  (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1).congr fun k =>
    (success_no_store r a x k).symm

/-- R4. If compaction never corrupts (`x = 0`) and lookup always works (`q = 1`), the success is
one at every age, for every `r`. Lossy summaries alone do not lower task success. -/
theorem success_perfect_store {r a : ℝ} (h : r + a = 1) (k : ℕ) : success r a 0 1 k = 1 := by
  have h1 := law_total (r := r) (a := a) (x := 0) (by linarith) k
  have h2 : (law r a 0 k).chi = 0 := by
    induction k with
    | zero => simp [law, start]
    | succ k ih =>
      simp [law, compact, ih (law_total (r := r) (a := a) (x := 0) (by linarith) k)]
  simp only [success, mul_one]
  linarith

/-- R4, converse. For valid rates and `q ≤ 1`, the success is one at every age exactly when there
is no corruption and either nothing is dropped or lookup is perfect. -/
theorem success_eq_one_iff {r a x q : ℝ} (ha : 0 ≤ a) (hx : 0 ≤ x) (h : r + a + x = 1)
    (hq : q ≤ 1) : (∀ k, success r a x q k = 1) ↔ x = 0 ∧ (a = 0 ∨ q = 1) := by
  constructor
  · intro hall
    have h1 := success_succ q h 0
    rw [hall 1, hall 0] at h1
    have h2 : 0 ≤ a * (1 - q) := mul_nonneg ha (by linarith)
    have h3 : a * (1 - q) = 0 := by simp at h1; linarith
    refine ⟨by simp at h1; linarith, ?_⟩
    rcases mul_eq_zero.mp h3 with h4 | h4
    · exact Or.inl h4
    · exact Or.inr (by linarith)
  · rintro ⟨rfl, hcase⟩ k
    have hz : a * (1 - q) + 0 = 0 := by rcases hcase with rfl | rfl <;> ring
    induction k with
    | zero => simp [success, law, start]
    | succ k ih => rw [success_succ q h k, hz, ih]; ring

/-! ## R5 and R6: facts with different survival rates -/

section Mixture

variable {ι : Type*} [Fintype ι]

/-- Average survival after `k` compactions when fact class `i` has weight `w i` and survival
rate `r i`. -/
def mixSurvival (w r : ι → ℝ) (k : ℕ) : ℝ := ∑ i, w i * r i ^ k

/-- R5. The average survival is log-convex in the number of compactions. -/
theorem mixSurvival_logConvex {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i) (k : ℕ) :
    mixSurvival w r (k + 1) ^ 2 ≤ mixSurvival w r k * mixSurvival w r (k + 2) := by
  unfold mixSurvival
  refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => ?_) (fun i _ => ?_)
    (fun i _ => ?_)
  · exact mul_nonneg (hw i) (pow_nonneg (hr i) _)
  · exact mul_nonneg (hw i) (pow_nonneg (hr i) _)
  · exact le_of_eq (by ring)

/-- R5, helper. The average survival is positive at every age if one class has positive weight and
positive survival rate. -/
theorem mixSurvival_pos {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    (hpos : ∃ i, 0 < w i ∧ 0 < r i) (k : ℕ) : 0 < mixSurvival w r k := by
  obtain ⟨i, hwi, hri⟩ := hpos
  exact Finset.sum_pos' (fun j _ => mul_nonneg (hw j) (pow_nonneg (hr j) _))
    ⟨i, Finset.mem_univ i, by positivity⟩

/-- R5, corollary. Where the average survival is positive, the share that survives one more
compaction never falls: average forgetting slows down or stays geometric. -/
theorem mixSurvival_ratio_monotone {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    (hpos : ∀ k, 0 < mixSurvival w r k) :
    Monotone fun k => mixSurvival w r (k + 1) / mixSurvival w r k := by
  refine monotone_nat_of_le_succ fun k => ?_
  rw [div_le_div_iff₀ (hpos k) (hpos (k + 1))]
  have := mixSurvival_logConvex hw hr k
  nlinarith

/-- R5, helper. The gap in the log-convexity inequality, written as a sum over pairs of classes. -/
theorem mixSurvival_gap (w r : ι → ℝ) (k : ℕ) :
    2 * (mixSurvival w r k * mixSurvival w r (k + 2) - mixSurvival w r (k + 1) ^ 2) =
      ∑ i, ∑ j, w i * w j * (r i * r j) ^ k * (r i - r j) ^ 2 := by
  have e1 : mixSurvival w r k * mixSurvival w r (k + 2) =
      ∑ i, ∑ j, (w i * r i ^ k) * (w j * r j ^ (k + 2)) := by
    simp only [mixSurvival, Finset.sum_mul_sum]
  have e2 : mixSurvival w r (k + 2) * mixSurvival w r k =
      ∑ i, ∑ j, (w i * r i ^ (k + 2)) * (w j * r j ^ k) := by
    simp only [mixSurvival, Finset.sum_mul_sum]
  have e3 : mixSurvival w r (k + 1) ^ 2 =
      ∑ i, ∑ j, (w i * r i ^ (k + 1)) * (w j * r j ^ (k + 1)) := by
    simp only [mixSurvival, sq, Finset.sum_mul_sum]
  have e4 : 2 * (mixSurvival w r k * mixSurvival w r (k + 2) - mixSurvival w r (k + 1) ^ 2) =
      mixSurvival w r k * mixSurvival w r (k + 2) + mixSurvival w r (k + 2) * mixSurvival w r k
        - 2 * mixSurvival w r (k + 1) ^ 2 := by ring
  rw [e4, e1, e2, e3, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- R5, strict form. If two classes with positive weight have different positive survival rates,
the log-convexity inequality is strict, so the retention curve is not geometric. -/
theorem mixSurvival_logConvex_strict {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    {i j : ι} (hwi : 0 < w i) (hwj : 0 < w j) (hri : 0 < r i) (hrj : 0 < r j)
    (hne : r i ≠ r j) (k : ℕ) :
    mixSurvival w r (k + 1) ^ 2 < mixSurvival w r k * mixSurvival w r (k + 2) := by
  have hterm : ∀ a b, 0 ≤ w a * w b * (r a * r b) ^ k * (r a - r b) ^ 2 := fun a b =>
    mul_nonneg (mul_nonneg (mul_nonneg (hw a) (hw b)) (pow_nonneg (mul_nonneg (hr a) (hr b)) _))
      (sq_nonneg _)
  have hd : 0 < (r i - r j) ^ 2 := by
    have : r i - r j ≠ 0 := sub_ne_zero.mpr hne
    positivity
  have hsum : 0 < ∑ a, ∑ b, w a * w b * (r a * r b) ^ k * (r a - r b) ^ 2 :=
    Finset.sum_pos' (fun a _ => Finset.sum_nonneg fun b _ => hterm a b)
      ⟨i, Finset.mem_univ i, Finset.sum_pos' (fun b _ => hterm i b)
        ⟨j, Finset.mem_univ j, by positivity⟩⟩
  have := mixSurvival_gap w r k
  linarith

/-- R6. The average survival never falls below the total weight of the classes that are never
lost (`r i = 1`). -/
theorem mixSurvival_ge_permanent {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    (k : ℕ) : ∑ i with r i = 1, w i ≤ mixSurvival w r k := by
  have h1 : ∑ i with r i = 1, w i = ∑ i with r i = 1, w i * r i ^ k :=
    Finset.sum_congr rfl fun i hi => by simp [(Finset.mem_filter.mp hi).2]
  rw [h1]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
    fun i _ _ => mul_nonneg (hw i) (pow_nonneg (hr i) _)

/-- R6, single class form. If class `i` has weight `p` and `r i = 1`, then `Phi(k) ≥ p`. -/
theorem mixSurvival_ge_weight {w r : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ r i)
    {i : ι} (hi : r i = 1) (k : ℕ) : w i ≤ mixSurvival w r k := by
  have h : w i * r i ^ k ≤ mixSurvival w r k :=
    Finset.single_le_sum (f := fun j => w j * r j ^ k)
      (fun j _ => mul_nonneg (hw j) (pow_nonneg (hr j) _)) (Finset.mem_univ i)
  simpa [hi] using h

/-- R6, sharp form. With all rates in `[0, 1]` the average survival tends to exactly the weight
of the classes that are never lost. -/
theorem mixSurvival_tendsto {w r : ι → ℝ} (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∀ i, r i ≤ 1) :
    Tendsto (mixSurvival w r) atTop (𝓝 (∑ i with r i = 1, w i)) := by
  rw [Finset.sum_filter]
  refine tendsto_finsetSum _ fun i _ => ?_
  by_cases h : r i = 1
  · simp [h]
  · have h2 := (tendsto_pow_atTop_nhds_zero_of_lt_one (hr0 i)
      (lt_of_le_of_ne (hr1 i) h)).const_mul (w i)
    simpa [h] using h2

end Mixture

/-- R2 with R5. One class of facts with a partly useful store (`0 < qt < 1`) already gives a
strictly log-convex success curve. So a success curve that slows down does not show that facts
differ in survival rate. -/
theorem success_logConvex_strict {r a x q : ℝ} (h : r + a + x = 1) (hr0 : 0 < r) (hr1 : r < 1)
    (hq0 : 0 < qt a x q) (hq1 : qt a x q < 1) (k : ℕ) :
    success r a x q (k + 1) ^ 2 < success r a x q k * success r a x q (k + 2) := by
  have hmix : ∀ k, success r a x q k =
      mixSurvival ![qt a x q, 1 - qt a x q] ![1, r] k := by
    intro k
    simp [mixSurvival, success_eq q h hr1.ne]
  rw [hmix, hmix, hmix]
  refine mixSurvival_logConvex_strict (i := 0) (j := 1) ?_ ?_ ?_ ?_ ?_ ?_ ?_ k
  · intro i
    fin_cases i
    · simpa using hq0.le
    · simpa using hq1.le
  · intro i
    fin_cases i
    · simp
    · simpa using hr0.le
  · simpa using hq0
  · simpa using hq1
  · simp
  · simpa using hr0
  · simpa using hr1.ne'

/-! ## R7: how old is the fact that a step needs -/

/-- Geometric law of the age of the needed fact, counted in compactions. -/
def geomLag (ω : ℝ) (k : ℕ) : ℝ := (1 - ω) * ω ^ k

/-- R7, helper. The geometric lag weights sum to one. -/
theorem geomLag_hasSum {ω : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) : HasSum (geomLag ω) 1 := by
  have h := (hasSum_geometric_of_lt_one h0 h1).mul_left (1 - ω)
  rwa [mul_inv_cancel₀ (by linarith)] at h

/-- R7. The series `sum_k w_k r^k` with geometric lag converges to `(1 - ω) / (1 - ω r)`. -/
theorem geomLag_survival_hasSum {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) : HasSum (fun k => geomLag ω k * r ^ k) ((1 - ω) / (1 - ω * r)) := by
  have hlt : ω * r < 1 := by nlinarith
  have h := (hasSum_geometric_of_lt_one (mul_nonneg h0 hr0) hlt).mul_left (1 - ω)
  have e : (fun k => geomLag ω k * r ^ k) = fun k => (1 - ω) * (ω * r) ^ k := by
    funext k
    simp only [geomLag, mul_pow]
    ring
  rw [e, div_eq_mul_inv]
  exact h

/-- R7. The average survival of the needed fact under geometric lag is `(1 - ω) / (1 - ω r)`. -/
theorem geomLag_survival_tsum {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) : ∑' k, geomLag ω k * r ^ k = (1 - ω) / (1 - ω * r) :=
  (geomLag_survival_hasSum h0 h1 hr0 hr1).tsum_eq

/-- R7. This average survival is positive, so the failure rate from forgetting is below one. -/
theorem geomLag_survival_pos {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) : 0 < ∑' k, geomLag ω k * r ^ k := by
  rw [geomLag_survival_tsum h0 h1 hr0 hr1]
  have hlt : ω * r < 1 := by nlinarith
  exact div_pos (by linarith) (by linarith)

/-- R7. The limit failure rate from forgetting, without a store, is `ω (1 - r) / (1 - ω r)`. -/
theorem geomLag_hazard {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    1 - ∑' k, geomLag ω k * r ^ k = ω * (1 - r) / (1 - ω * r) := by
  rw [geomLag_survival_tsum h0 h1 hr0 hr1]
  have hlt : ω * r < 1 := by nlinarith
  have hne : 1 - ω * r ≠ 0 := by linarith
  field_simp
  ring

/-- R7. The limit failure rate without a store is zero only if the needed fact is always new
(`ω = 0`) or nothing is ever lost (`r = 1`). -/
theorem geomLag_hazard_eq_zero_iff {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) : 1 - ∑' k, geomLag ω k * r ^ k = 0 ↔ ω = 0 ∨ r = 1 := by
  have hlt : ω * r < 1 := by nlinarith
  rw [geomLag_hazard h0 h1 hr0 hr1, div_eq_zero_iff, mul_eq_zero, sub_eq_zero,
    or_iff_left (by linarith : (1 - ω * r) ≠ 0)]
  exact or_congr_right eq_comm

/-- R7, with a store. The average success of one access under geometric lag is
`qt + (1 - qt) (1 - ω) / (1 - ω r)`. -/
theorem geomLag_success_hasSum {ω r a x : ℝ} (q : ℝ) (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r)
    (hr1 : r < 1) (h : r + a + x = 1) :
    HasSum (fun k => geomLag ω k * success r a x q k)
      (qt a x q + (1 - qt a x q) * ((1 - ω) / (1 - ω * r))) := by
  have hs := ((geomLag_hasSum h0 h1).mul_left (qt a x q)).add
    ((geomLag_survival_hasSum h0 h1 hr0 hr1.le).mul_left (1 - qt a x q))
  rw [mul_one] at hs
  have e : (fun k => geomLag ω k * success r a x q k) = fun k =>
      qt a x q * geomLag ω k + (1 - qt a x q) * (geomLag ω k * r ^ k) := by
    funext k
    rw [success_eq q h hr1.ne k]
    ring
  rwa [e]

/-! ### Finite runs

After `K - 1` compactions the needed fact has an age in `0, ..., K - 1`. The lag law is then
the weights `w` cut at `K` and rescaled. -/

/-- Mean of `f` over ages `0, ..., K - 1` with weights `w`, rescaled to sum to one. -/
noncomputable def cutMean (w f : ℕ → ℝ) (K : ℕ) : ℝ :=
  (∑ k ∈ range K, w k * f k) / ∑ k ∈ range K, w k

/-- R7, helper. One more possible age adds the value `f K` to the mean, and `f K` is below all
earlier values. -/
private theorem cutMean_key {w f : ℕ → ℝ} (hw : ∀ k, 0 < w k) (hf : Antitone f) (K : ℕ) :
    f K * ∑ k ∈ range K, w k ≤ ∑ k ∈ range K, w k * f k := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun k hk => ?_
  have := mul_le_mul_of_nonneg_left (hf (Finset.mem_range.mp hk).le) (hw k).le
  linarith

/-- R7, finite runs. If older facts are never easier to access, the mean success of a step does
not rise as the run gets longer. -/
theorem cutMean_antitone {w f : ℕ → ℝ} (hw : ∀ k, 0 < w k) (hf : Antitone f) :
    Antitone fun K => cutMean w f (K + 1) := by
  refine antitone_nat_of_succ_le fun K => ?_
  have hD : ∀ K, 0 < ∑ k ∈ range (K + 1), w k := fun K =>
    Finset.sum_pos (fun k _ => hw k) ⟨0, by simp⟩
  unfold cutMean
  rw [div_le_div_iff₀ (hD (K + 1)) (hD K), Finset.sum_range_succ _ (K + 1),
    Finset.sum_range_succ w (K + 1)]
  have := mul_le_mul_of_nonneg_left (cutMean_key hw hf (K + 1)) (hw (K + 1)).le
  nlinarith

/-- R7, finite runs, strict form. If older facts are strictly harder to access, the failure rate
of a step rises strictly with the length of the run. -/
theorem cutMean_strictAnti {w f : ℕ → ℝ} (hw : ∀ k, 0 < w k) (hf : StrictAnti f) :
    StrictAnti fun K => cutMean w f (K + 1) := by
  refine strictAnti_nat_of_succ_lt fun K => ?_
  have hD : ∀ K, 0 < ∑ k ∈ range (K + 1), w k := fun K =>
    Finset.sum_pos (fun k _ => hw k) ⟨0, by simp⟩
  have key : f (K + 1) * ∑ k ∈ range (K + 1), w k < ∑ k ∈ range (K + 1), w k * f k := by
    rw [Finset.mul_sum]
    refine Finset.sum_lt_sum_of_nonempty ⟨0, by simp⟩ fun k hk => ?_
    have := mul_lt_mul_of_pos_left (hf (Finset.mem_range.mp hk)) (hw k)
    linarith
  unfold cutMean
  rw [div_lt_div_iff₀ (hD (K + 1)) (hD K), Finset.sum_range_succ _ (K + 1),
    Finset.sum_range_succ w (K + 1)]
  have := mul_lt_mul_of_pos_left key (hw (K + 1))
  nlinarith

/-- R7, finite runs. With geometric lag the mean survival of a run tends to the constant
`(1 - ω) / (1 - ω r)`, so the failure rate levels off below one. -/
theorem geomLag_cut_tendsto {ω r : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    Tendsto (cutMean (geomLag ω) fun k => r ^ k) atTop (𝓝 ((1 - ω) / (1 - ω * r))) := by
  have h := (geomLag_survival_hasSum h0 h1 hr0 hr1).tendsto_sum_nat.div
    (geomLag_hasSum h0 h1).tendsto_sum_nat one_ne_zero
  rwa [div_one] at h

/-- R7, finite runs with a store. The mean success tends to the constant
`qt + (1 - qt) (1 - ω) / (1 - ω r)`. -/
theorem geomLag_success_cut_tendsto {ω r a x : ℝ} (q : ℝ) (h0 : 0 ≤ ω) (h1 : ω < 1)
    (hr0 : 0 ≤ r) (hr1 : r < 1) (h : r + a + x = 1) :
    Tendsto (cutMean (geomLag ω) (success r a x q)) atTop
      (𝓝 (qt a x q + (1 - qt a x q) * ((1 - ω) / (1 - ω * r)))) := by
  have h := (geomLag_success_hasSum q h0 h1 hr0 hr1 h).tendsto_sum_nat.div
    (geomLag_hasSum h0 h1).tendsto_sum_nat one_ne_zero
  rwa [div_one] at h

/-- R7, finite runs. For `0 < ω < 1` and `0 < r < 1` the failure rate of a step rises strictly
with every compaction, although it converges to a constant below one. -/
theorem geomLag_cut_strictAnti {ω r : ℝ} (h0 : 0 < ω) (h1 : ω < 1) (hr0 : 0 < r) (hr1 : r < 1) :
    StrictAnti fun K => cutMean (geomLag ω) (fun k => r ^ k) (K + 1) := by
  refine cutMean_strictAnti (fun k => ?_) (pow_right_strictAnti₀ hr0 hr1)
  have : 0 < 1 - ω := by linarith
  unfold geomLag
  positivity

/-! ### Lag that grows with the run

The needed fact is uniform over all past compactions, so its age is uniform on `1, ..., K`. -/

/-- Mean of `f` when the age is uniform on `1, ..., K`. -/
noncomputable def uniformMean (f : ℕ → ℝ) (K : ℕ) : ℝ := (∑ k ∈ Finset.Icc 1 K, f k) / K

/-- R7, helper. If `f` tends to `l` then its mean under uniform lag on `1, ..., K` tends to `l`. -/
theorem uniformMean_tendsto {f : ℕ → ℝ} {l : ℝ} (hf : Tendsto f atTop (𝓝 l)) :
    Tendsto (uniformMean f) atTop (𝓝 l) := by
  have h := ((tendsto_add_atTop_iff_nat 1).mpr hf).cesaro
  refine h.congr fun K => ?_
  have e : ∑ k ∈ Finset.Icc 1 K, f k = ∑ i ∈ range K, f (i + 1) := by
    induction K with
    | zero => simp
    | succ K ih => rw [Finset.sum_Icc_succ_top (by omega), ih, Finset.sum_range_succ]
  rw [uniformMean, e, div_eq_inv_mul]

/-- R7, uniform lag. If the needed fact is uniform over the last `K` compactions, its mean
survival `sum_{k=1..K} r^k / K` tends to zero. -/
theorem uniformLag_survival_tendsto {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) :
    Tendsto (fun K : ℕ => (∑ k ∈ Finset.Icc 1 K, r ^ k) / (K : ℝ)) atTop (𝓝 0) :=
  uniformMean_tendsto (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1)

/-- R7, uniform lag. With a store the mean success tends to `qt`, not to zero. -/
theorem uniformLag_success_tendsto {r a x : ℝ} (q : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (h : r + a + x = 1) :
    Tendsto (uniformMean (success r a x q)) atTop (𝓝 (qt a x q)) :=
  uniformMean_tendsto (success_tendsto q hr0 hr1 h)

/-- R2, helper. The floor `qt` is positive exactly when lookup works sometimes and some facts are
dropped rather than corrupted. -/
theorem qt_pos_iff {a x q : ℝ} (ha : 0 ≤ a) (hx : 0 ≤ x) (hq : 0 ≤ q) :
    0 < qt a x q ↔ 0 < q ∧ 0 < a := by
  constructor
  · intro h
    refine ⟨lt_of_le_of_ne hq ?_, lt_of_le_of_ne ha ?_⟩ <;>
    · rintro rfl
      simp [qt] at h
  · rintro ⟨h1, h2⟩
    unfold qt
    positivity

end AgentMem.Retention
