import Mathlib

/-!
# Capacity and addressing

This file proves the spec items K1 to K5.

K1 bounds what a summary can hold. K2 to K5 bound what an agent can find in an
external store, for four kinds of index: a flat list, a list of fixed length, a
tree, and search by content.
-/

open Filter Finset
open scoped Topology

namespace AgentMem.Capacity

/-! ## K1: a summary with `M` possible values -/

/-- The histories that are recovered exactly after writing (`enc`) and reading (`dec`) a summary. -/
def recovered {X : Type*} {M : ℕ} (enc : X → Fin M) (dec : Fin M → X) : Set X :=
  {x | dec (enc x) = x}

/-- K1. A summary with `M` possible values recovers at most `M` histories. The set of histories
may be infinite. -/
theorem recovered_ncard_le {X : Type*} {M : ℕ} (enc : X → Fin M) (dec : Fin M → X) :
    (recovered enc dec).Finite ∧ (recovered enc dec).ncard ≤ M := by
  have hsub : recovered enc dec ⊆ Set.range dec := fun x hx => ⟨enc x, hx⟩
  refine ⟨(Set.finite_range dec).subset hsub, ?_⟩
  calc (recovered enc dec).ncard ≤ (Set.range dec).ncard :=
        Set.ncard_le_ncard hsub (Set.finite_range dec)
    _ ≤ Nat.card (Fin M) := by
        rw [← Set.image_univ, ← Set.ncard_univ]
        exact Set.ncard_image_le Set.finite_univ
    _ = M := by simp

/-- K1, finite form. Among finitely many histories at most `M` are recovered. -/
theorem recovered_card_le {X : Type*} [Fintype X] [DecidableEq X] {M : ℕ} (enc : X → Fin M)
    (dec : Fin M → X) : #{x | dec (enc x) = x} ≤ M := by
  have h := (recovered_ncard_le enc dec).2
  have e : recovered enc dec = (({x | dec (enc x) = x} : Finset X) : Set X) := by
    ext x; simp [recovered]
  rwa [e, Set.ncard_coe_finset] at h

/-- K1 for a compactor that uses randomness. For any distribution `p` over random seeds, the
expected share of recovered histories is at most `M / |X|`. -/
theorem recovered_random_le {X Ω : Type*} [Fintype X] [DecidableEq X] [Fintype Ω] {M : ℕ}
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1)
    (enc : Ω → X → Fin M) (dec : Ω → Fin M → X) :
    ∑ ω, p ω * ((#{x | dec ω (enc ω x) = x} : ℝ) / Fintype.card X) ≤ M / Fintype.card X := by
  calc ∑ ω, p ω * ((#{x | dec ω (enc ω x) = x} : ℝ) / Fintype.card X)
      ≤ ∑ ω, p ω * ((M : ℝ) / Fintype.card X) := by
        refine Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp ω)
        gcongr
        exact_mod_cast recovered_card_le (enc ω) (dec ω)
    _ = M / Fintype.card X := by rw [← Finset.sum_mul, hp1, one_mul]

/-! ## K2: flat append index

The index grows by `e` tokens per cycle. `B'` is the budget left after the summary and the
reload. `g` is the number of tokens per step. -/

/-- Steps in cycle `j`: the free budget `B' - e j` divided by `g`, or zero if nothing is free. -/
noncomputable def flatSteps (B' e g : ℝ) (j : ℕ) : ℝ := max 0 (B' - e * j) / g

/-- K2, helper. The free budget, summed over cycles, is at most `(B' + e/2)^2 / (2 e)`. -/
theorem flat_budget_le {e : ℝ} (he : 0 < e) (J : ℕ) (B' : ℝ) :
    ∑ j ∈ range J, max 0 (B' - e * j) ≤ (B' + e / 2) ^ 2 / (2 * e) := by
  induction J generalizing B' with
  | zero => simp only [range_zero, sum_empty]; positivity
  | succ J ih =>
    rcases le_or_gt 0 B' with hB | hB
    · rw [Finset.sum_range_succ']
      have e1 : ∀ j : ℕ, max 0 (B' - e * ((j + 1 : ℕ) : ℝ)) = max 0 ((B' - e) - e * j) := by
        intro j; congr 1; push_cast; ring
      simp only [e1]
      have h0 : max 0 (B' - e * ((0 : ℕ) : ℝ)) = B' := by simp [hB]
      rw [h0]
      have h1 := ih (B' - e)
      have h2 : (B' - e + e / 2) ^ 2 / (2 * e) + B' = (B' + e / 2) ^ 2 / (2 * e) := by
        field_simp; ring
      linarith
    · have h0 : ∑ j ∈ range (J + 1), max 0 (B' - e * (j : ℝ)) = 0 := by
        refine Finset.sum_eq_zero fun j _ => max_eq_left ?_
        have : 0 ≤ e * (j : ℝ) := by positivity
        linarith
      rw [h0]
      positivity

/-- K2. With a flat index that grows by `e` tokens per cycle, the total number of steps over any
number of cycles is at most `(B' + e/2)^2 / (2 e g)`. The horizon is finite. -/
theorem flat_horizon_le {e g : ℝ} (he : 0 < e) (hg : 0 < g) (B' : ℝ) (J : ℕ) :
    ∑ j ∈ range J, flatSteps B' e g j ≤ (B' + e / 2) ^ 2 / (2 * e * g) := by
  unfold flatSteps
  rw [← Finset.sum_div, ← div_div]
  exact div_le_div_of_nonneg_right (flat_budget_le he J B') hg.le

/-- K2 with whole steps. Counting only complete steps, `⌊(B' - e j) / g⌋` in cycle `j`, the same
bound holds. -/
theorem flat_horizon_floor_le {e g : ℝ} (he : 0 < e) (hg : 0 < g) (B' : ℝ) (J : ℕ) :
    ((∑ j ∈ range J, ⌊(B' - e * j) / g⌋₊ : ℕ) : ℝ) ≤ (B' + e / 2) ^ 2 / (2 * e * g) := by
  refine le_trans ?_ (flat_horizon_le he hg B' J)
  push_cast
  refine Finset.sum_le_sum fun j _ => ?_
  have h0 : 0 ≤ flatSteps B' e g j := div_nonneg (le_max_left _ _) hg.le
  rcases le_or_gt 0 ((B' - e * j) / g) with h | h
  · exact (Nat.floor_le h).trans (div_le_div_of_nonneg_right (le_max_right _ _) hg.le)
  · rw [Nat.floor_of_nonpos h.le]
    simpa using h0

/-- K2, lower bound. If `B' ≥ 0`, some number of cycles reaches the bound of `flat_horizon_le` up
to `e / (8 g)` steps. -/
theorem flat_horizon_sharp {e g B' : ℝ} (he : 0 < e) (hg : 0 < g) (hB : 0 ≤ B') :
    ∃ J : ℕ, (B' + e / 2) ^ 2 / (2 * e * g) - e / (8 * g) ≤ ∑ j ∈ range J, flatSteps B' e g j := by
  refine ⟨⌊B' / e⌋₊ + 1, ?_⟩
  set u : ℕ := ⌊B' / e⌋₊ with hu
  have hle : (u : ℝ) ≤ B' / e := Nat.floor_le (by positivity)
  have hlt : B' / e < u + 1 := Nat.lt_floor_add_one _
  rw [le_div_iff₀ he] at hle
  rw [div_lt_iff₀ he] at hlt
  have hsum : ∀ J : ℕ, ∑ j ∈ range J, (B' - e * (j : ℝ)) = J * B' - e * (J * (J - 1) / 2) := by
    intro J
    induction J with
    | zero => simp
    | succ J ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  have hge : ∑ j ∈ range (u + 1), (B' - e * (j : ℝ)) / g ≤
      ∑ j ∈ range (u + 1), flatSteps B' e g j :=
    Finset.sum_le_sum fun j _ => div_le_div_of_nonneg_right (le_max_right _ _) hg.le
  refine le_trans ?_ hge
  rw [← Finset.sum_div, hsum]
  push_cast
  rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) hg]
  have key : 0 ≤ (e / 2 - (B' - e * u - e / 2)) * (e / 2 + (B' - e * u - e / 2)) :=
    mul_nonneg (by linarith) (by linarith)
  have key2 : 0 ≤ g ^ 2 * ((e / 2 - (B' - e * u - e / 2)) * (e / 2 + (B' - e * u - e / 2))) := by
    positivity
  nlinarith [key2]

/-- Steps per cycle when the first cycle has no summary and no reload, so it has the full budget
`B` and not `B'`. -/
noncomputable def flatStepsFull (B B' e g : ℝ) : ℕ → ℝ
  | 0 => B / g
  | j + 1 => flatSteps B' e g (j + 1)

/-- K2 with an exact first cycle. If the first cycle has `B / g` steps, the total is at most
`B / g + (B' - e/2)^2 / (2 e g)`. -/
theorem flat_horizon_full_le {e g : ℝ} (he : 0 < e) (hg : 0 < g) (B B' : ℝ) (J : ℕ) :
    ∑ j ∈ range (J + 1), flatStepsFull B B' e g j ≤
      B / g + (B' - e / 2) ^ 2 / (2 * e * g) := by
  have h := flat_horizon_le he hg (B' - e) J
  have e1 : ∀ j : ℕ, flatStepsFull B B' e g (j + 1) = flatSteps (B' - e) e g j := by
    intro j
    simp only [flatStepsFull, flatSteps]
    congr 2
    push_cast
    ring
  have e2 : B' - e + e / 2 = B' - e / 2 := by ring
  rw [Finset.sum_range_succ']
  simp only [e1]
  rw [e2] at h
  simp only [flatStepsFull]
  linarith

/-! ## K3: index of fixed length

`n` files share `J` labels. A lookup reads the labels, picks one, and opens at most `m` files
under it. -/

/-- The files that a lookup can reach: file `i` is among the files opened for its own label. -/
def reachable {n J : ℕ} (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n)) :
    Finset (Fin n) :=
  {i | i ∈ opened (label i)}

/-- K3. With `J` labels and at most `m` files opened per lookup, at most `J m` files can be
reached. -/
theorem reachable_card_le {n J m : ℕ} (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n))
    (hm : ∀ l, #(opened l) ≤ m) : #(reachable label opened) ≤ J * m := by
  have hsub : reachable label opened ⊆ Finset.univ.biUnion opened := by
    intro i hi
    exact Finset.mem_biUnion.mpr ⟨label i, Finset.mem_univ _, (Finset.mem_filter.mp hi).2⟩
  calc #(reachable label opened) ≤ #(Finset.univ.biUnion opened) := Finset.card_le_card hsub
    _ ≤ #(Finset.univ : Finset (Fin J)) * m :=
        Finset.card_biUnion_le_card_mul _ _ _ fun l _ => hm l
    _ = J * m := by simp

/-- K3, probability form. A target that is uniform over `n` files is reached with probability at
most `J m / n`. -/
theorem reachable_prob_le {n J m : ℕ} (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n))
    (hm : ∀ l, #(opened l) ≤ m) : (#(reachable label opened) : ℝ) / n ≤ J * m / n := by
  gcongr
  exact_mod_cast reachable_card_le label opened hm

/-- K3 for an agent that makes random choices. For target `i` the agent picks label `l` with
probability `pick i l`, then opens file `i` with probability `opens l i`. If it opens at most `m`
files per label on average, a uniform target is reached with probability at most `J m / n`. Files
under one label are chosen without use of the target. -/
theorem reachable_random_le {n J : ℕ} {m : ℝ} (pick : Fin n → Fin J → ℝ)
    (opens : Fin J → Fin n → ℝ) (hp1 : ∀ i l, pick i l ≤ 1) (ho0 : ∀ l i, 0 ≤ opens l i)
    (hm : ∀ l, ∑ i, opens l i ≤ m) :
    (∑ i, ∑ l, pick i l * opens l i) / n ≤ J * m / n := by
  refine div_le_div_of_nonneg_right ?_ n.cast_nonneg
  calc ∑ i, ∑ l, pick i l * opens l i ≤ ∑ i, ∑ l, opens l i :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun l _ =>
          mul_le_of_le_one_left (ho0 l i) (hp1 i l)
    _ = ∑ l, ∑ i, opens l i := Finset.sum_comm
    _ ≤ ∑ _l : Fin J, m := Finset.sum_le_sum fun l _ => hm l
    _ = J * m := by simp

/-- K3 for a target that is not uniform. If no file is the target with probability above `c`, the
target is reached with probability at most `J m c`. -/
theorem reachable_weight_le {n J m : ℕ} (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n))
    (hm : ∀ l, #(opened l) ≤ m) (p : Fin n → ℝ) {c : ℝ} (hc : 0 ≤ c) (hp : ∀ i, p i ≤ c) :
    ∑ i ∈ reachable label opened, p i ≤ J * m * c := by
  calc ∑ i ∈ reachable label opened, p i ≤ #(reachable label opened) • c :=
        Finset.sum_le_card_nsmul _ _ _ fun i _ => hp i
    _ = (#(reachable label opened) : ℝ) * c := by rw [nsmul_eq_mul]
    _ ≤ J * m * c := by
        gcongr
        exact_mod_cast reachable_card_le label opened hm

/-- K3, helper. An index that points to the first `J m` files, `m` per label, reaches every one
of them. -/
theorem exists_index_first {J m : ℕ} (hJ : 0 < J) (hm0 : 0 < m) (n : ℕ) :
    ∃ (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n)),
      (∀ l, #(opened l) ≤ m) ∧
      ∀ i : Fin n, (i : ℕ) < J * m → i ∈ reachable label opened := by
  refine ⟨fun i => ⟨min (i / m) (J - 1), by omega⟩,
    fun l => {i | (i : ℕ) / m = l}, fun l => ?_, fun i hi => ?_⟩
  · have hmap : #(({i | (i : ℕ) / m = l} : Finset (Fin n)).map Fin.valEmbedding) ≤
        #(Finset.Ico (l * m : ℕ) (l * m + m)) := by
      refine Finset.card_le_card fun k hk => ?_
      obtain ⟨i, hi, rfl⟩ := Finset.mem_map.mp hk
      have h1 : (i : ℕ) / m = l := (Finset.mem_filter.mp hi).2
      have h2 := Nat.div_add_mod (i : ℕ) m
      have h3 := Nat.mod_lt (i : ℕ) hm0
      rw [h1, mul_comm] at h2
      simp only [Fin.valEmbedding_apply, Finset.mem_Ico]
      omega
    rw [Finset.card_map, Nat.card_Ico, Nat.add_sub_cancel_left] at hmap
    exact hmap
  · have h1 : (i : ℕ) / m < J := (Nat.div_lt_iff_lt_mul hm0).mpr hi
    simp only [reachable, Finset.mem_filter, Finset.mem_univ, true_and]
    omega

/-- K3 is sharp. For every `n` some index reaches exactly `min n (J m)` files. -/
theorem reachable_card_sharp {J m : ℕ} (hJ : 0 < J) (hm0 : 0 < m) (n : ℕ) :
    ∃ (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n)),
      (∀ l, #(opened l) ≤ m) ∧ #(reachable label opened) = min n (J * m) := by
  obtain ⟨label, opened, h1, h2⟩ := exists_index_first hJ hm0 n
  refine ⟨label, opened, h1, le_antisymm (le_min ?_ (reachable_card_le label opened h1)) ?_⟩
  · simpa using Finset.card_le_univ (reachable label opened)
  · have hsub : (Finset.univ : Finset (Fin (min n (J * m)))).map
        (Fin.castLEEmb (min_le_left n (J * m))) ⊆ reachable label opened := by
      intro i hi
      obtain ⟨k, -, rfl⟩ := Finset.mem_map.mp hi
      refine h2 _ ?_
      have := k.isLt
      simp only [Fin.castLEEmb_apply, Fin.val_castLE]
      omega
    simpa using Finset.card_le_card hsub

/-- K3, limit of the claim. If the target is the file of age `i` with geometric weight
`(1 - ω) ω^i`, an index of the `J m` newest files reaches it with probability at least
`1 - ω^(J m)` for every `n`. So reach decays only if the target is spread over all files. -/
theorem recent_index_reach {ω : ℝ} (h0 : 0 ≤ ω) (h1 : ω < 1) {J m : ℕ} (hJ : 0 < J)
    (hm0 : 0 < m) (n : ℕ) (hn : 0 < n) :
    ∃ (label : Fin n → Fin J) (opened : Fin J → Finset (Fin n)),
      (∀ l, #(opened l) ≤ m) ∧
      1 - ω ^ (J * m) ≤ (∑ i ∈ reachable label opened, (1 - ω) * ω ^ (i : ℕ)) /
        ∑ i : Fin n, (1 - ω) * ω ^ (i : ℕ) := by
  obtain ⟨label, opened, ha, hb⟩ := exists_index_first hJ hm0 n
  refine ⟨label, opened, ha, ?_⟩
  have hgeom : ∀ K : ℕ, ∑ i ∈ range K, (1 - ω) * ω ^ i = 1 - ω ^ K := by
    intro K
    rw [← Finset.mul_sum, mul_comm, geom_sum_mul_neg]
  have htot : ∑ i : Fin n, (1 - ω) * ω ^ (i : ℕ) = 1 - ω ^ n := by
    rw [Fin.sum_univ_eq_sum_range (fun i => (1 - ω) * ω ^ i) n, hgeom]
  have hpown : ω ^ n < 1 := pow_lt_one₀ h0 h1 hn.ne'
  have hw : ∀ i : ℕ, 0 ≤ (1 - ω) * ω ^ i := fun i =>
    mul_nonneg (by linarith) (pow_nonneg h0 i)
  rw [htot, le_div_iff₀ (by linarith)]
  -- the reached weight is at least the weight of the first `min n (J m)` files
  have hreach : 1 - ω ^ (min n (J * m)) ≤ ∑ i ∈ reachable label opened, (1 - ω) * ω ^ (i : ℕ) := by
    rw [← hgeom, ← Fin.sum_univ_eq_sum_range (fun i => (1 - ω) * ω ^ i)]
    have hmap : ∑ i : Fin (min n (J * m)), (1 - ω) * ω ^ (i : ℕ) =
        ∑ i ∈ (Finset.univ : Finset (Fin (min n (J * m)))).map
          (Fin.castLEEmb (min_le_left n (J * m))), (1 - ω) * ω ^ (i : ℕ) := by
      rw [Finset.sum_map]; simp
    rw [hmap]
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ fun i _ _ => hw i
    intro i hi
    obtain ⟨k, -, rfl⟩ := Finset.mem_map.mp hi
    refine hb _ ?_
    have := k.isLt
    simp only [Fin.castLEEmb_apply, Fin.val_castLE]
    omega
  refine le_trans ?_ hreach
  have hp1 : ω ^ (J * m) ≤ 1 := pow_le_one₀ h0 h1.le
  have hp0 : 0 ≤ ω ^ (J * m) := pow_nonneg h0 _
  have hq0 : 0 ≤ ω ^ n := pow_nonneg h0 _
  rcases le_total n (J * m) with h | h
  · rw [min_eq_left h]; nlinarith
  · rw [min_eq_right h]; nlinarith

/-! ## K4: tree index

Every node has `b` children. A path of `d` choices names one file. Each choice is right with
probability `p`. -/

/-- K4. If paths of depth `d` in a tree with fan-out `b` address every one of `n` files, then
`n ≤ b^d`. -/
theorem tree_capacity {n b d : ℕ} (file : (Fin d → Fin b) → Fin n)
    (h : Function.Surjective file) : n ≤ b ^ d := by
  simpa using Fintype.card_le_of_surjective file h

/-- K4, same bound seen from the files. If each of `n` files has its own path, then `n ≤ b^d`. -/
theorem tree_capacity_of_injective {n b d : ℕ} (path : Fin n → (Fin d → Fin b))
    (h : Function.Injective path) : n ≤ b ^ d := by
  simpa using Fintype.card_le_of_injective path h

/-- K4, converse. If `n ≤ b^d`, then `n` files can be given distinct paths of depth `d`. -/
theorem tree_paths_exist {n b d : ℕ} (h : n ≤ b ^ d) :
    ∃ path : Fin n → (Fin d → Fin b), Function.Injective path := by
  have : Fintype.card (Fin n) ≤ Fintype.card (Fin d → Fin b) := by simpa using h
  obtain ⟨f⟩ := Function.Embedding.nonempty_of_card_le this
  exact ⟨f, f.injective⟩

/-- The exponent of the tree index, `γ = log_b (1 / p)`. -/
noncomputable def treeExponent (b p : ℝ) : ℝ := Real.logb b (1 / p)

/-- K4. A path of real depth `log_b n` with success `p` per hop succeeds with probability
`n^(-γ)`, where `γ = log_b (1/p)`. -/
theorem tree_success_eq {b p n : ℝ} (hb : 1 < b) (hp : 0 < p) (hn : 0 < n) :
    p ^ Real.logb b n = n ^ (-treeExponent b p) := by
  have hlb : Real.log b ≠ 0 := (Real.log_pos hb).ne'
  rw [treeExponent, Real.rpow_def_of_pos hp, Real.rpow_def_of_pos hn, one_div, Real.logb_inv]
  unfold Real.logb
  congr 1
  field_simp

/-- K4, helper. The exponent is not negative, and it is zero only if every hop is certain. -/
theorem treeExponent_nonneg {b p : ℝ} (hb : 1 < b) (hp : 0 < p) (hp1 : p ≤ 1) :
    0 ≤ treeExponent b p ∧ (treeExponent b p = 0 ↔ p = 1) := by
  have h1 : 1 ≤ 1 / p := by rw [le_div_iff₀ hp]; linarith
  refine ⟨Real.logb_nonneg hb h1, ?_, ?_⟩
  · intro h
    rw [treeExponent, one_div, Real.logb_inv, neg_eq_zero, Real.logb_eq_zero] at h
    rcases h with h | h | h | h | h | h <;> linarith
  · rintro rfl
    simp [treeExponent]

/-- K4 with a whole number of hops. At the smallest depth that addresses `n` files, `Nat.clog b n`,
the success lies between `p n^(-γ)` and `n^(-γ)`. -/
theorem tree_success_clog {b n : ℕ} {p : ℝ} (hb : 1 < b) (hn : 0 < n) (hp : 0 < p)
    (hp1 : p ≤ 1) :
    p * (n : ℝ) ^ (-treeExponent b p) ≤ p ^ Nat.clog b n ∧
      p ^ Nat.clog b n ≤ (n : ℝ) ^ (-treeExponent b p) := by
  have hbR : (1 : ℝ) < b := by exact_mod_cast hb
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← tree_success_eq hbR hp hnR, ← Real.rpow_natCast p (Nat.clog b n)]
  have hlow : Real.logb b n ≤ Nat.clog b n := by
    rw [Real.logb_le_iff_le_rpow hbR hnR, Real.rpow_natCast]
    exact_mod_cast Nat.le_pow_clog hb n
  have hup : (Nat.clog b n : ℝ) ≤ Real.logb b n + 1 := by
    rcases Nat.lt_or_ge 1 n with h1 | h1
    · have h2 : b ^ (Nat.clog b n).pred < n := Nat.pow_pred_clog_lt_self b h1
      have h3 : 0 < Nat.clog b n := Nat.clog_pos hb h1
      have h4 : (((Nat.clog b n).pred : ℕ) : ℝ) ≤ Real.logb b n := by
        rw [Real.le_logb_iff_rpow_le hbR hnR, Real.rpow_natCast]
        exact_mod_cast h2.le
      have h5 : ((Nat.clog b n : ℕ) : ℝ) = (((Nat.clog b n).pred : ℕ) : ℝ) + 1 := by
        exact_mod_cast (Nat.succ_pred_eq_of_pos h3).symm
      linarith
    · obtain rfl : n = 1 := by omega
      simp
  refine ⟨?_, Real.rpow_le_rpow_of_exponent_ge hp hp1 hlow⟩
  calc p * p ^ Real.logb b n = p ^ (Real.logb b n + 1) := by
        rw [Real.rpow_add hp, Real.rpow_one, mul_comm]
    _ ≤ p ^ (Nat.clog b n : ℝ) := Real.rpow_le_rpow_of_exponent_ge hp hp1 hup

/-- K4, polynomial and not exponential. Any exponential decay `exp (-c n)` becomes negligible
next to the tree success `n^(-γ)`. -/
theorem tree_beats_exponential (b p : ℝ) {c : ℝ} (hc : 0 < c) :
    Tendsto (fun n : ℝ => Real.exp (-c * n) / n ^ (-treeExponent b p)) atTop (𝓝 0) := by
  refine (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (treeExponent b p) c hc).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  rw [Real.rpow_neg hn.le, div_inv_eq_mul, mul_comm]

/-- K4. If hops can fail (`p < 1`), the tree success still tends to zero as the store grows. So
lookup decay (C2) holds for a tree index, only slowly. -/
theorem tree_success_tendsto_zero {b p : ℝ} (hb : 1 < b) (hp : 0 < p) (hp1 : p < 1) :
    Tendsto (fun n : ℝ => n ^ (-treeExponent b p)) atTop (𝓝 0) := by
  refine tendsto_rpow_neg_atTop ?_
  obtain ⟨h1, h2⟩ := treeExponent_nonneg hb hp hp1.le
  exact lt_of_le_of_ne h1 fun h => hp1.ne (h2.mp h.symm)

/-- K4 over a run. If the store holds `n` files at step `n` and every step `1, ..., T` needs one
lookup in the tree, all lookups succeed with probability `(T!)^(-γ)`. -/
theorem tree_run_success (b p : ℝ) (T : ℕ) :
    ∏ n ∈ Finset.Icc 1 T, (n : ℝ) ^ (-treeExponent b p) =
      (T.factorial : ℝ) ^ (-treeExponent b p) := by
  have h : ∏ n ∈ Finset.Icc 1 T, n = T.factorial := by
    induction T with
    | zero => simp
    | succ T ih => rw [Finset.prod_Icc_succ_top (by omega), ih, Nat.factorial_succ, mul_comm]
  rw [Real.finsetProd_rpow _ _ fun n _ => Nat.cast_nonneg n, ← Nat.cast_prod, h]

/-- K4 over a run. If hops can fail and every step needs a lookup, the success of the run falls
faster than `c^T` for every `c > 0`. -/
theorem tree_run_faster_than_geometric {b p c : ℝ} (hb : 1 < b) (hp : 0 < p) (hp1 : p < 1)
    (hc : 0 < c) :
    Tendsto (fun T : ℕ => (∏ n ∈ Finset.Icc 1 T, (n : ℝ) ^ (-treeExponent b p)) / c ^ T) atTop
      (𝓝 0) := by
  obtain ⟨h1, h2⟩ := treeExponent_nonneg hb hp hp1.le
  have hγ : 0 < treeExponent b p := lt_of_le_of_ne h1 fun h => hp1.ne (h2.mp h.symm)
  set γ := treeExponent b p with hγdef
  have hu : 0 < c ^ (-(1 / γ)) := Real.rpow_pos_of_pos hc _
  have hlim := (FloorSemiring.tendsto_pow_div_factorial_atTop (c ^ (-(1 / γ)))).rpow_const
    (Or.inr hγ.le)
  rw [Real.zero_rpow hγ.ne'] at hlim
  refine hlim.congr fun T => ?_
  have hf : (0 : ℝ) < T.factorial := by exact_mod_cast T.factorial_pos
  rw [hγdef, tree_run_success, ← hγdef, Real.div_rpow (pow_nonneg hu.le _) hf.le,
    Real.rpow_neg hf.le, ← Real.rpow_natCast (c ^ (-(1 / γ))) T, ← Real.rpow_mul hc.le,
    ← Real.rpow_mul hc.le, ← Real.rpow_natCast c T]
  have e1 : -(1 / γ) * (T : ℝ) * γ = -(T : ℝ) := by field_simp
  rw [e1, Real.rpow_neg hc.le, div_eq_mul_inv, div_eq_mul_inv, mul_comm]

/-! ## K5: search by content -/

/-- The files whose key equals `k`. -/
def matchSet {F κ : Type*} (key : F → κ) (k : κ) : Set F := {i | key i = k}

/-- K5. If keys are distinct, the search for the key of a target returns the target and nothing
else. The type of files is arbitrary, so the size of the store plays no role. -/
theorem matchSet_eq_singleton {F κ : Type*} {key : F → κ} (h : Function.Injective key) (t : F) :
    matchSet key (key t) = {t} := by
  ext i
  exact h.eq_iff

/-- K5 for a store with `n` files: exactly one file matches, for every `n`. One probe is enough. -/
theorem match_card_eq_one {n : ℕ} {κ : Type*} [DecidableEq κ] {key : Fin n → κ}
    (h : Function.Injective key) (t : Fin n) : #{i | key i = key t} = 1 := by
  rw [Finset.card_eq_one]
  exact ⟨t, by ext i; simp [h.eq_iff]⟩

/-- K5, converse. Search returns exactly the target for every target only if keys are distinct. -/
theorem injective_iff_matchSet {F κ : Type*} {key : F → κ} :
    Function.Injective key ↔ ∀ t, matchSet key (key t) = {t} := by
  refine ⟨fun h t => matchSet_eq_singleton h t, fun h i t hit => ?_⟩
  have : i ∈ matchSet key (key t) := hit
  rwa [h t] at this

/-- K5, limit of the claim. Distinct keys for `n` files need at least `n` possible keys, so key
length must grow like `log n`. -/
theorem key_space_ge {n M : ℕ} {key : Fin n → Fin M} (h : Function.Injective key) : n ≤ M := by
  simpa using Fintype.card_le_of_injective key h

/-- K5, limit of the claim. With only `M` possible keys, some key matches at least `n / M` files. -/
theorem exists_key_many_matches {n M : ℕ} (hM : 0 < M) (key : Fin n → Fin M) :
    ∃ k, n ≤ M * #{i | key i = k} := by
  have : Nonempty (Fin M) := ⟨⟨0, hM⟩⟩
  by_contra hcon
  push Not at hcon
  have h1 : ∑ k : Fin M, #{i | key i = k} = n := by
    simpa using (Finset.card_eq_sum_card_fiberwise (f := key) (s := Finset.univ)
      (t := Finset.univ) (fun _ _ => Finset.mem_univ _)).symm
  have h2 : ∑ k : Fin M, M * #{i | key i = k} < ∑ _k : Fin M, n :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun k _ => hcon k
  rw [← Finset.mul_sum, h1] at h2
  simp at h2

end AgentMem.Capacity
