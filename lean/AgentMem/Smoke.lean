import Mathlib
theorem smoke (r : ℝ) (h0 : 0 ≤ r) (h1 : r < 1) :
    Filter.Tendsto (fun k : ℕ => r ^ k) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1
