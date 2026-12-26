import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# INT8 weights with one scale per row

Contract: `int8-symmetric-quant-v1`. Code: `calibrate_per_channel` with `QuantMode::Symmetric` and
`bits = 8` in `crates/aprender-train/src/quant/granularity/calibrate.rs`, `quantize_with_params` and
`dequantize_with_params` in `granularity/quantize.rs`, and `QuantizedTensor::memory_bytes` in
`granularity/params.rs`. A row of the matrix is a channel.

Weights and scales are f32 numbers. `fl` is the rounding of f32: an error of at most `2^-24` of the
value plus `2^-150`, for all values up to `1.5 * 2^127`. The code never divides by less than its
floor of `1e-8 / 127`.
-/

namespace ProvableContracts.Quantization.Int8PerRow

open Finset

/-- Rounding of an operation whose exact result is `x`. -/
structure Rounds (fl : ℝ → ℝ) : Prop where
  zero : fl 0 = 0
  error : ∀ x, |x| ≤ 3 * 2 ^ 126 → |fl x - x| ≤ 1 / 2 ^ 24 * |x| + 1 / 2 ^ 150

/-- `f32::round`: a nearest integer. -/
def Nearest (rnd : ℝ → ℤ) : Prop := ∀ x, |(rnd x : ℝ) - x| ≤ 1 / 2

variable (fl : ℝ → ℝ) (rnd : ℝ → ℤ)

/-- `max |v|` over a row of `C` values, but at least `c`, the constant `1e-8`. -/
noncomputable def absMax (c : ℝ) (row : ℕ → ℝ) : ℕ → ℝ
  | 0 => c
  | C + 1 => max (absMax c row C) |row C|

/-- The scales of `calibrate_per_channel` for `R` rows of `C` values, one after the other. -/
noncomputable def scales (c : ℝ) (R C : ℕ) (values : ℕ → ℝ) : List ℝ :=
  (List.range R).map fun r => fl (absMax c (fun i => values (r * C + i)) C / 127)

/-- `(val / scale).round().clamp(-128.0, 127.0) as i8` -/
noncomputable def quantOne (s v : ℝ) : ℤ := max (-128) (min 127 (rnd (fl (v / s))))

/-- `quantize_with_params`: `len` values, the scale of value `i` is that of group `i / group_size`. -/
noncomputable def quantize (s : List ℝ) (len : ℕ) (values : ℕ → ℝ) : List ℤ :=
  (List.range len).map fun i => quantOne fl rnd (s.getD (i / max (len / max s.length 1) 1) 1) (values i)

/-- `dequantize_with_params`, value `i`. -/
noncomputable def dequantized (s : List ℝ) (q : List ℤ) (i : ℕ) : ℝ :=
  fl ((q.getD i 0 : ℝ) * s.getD (i / max (q.length / max s.length 1) 1) 1)

/-- `memory_bytes`: a byte per i8, 4 per scale. -/
def memoryBytes (s : List ℝ) (q : List ℤ) : ℕ := q.length + s.length * 4

/-! ## One row -/

theorem floor_le_absMax (c : ℝ) (row : ℕ → ℝ) (C : ℕ) : c ≤ absMax c row C := by
  induction C with
  | zero => exact le_refl c
  | succ C ih => exact le_trans ih (le_max_left _ _)

theorem le_absMax (c : ℝ) (row : ℕ → ℝ) {C i : ℕ} (hi : i < C) : |row i| ≤ absMax c row C := by
  induction C with
  | zero => omega
  | succ C ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with h | rfl
    · exact le_trans (ih h) (le_max_left _ _)
    · exact le_max_right _ _

theorem absMax_le {c b : ℝ} {row : ℕ → ℝ} {C : ℕ} (hc : c ≤ b) (h : ∀ i < C, |row i| ≤ b) :
    absMax c row C ≤ b := by
  induction C with
  | zero => exact hc
  | succ C ih => exact max_le (ih fun i hi => h i (by omega)) (h C (by omega))

variable {fl rnd}

/-- The scale of a row with largest value `m`. -/
theorem scale_near {m : ℝ} (hf : Rounds fl) (h0 : 1 / 2 ^ 27 ≤ m) (h1 : m ≤ 2 ^ 127) :
    |fl (m / 127) - m / 127| ≤ 1 / 2 ^ 23 * (m / 127) := by
  have hm : 0 < m := lt_of_lt_of_le (by norm_num) h0
  have h := hf.error (m / 127) (by
    rw [abs_of_pos (by positivity)]
    have : m / 127 ≤ m := div_le_self hm.le (by norm_num)
    exact le_trans this (le_trans h1 (by norm_num)))
  rw [abs_of_pos (show (0 : ℝ) < m / 127 by positivity)] at h
  have : (1 : ℝ) / 2 ^ 150 ≤ 1 / 2 ^ 24 * (m / 127) := by
    have : (1 : ℝ) / 2 ^ 24 * (1 / 2 ^ 27 / 127) ≤ 1 / 2 ^ 24 * (m / 127) := by gcongr
    exact le_trans (by norm_num) this
  linarith

/-- For a value of the row: the integer needs no clamp, and both ways back are near the value. -/
theorem value_facts {m v : ℝ} (hf : Rounds fl) (hr : Nearest rnd) (h0 : 1 / 2 ^ 27 ≤ m)
    (h1 : m ≤ 2 ^ 127) (hv : |v| ≤ m) :
    let s := fl (m / 127)
    let q := quantOne fl rnd s v
    q ≤ 127 ∧ -127 ≤ q ∧ |(q : ℝ) * s - v| ≤ (1 / 2 + 1 / 2 ^ 15) * s ∧
      |fl ((q : ℝ) * s) - v| ≤ (1 / 2 + 1 / 2 ^ 15) * s := by
  intro s q
  have hm : 0 < m := lt_of_lt_of_le (by norm_num) h0
  have hs := abs_le.mp (scale_near hf h0 h1)
  have hs1 : m / 127 * (1 - 1 / 2 ^ 23) ≤ s := by have := hs.1; simp only [s]; linarith
  have hs2 : s ≤ m / 127 * (1 + 1 / 2 ^ 23) := by have := hs.2; simp only [s]; linarith
  have hsm : 1 / 2 ^ 35 ≤ s := by
    refine le_trans ?_ hs1
    have : (1 : ℝ) / 2 ^ 27 / 127 * (1 - 1 / 2 ^ 23) ≤ m / 127 * (1 - 1 / 2 ^ 23) := by
      gcongr
    exact le_trans (by norm_num) this
  have hs0 : 0 < s := lt_of_lt_of_le (by norm_num) hsm
  have hms : m ≤ (127 + 1 / 2 ^ 15) * s := by
    have h : (127 + 1 / 2 ^ 15) * (m / 127 * (1 - 1 / 2 ^ 23)) ≤ (127 + 1 / 2 ^ 15) * s := by gcongr
    refine le_trans ?_ h
    have : (127 + 1 / 2 ^ 15) * (m / 127 * (1 - 1 / 2 ^ 23)) =
        m * ((127 + 1 / 2 ^ 15) / 127 * (1 - 1 / 2 ^ 23)) := by ring
    rw [this]
    exact le_mul_of_one_le_right hm.le (by norm_num)
  have ht : |v / s| ≤ 127 + 1 / 2 ^ 15 := by
    rw [abs_div, abs_of_pos hs0, div_le_iff₀ hs0]
    exact le_trans hv hms
  have he := hf.error (v / s) (le_trans ht (by norm_num))
  have he' : |fl (v / s) - v / s| ≤ 1 / 2 ^ 16 := by
    refine le_trans he ?_
    have : (1 : ℝ) / 2 ^ 24 * |v / s| ≤ 1 / 2 ^ 24 * (127 + 1 / 2 ^ 15) := by gcongr
    exact le_trans (add_le_add this le_rfl) (by norm_num)
  have hn := hr (fl (v / s))
  have near : |(rnd (fl (v / s)) : ℝ) - v / s| ≤ 1 / 2 + 1 / 2 ^ 16 := by
    have := abs_add_le ((rnd (fl (v / s)) : ℝ) - fl (v / s)) (fl (v / s) - v / s)
    rw [sub_add_sub_cancel] at this
    linarith
  have hb1 := abs_le.mp near
  have hb2 := abs_le.mp ht
  have up : rnd (fl (v / s)) < 128 := by
    have : (rnd (fl (v / s)) : ℝ) < 128 := by
      have : (1 : ℝ) / 2 + 1 / 2 ^ 16 + 1 / 2 ^ 15 < 1 := by norm_num
      linarith [hb1.2, hb2.2]
    exact_mod_cast this
  have low : -128 < rnd (fl (v / s)) := by
    have : (-128 : ℝ) < rnd (fl (v / s)) := by
      have : (1 : ℝ) / 2 + 1 / 2 ^ 16 + 1 / 2 ^ 15 < 1 := by norm_num
      linarith [hb1.1, hb2.1]
    exact_mod_cast this
  have hq : q = rnd (fl (v / s)) := by
    simp only [q, quantOne]
    rw [min_eq_right (by omega), max_eq_right (by omega)]
  have q1 : -127 ≤ q := by omega
  have q2 : q ≤ 127 := by omega
  have exact_back : |(q : ℝ) * s - v| ≤ (1 / 2 + 1 / 2 ^ 16) * s := by
    have : (q : ℝ) * s - v = ((q : ℝ) - v / s) * s := by field_simp
    rw [this, abs_mul, abs_of_pos hs0, hq]
    gcongr
  have hqa : |(q : ℝ) * s| ≤ 127 * s := by
    rw [abs_mul, abs_of_pos hs0]
    have : |(q : ℝ)| ≤ 127 := abs_le.mpr ⟨by exact_mod_cast q1, by exact_mod_cast q2⟩
    gcongr
  have hback := hf.error ((q : ℝ) * s) (by
    refine le_trans hqa ?_
    have : 127 * s ≤ 127 * (2 ^ 127 / 127 * (1 + 1 / 2 ^ 23)) := by
      have : m / 127 * (1 + 1 / 2 ^ 23) ≤ 2 ^ 127 / 127 * (1 + 1 / 2 ^ 23) := by gcongr
      exact mul_le_mul_of_nonneg_left (le_trans hs2 this) (by norm_num)
    exact le_trans this (by norm_num))
  refine ⟨q2, q1, le_trans exact_back ?_, ?_⟩
  · gcongr <;> norm_num
  · have h1 : (1 : ℝ) / 2 ^ 24 * |(q : ℝ) * s| ≤ 1 / 2 ^ 24 * (127 * s) := by gcongr
    have h2 : (1 : ℝ) / 2 ^ 150 ≤ 1 / 2 ^ 24 * s := by
      have : (1 : ℝ) / 2 ^ 24 * (1 / 2 ^ 35) ≤ 1 / 2 ^ 24 * s := by gcongr
      exact le_trans (by norm_num) this
    have h3 := abs_add_le (fl ((q : ℝ) * s) - (q : ℝ) * s) ((q : ℝ) * s - v)
    rw [sub_add_sub_cancel] at h3
    have h4 : (1 : ℝ) / 2 ^ 24 * (127 * s) + 1 / 2 ^ 24 * s + (1 / 2 + 1 / 2 ^ 16) * s =
        (1 / 2 + 3 / 2 ^ 17) * s := by ring
    have h5 : ((1 : ℝ) / 2 + 3 / 2 ^ 17) * s ≤ (1 / 2 + 1 / 2 ^ 15) * s := by
      gcongr ?_ * _
      norm_num
    linarith

/-! ## The matrix -/

variable {c : ℝ} {R C : ℕ} {values : ℕ → ℝ}

/-- What the code assumes of its input: weights up to `2^127`, and the constant `1e-8`. -/
structure Input (fl : ℝ → ℝ) (rnd : ℝ → ℤ) (c : ℝ) (R C : ℕ) (values : ℕ → ℝ) : Prop where
  rounds : Rounds fl
  nearest : Nearest rnd
  floor_pos : 1 / 2 ^ 27 ≤ c
  floor_le : c ≤ 2 ^ 127
  cols : 0 < C
  bounded : ∀ i < R * C, |values i| ≤ 2 ^ 127

/-- The scale of row `r`. -/
noncomputable def rowScale (fl : ℝ → ℝ) (c : ℝ) (C : ℕ) (values : ℕ → ℝ) (r : ℕ) : ℝ :=
  fl (absMax c (fun i => values (r * C + i)) C / 127)

/-- `W_q[r, i]`: entry `r * C + i` of what `quantize_with_params` returns for the scales of
`calibrate_per_channel`. -/
noncomputable def wq (fl : ℝ → ℝ) (rnd : ℝ → ℤ) (c : ℝ) (R C : ℕ) (values : ℕ → ℝ) (r i : ℕ) : ℤ :=
  (quantize fl rnd (scales fl c R C values) (R * C) values).getD (r * C + i) 0

theorem index_lt {r i : ℕ} (hr : r < R) (hi : i < C) : r * C + i < R * C :=
  calc r * C + i < r * C + C := by omega
    _ = (r + 1) * C := by ring
    _ ≤ R * C := Nat.mul_le_mul_right C hr

theorem group_of_index {r i : ℕ} (hr : r < R) (hi : i < C) :
    (r * C + i) / max (R * C / max R 1) 1 = r := by
  have hR : max R 1 = R := by omega
  rw [hR, Nat.mul_div_cancel_left C (by omega), show max C 1 = C by omega, Nat.add_comm,
    Nat.add_mul_div_right i r (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]

theorem scales_getD {r : ℕ} (hr : r < R) :
    (scales fl c R C values).getD r 1 = rowScale fl c C values r := by
  simp [scales, rowScale, List.getD, hr]

theorem wq_eq {r i : ℕ} (hr : r < R) (hi : i < C) : wq fl rnd c R C values r i =
    quantOne fl rnd (rowScale fl c C values r) (values (r * C + i)) := by
  have h := index_lt (R := R) hr hi
  have hl : (scales fl c R C values).length = R := by simp [scales]
  rw [wq, quantize, hl]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range h, Option.map_some,
    Option.getD_some, group_of_index hr hi]
  rw [← List.getD_eq_getElem?_getD, scales_getD hr]

theorem dequantized_eq {r i : ℕ} (hr : r < R) (hi : i < C) :
    dequantized fl (scales fl c R C values) (quantize fl rnd (scales fl c R C values) (R * C) values)
      (r * C + i) = fl ((wq fl rnd c R C values r i : ℝ) * rowScale fl c C values r) := by
  have hl : (scales fl c R C values).length = R := by simp [scales]
  have hq : (quantize fl rnd (scales fl c R C values) (R * C) values).length = R * C := by
    simp [quantize]
  rw [dequantized, hl, hq, group_of_index hr hi, scales_getD hr]
  rfl

theorem row_facts (h : Input fl rnd c R C values) {r : ℕ} (hr : r < R) :
    let m := absMax c (fun i => values (r * C + i)) C
    1 / 2 ^ 27 ≤ m ∧ m ≤ 2 ^ 127 :=
  ⟨le_trans h.floor_pos (floor_le_absMax _ _ _),
    absMax_le h.floor_le fun _ hi => h.bounded _ (index_lt hr hi)⟩

-- Status: proved
/-- **The scale is positive** for every row, at least `2^-35`, also where all weights are 0 or so
small that their maximum divided by 127 would round to 0. It is `max(|W[r, :]|, 1e-8) / 127`, up to
the rounding of the division. -/
theorem scale_is_positive (h : Input fl rnd c R C values) {r : ℕ} (hr : r < R) :
    let m := absMax c (fun i => values (r * C + i)) C
    (scales fl c R C values).getD r 1 = rowScale fl c C values r ∧
    1 / 2 ^ 35 ≤ rowScale fl c C values r ∧
    |rowScale fl c C values r - m / 127| ≤ 1 / 2 ^ 23 * (m / 127) ∧
    (∀ i < C, |values (r * C + i)| ≤ m) ∧ c ≤ m := by
  intro m
  obtain ⟨h0, h1⟩ := row_facts h hr
  have near := scale_near h.rounds h0 h1
  refine ⟨scales_getD hr, ?_, near, fun i hi => le_absMax c (fun i => values (r * C + i)) hi, floor_le_absMax _ _ _⟩
  have low := (abs_le.mp near).1
  have : (1 : ℝ) / 2 ^ 27 / 127 * (1 - 1 / 2 ^ 23) ≤ m / 127 * (1 - 1 / 2 ^ 23) := by
    gcongr
  have h35 : (1 : ℝ) / 2 ^ 35 ≤ 1 / 2 ^ 27 / 127 * (1 - 1 / 2 ^ 23) := by norm_num
  simp only [rowScale]
  linarith

-- Status: proved
/-- **The range**: no weight is quantized to -128, though the clamp would allow it. -/
theorem integers_within_127 (h : Input fl rnd c R C values) {r i : ℕ} (hr : r < R) (hi : i < C) :
    -127 ≤ wq fl rnd c R C values r i ∧ wq fl rnd c R C values r i ≤ 127 := by
  obtain ⟨h0, h1⟩ := row_facts h hr
  have f := value_facts h.rounds h.nearest h0 h1 (le_absMax c (fun i => values (r * C + i)) hi)
  rw [wq_eq hr hi]
  exact ⟨f.2.1, f.1⟩

theorem sum_error {n : ℕ} {a w x : ℕ → ℝ} {e b : ℝ} (h : ∀ i < n, |a i - w i| ≤ e) :
    |(∑ i ∈ range n, a i * x i + b) - (∑ i ∈ range n, w i * x i + b)| ≤
      e * ∑ i ∈ range n, |x i| := by
  rw [add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun i hi => ?_)
  rw [← sub_mul, abs_mul]
  exact mul_le_mul_of_nonneg_right (h i (Finset.mem_range.mp hi)) (abs_nonneg _)

-- Status: proved
/-- **The error of the matrix-vector product.** Each dequantized weight is within
`(1/2 + 2^-15) * scale[r]` of the weight. So row `r` of the product with the dequantized weights, and
of the form that sums `W_q[r, i] * x[i]` and scales once, is within that times `sum |x[i]|` of the
product with the weights. The sums are exact. -/
theorem int8_matvec_error (h : Input fl rnd c R C values) {r : ℕ} (hr : r < R) (x : ℕ → ℝ) (b : ℝ) :
    let s := rowScale fl c C values r
    let bound := (1 / 2 + 1 / 2 ^ 15) * s * ∑ i ∈ range C, |x i|
    let q := quantize fl rnd (scales fl c R C values) (R * C) values
    (∀ i < C, |dequantized fl (scales fl c R C values) q (r * C + i) - values (r * C + i)| ≤
      (1 / 2 + 1 / 2 ^ 15) * s) ∧
    |(∑ i ∈ range C, dequantized fl (scales fl c R C values) q (r * C + i) * x i + b) -
      (∑ i ∈ range C, values (r * C + i) * x i + b)| ≤ bound ∧
    |(s * ∑ i ∈ range C, (wq fl rnd c R C values r i : ℝ) * x i + b) -
      (∑ i ∈ range C, values (r * C + i) * x i + b)| ≤ bound := by
  intro s bound q
  obtain ⟨h0, h1⟩ := row_facts h hr
  have f := fun i (hi : i < C) =>
    value_facts h.rounds h.nearest h0 h1 (le_absMax c (fun i => values (r * C + i)) hi)
  have back : ∀ i < C, |dequantized fl (scales fl c R C values) q (r * C + i) -
      values (r * C + i)| ≤ (1 / 2 + 1 / 2 ^ 15) * s := by
    intro i hi
    rw [dequantized_eq hr hi, wq_eq hr hi]
    exact (f i hi).2.2.2
  refine ⟨back, sum_error back, ?_⟩
  have : s * ∑ i ∈ range C, (wq fl rnd c R C values r i : ℝ) * x i =
      ∑ i ∈ range C, ((wq fl rnd c R C values r i : ℝ) * s) * x i := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [this]
  refine sum_error fun i hi => ?_
  rw [wq_eq hr hi]
  exact (f i hi).2.2.1

-- Status: proved
/-- **A zero row**: all integers are 0, all dequantized weights are 0, and both forms of the product
give the bias. The scale is not 0 but the floor `1e-8 / 127`, rounded. -/
theorem zero_row_gives_bias (h : Input fl rnd c R C values) {r : ℕ} (hr : r < R)
    (hz : ∀ i < C, values (r * C + i) = 0) (x : ℕ → ℝ) (b : ℝ) :
    let s := rowScale fl c C values r
    let q := quantize fl rnd (scales fl c R C values) (R * C) values
    s = fl (c / 127) ∧ (∀ i < C, wq fl rnd c R C values r i = 0) ∧
    ∑ i ∈ range C, dequantized fl (scales fl c R C values) q (r * C + i) * x i + b = b ∧
    s * ∑ i ∈ range C, (wq fl rnd c R C values r i : ℝ) * x i + b = b := by
  intro s q
  have hc : 0 ≤ c := le_trans (by norm_num) h.floor_pos
  have hm : absMax c (fun i => values (r * C + i)) C = c :=
    le_antisymm (absMax_le (le_refl c) fun i hi => by simpa [hz i hi] using hc)
      (floor_le_absMax _ _ _)
  have h0 : ∀ i < C, wq fl rnd c R C values r i = 0 := by
    intro i hi
    have hn := h.nearest 0
    have hr0 : rnd 0 = 0 := by
      have h1 : |(rnd 0 : ℝ)| < 1 := by
        rw [sub_zero] at hn
        exact lt_of_le_of_lt hn (by norm_num)
      have h2 : |rnd 0| < 1 := by exact_mod_cast h1
      exact Int.abs_lt_one_iff.mp h2
    rw [wq_eq hr hi, hz i hi, quantOne, zero_div, h.rounds.zero, hr0]
    decide
  refine ⟨by simp only [s, rowScale, hm], h0, ?_, ?_⟩
  · rw [Finset.sum_eq_zero, zero_add]
    intro i hi
    have hi := Finset.mem_range.mp hi
    simp only [q]
    rw [dequantized_eq hr hi, h0 i hi, Int.cast_zero, zero_mul, h.rounds.zero, zero_mul]
  · rw [Finset.sum_eq_zero, mul_zero, zero_add]
    intro i hi
    rw [h0 i (Finset.mem_range.mp hi), Int.cast_zero, zero_mul]

-- Status: proved
/-- **One byte per weight**: `R * C` integers, half of the `2 * R * C` bytes of fp16. With the scales
the tensor takes `R * C + 4 * R` bytes. -/
theorem one_byte_per_weight (fl : ℝ → ℝ) (rnd : ℝ → ℤ) (c : ℝ) (R C : ℕ) (values : ℕ → ℝ) :
    let q := quantize fl rnd (scales fl c R C values) (R * C) values
    q.length = R * C ∧ 2 * q.length = 2 * R * C ∧
    memoryBytes (scales fl c R C values) q = R * C + 4 * R := by
  simp only [quantize, scales, memoryBytes, List.length_map, List.length_range]
  exact ⟨trivial, by ring, by ring⟩

end ProvableContracts.Quantization.Int8PerRow
