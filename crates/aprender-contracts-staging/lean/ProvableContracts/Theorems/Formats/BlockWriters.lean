import Mathlib.Data.Real.Archimedean
import Mathlib.Data.Finset.Fold
import Mathlib.Tactic

/-!
# What the quantized formats give back

Contract: `model-file-writers-v1`. Three writers and their readers, over the real numbers:

* 8 bits: `add_q8_tensor` (`apr-format/src/v2/writer.rs`), one scale for the tensor;
* 4 bits, APR's own: `add_q4_tensor` there and `dequantize_q4` (`dequant_ext.rs`), one f16 scale for
  32 numbers;
* `Q4_K`: `quantize_q4_k` and `dequantize_q4_k_to_f32` (`crates/aprender-quant/src`), blocks of 256.

A scale that is kept as f16 is read back as another number: that number (`s'`, `d'`, `m'`) is an
input of the theorems, and `half_error_rel` in `HalfWriter.lean` says how far it can be off. The f32
rounding of the single steps is left out; it is tested, not proved.
-/

namespace ProvableContracts.Formats

/-! ## Rounding and clamping -/

/-- Rust's `f32::round`: the nearest whole number, a half goes away from zero. -/
noncomputable def rround (x : ℝ) : ℤ := if 0 ≤ x then ⌊x + 1 / 2⌋ else -⌊-x + 1 / 2⌋

theorem rround_err (x : ℝ) : |(rround x : ℝ) - x| ≤ 1 / 2 := by
  unfold rround
  split
  · have h1 := Int.floor_le (x + 1 / 2); have h2 := Int.lt_floor_add_one (x + 1 / 2)
    rw [abs_le]; constructor <;> linarith
  · have h1 := Int.floor_le (-x + 1 / 2); have h2 := Int.lt_floor_add_one (-x + 1 / 2)
    push_cast; rw [abs_le]; constructor <;> linarith

theorem rround_le {x : ℝ} {n : ℤ} (h : x ≤ n) : rround x ≤ n := by
  have h1 := (abs_le.1 (rround_err x)).2
  have : (rround x : ℝ) < n + 1 := by linarith
  exact Int.lt_add_one_iff.1 (by exact_mod_cast this)

theorem le_rround {x : ℝ} {n : ℤ} (h : (n : ℝ) ≤ x) : n ≤ rround x := by
  have h1 := (abs_le.1 (rround_err x)).1
  have : (n : ℝ) < rround x + 1 := by linarith
  exact Int.lt_add_one_iff.1 (by exact_mod_cast this)

theorem rround_int (n : ℤ) : rround n = n := le_antisymm (rround_le le_rfl) (le_rround le_rfl)

/-- `x.round().clamp(lo, hi)`. -/
noncomputable def level (x : ℝ) (lo hi : ℤ) : ℤ := max lo (min (rround x) hi)

theorem level_eq {x : ℝ} {lo hi : ℤ} (h1 : (lo : ℝ) ≤ x) (h2 : x ≤ hi) :
    level x lo hi = rround x := by
  unfold level; rw [min_eq_left (rround_le h2), max_eq_right (le_rround h1)]

/-! ## The largest size of a number: `data.iter().map(|v| v.abs()).fold(0.0, f32::max)` -/

noncomputable def maxAbs (data : List ℝ) : ℝ := (data.map abs).foldl max 0

theorem le_foldl_max (l : List ℝ) (a : ℝ) : a ≤ l.foldl max a ∧ ∀ v ∈ l, v ≤ l.foldl max a := by
  induction l generalizing a with
  | nil => simp
  | cons b l ih =>
    have h := ih (max a b)
    refine ⟨(le_max_left a b).trans h.1, fun v hv => ?_⟩
    rcases List.mem_cons.1 hv with rfl | hv
    · exact (le_max_right a v).trans h.1
    · exact h.2 v hv

theorem abs_le_maxAbs {data : List ℝ} {v : ℝ} (hv : v ∈ data) : |v| ≤ maxAbs data :=
  (le_foldl_max _ 0).2 _ (List.mem_map_of_mem hv)

theorem maxAbs_nonneg (data : List ℝ) : 0 ≤ maxAbs data := (le_foldl_max _ 0).1

/-- The scale of both symmetric writers, `n` levels on each side. -/
noncomputable def symScale (n : ℝ) (data : List ℝ) : ℝ :=
  if maxAbs data = 0 then 1 else maxAbs data / n

theorem symScale_pos {n : ℝ} (hn : 0 < n) (data : List ℝ) : 0 < symScale n data := by
  unfold symScale
  split
  · norm_num
  · rename_i h; exact div_pos (lt_of_le_of_ne (maxAbs_nonneg data) (Ne.symm h)) hn

theorem abs_div_symScale {n : ℝ} (hn : 0 < n) {data : List ℝ} {v : ℝ} (hv : v ∈ data) :
    |v / symScale n data| ≤ n := by
  rw [abs_div, abs_of_pos (symScale_pos hn data), div_le_iff₀ (symScale_pos hn data)]
  have h := abs_le_maxAbs hv
  unfold symScale
  split
  · rename_i h0; linarith
  · rw [mul_div_cancel₀ _ hn.ne']; exact h

/-! ## 8 bits with a scale -/

/-- The whole number that `add_q8_tensor` stores for `v`. -/
noncomputable def q8Level (data : List ℝ) (v : ℝ) : ℤ := level (v / symScale 127 data) (-127) 127

/-- What the reader makes of it: `b as i8 * scale`. -/
noncomputable def q8Read (data : List ℝ) (v : ℝ) : ℝ := q8Level data v * symScale 127 data

/-- **8 bits: at most half a step off**, for every number of every tensor. The clamp never bites. -/
theorem q8_half_step {data : List ℝ} {v : ℝ} (hv : v ∈ data) :
    |q8Read data v - v| ≤ symScale 127 data / 2 := by
  have hs := symScale_pos (n := 127) (by norm_num) data
  have hr := abs_le.1 (abs_div_symScale (n := 127) (by norm_num) hv)
  unfold q8Read q8Level
  rw [level_eq (by push_cast; linarith [hr.1]) (by push_cast; linarith [hr.2])]
  have h := rround_err (v / symScale 127 data)
  calc |(rround (v / symScale 127 data) : ℝ) * symScale 127 data - v|
      = |(rround (v / symScale 127 data) : ℝ) - v / symScale 127 data| * symScale 127 data := by
        rw [← abs_of_pos hs, ← abs_mul, abs_of_pos hs, sub_mul, div_mul_cancel₀ _ hs.ne']
    _ ≤ symScale 127 data / 2 := by nlinarith

/-- **Exact at the ends**: a number of the largest size comes back as it was. So does every number
of an all-equal tensor and of an all-zero tensor, where all have the largest size. -/
theorem q8_ends_exact {data : List ℝ} {v : ℝ} (hv : |v| = maxAbs data) : q8Read data v = v := by
  unfold q8Read q8Level symScale
  by_cases h0 : maxAbs data = 0
  · rw [h0] at hv
    have hv0 : v = 0 := abs_eq_zero.1 hv
    rw [if_pos h0, hv0, zero_div, level_eq (by norm_num) (by norm_num)]
    have := rround_int 0; norm_num at this ⊢; exact this
  · rw [if_neg h0]
    rcases abs_choice v with h | h
    · rw [h] at hv; rw [← hv] at h0 ⊢
      rw [show v / (v / 127) = ((127 : ℤ) : ℝ) by push_cast; field_simp,
        level_eq (by norm_num) le_rfl, rround_int]
      push_cast; ring
    · rw [h] at hv; rw [← hv] at h0 ⊢
      have hv0 : v ≠ 0 := fun h => h0 (by rw [h, neg_zero])
      rw [show v / (-v / 127) = ((-127 : ℤ) : ℝ) by push_cast; field_simp,
        level_eq le_rfl (by norm_num), rround_int]
      push_cast; ring

/-- `[1, -0.5, 0.25]`: the step is `1 / 127`, and `0.25` is stored as `32`. -/
example : |q8Read [1, -0.5, 0.25] 0.25 - 0.25| ≤ 1 / 254 := by
  have h := q8_half_step (data := [1, -0.5, 0.25]) (v := 0.25) (by simp)
  have hm : maxAbs [1, -0.5, 0.25] = 1 := by unfold maxAbs; norm_num [abs_of_pos, abs_of_neg]
  unfold symScale at h; rw [hm] at h; norm_num at h ⊢; exact h

/-! ## APR's own 4 bits: blocks of 32 with an f16 scale -/

/-- `F16_MIN_NORMAL`, as the code writes it. -/
noncomputable def fmin : ℝ := 6.1e-5

/-- The whole number stored for `v` (plus 8, in half a byte). -/
noncomputable def q4Level (block : List ℝ) (v : ℝ) : ℤ := level (v / symScale 7 block) (-8) 7

/-- What the reader makes of it, `s'` being the scale it finds in the header: a scale below
`F16_MIN_NORMAL` counts as zero. -/
noncomputable def q4Read (block : List ℝ) (s' v : ℝ) : ℝ :=
  q4Level block v * (if |s'| < fmin then 0 else s')

theorem q4Level_range {block : List ℝ} {v : ℝ} (hv : v ∈ block) :
    -7 ≤ q4Level block v ∧ q4Level block v ≤ 7 := by
  have hr := abs_le.1 (abs_div_symScale (n := 7) (by norm_num) hv)
  unfold q4Level
  rw [level_eq (by push_cast; linarith [hr.1]) (by push_cast; linarith [hr.2])]
  exact ⟨le_rround (by push_cast; linarith [hr.1]), rround_le (by push_cast; linarith [hr.2])⟩

/-- **4 bits**: at most half a step off, and seven times what the header lost on the scale. -/
theorem q4_read_back {block : List ℝ} {v s' : ℝ} (hv : v ∈ block) (hs' : fmin ≤ |s'|) :
    |q4Read block s' v - v| ≤ symScale 7 block / 2 + 7 * |s' - symScale 7 block| := by
  have hs := symScale_pos (n := 7) (by norm_num) block
  have hr := abs_le.1 (abs_div_symScale (n := 7) (by norm_num) hv)
  have hq := q4Level_range hv
  have hq' : |(q4Level block v : ℝ)| ≤ 7 := by
    rw [abs_le]; exact ⟨by exact_mod_cast hq.1, by exact_mod_cast hq.2⟩
  have hl : (q4Level block v : ℝ) = rround (v / symScale 7 block) := by
    unfold q4Level
    rw [level_eq (by push_cast; linarith [hr.1]) (by push_cast; linarith [hr.2])]
  have h := rround_err (v / symScale 7 block)
  unfold q4Read
  rw [if_neg (not_lt.2 hs')]
  have h1 : |(q4Level block v : ℝ) * symScale 7 block - v| ≤ symScale 7 block / 2 := by
    rw [hl]
    calc |(rround (v / symScale 7 block) : ℝ) * symScale 7 block - v|
        = |(rround (v / symScale 7 block) : ℝ) - v / symScale 7 block| * symScale 7 block := by
          rw [← abs_of_pos hs, ← abs_mul, abs_of_pos hs, sub_mul, div_mul_cancel₀ _ hs.ne']
      _ ≤ symScale 7 block / 2 := by nlinarith
  calc |(q4Level block v : ℝ) * s' - v|
      = |((q4Level block v : ℝ) * symScale 7 block - v)
          + q4Level block v * (s' - symScale 7 block)| := by congr 1; ring
    _ ≤ symScale 7 block / 2 + 7 * |s' - symScale 7 block| := by
        refine (abs_add_le _ _).trans (add_le_add h1 ?_)
        rw [abs_mul]; exact mul_le_mul_of_nonneg_right hq' (abs_nonneg _)

/-- An all-zero block reads back as zeros, whatever stands in the header. -/
theorem q4_zero_exact (block : List ℝ) (s' : ℝ) : q4Read block s' 0 = 0 := by
  unfold q4Read q4Level
  rw [zero_div, level_eq (by norm_num) (by norm_num)]
  have h := rround_int 0
  rw [Int.cast_zero] at h; rw [h, Int.cast_zero, zero_mul]

/-- A number of the largest size in its block, so every number of an all-equal block, is off only by
what the header lost on the scale, seven times. -/
theorem q4_ends {block : List ℝ} {v s' : ℝ} (hv : |v| = maxAbs block) (hs' : fmin ≤ |s'|) :
    |q4Read block s' v - v| ≤ 7 * |s' - symScale 7 block| := by
  by_cases h0 : maxAbs block = 0
  · rw [h0] at hv
    rw [abs_eq_zero.1 hv, q4_zero_exact, sub_zero, abs_zero]; positivity
  · have hs : symScale 7 block = |v| / 7 := by unfold symScale; rw [if_neg h0, hv]
    have hv0 : |v| ≠ 0 := hv ▸ h0
    unfold q4Read q4Level
    rw [if_neg (not_lt.2 hs')]
    rcases abs_choice v with h | h
    · have hd : v / symScale 7 block = ((7 : ℤ) : ℝ) := by
        rw [hs, h]; rw [h] at hv0; push_cast; field_simp
      rw [hd, level_eq (by norm_num) le_rfl, rround_int,
        show ((7 : ℤ) : ℝ) * s' - v = 7 * (s' - symScale 7 block) by rw [hs, h]; push_cast; ring,
        abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 7)]
    · have hd : v / symScale 7 block = ((-7 : ℤ) : ℝ) := by
        rw [hs, h]; rw [h] at hv0; push_cast
        have : v ≠ 0 := fun hz => hv0 (by rw [hz, neg_zero])
        field_simp
      rw [hd, level_eq (by norm_num) (by norm_num), rround_int,
        show ((-7 : ℤ) : ℝ) * s' - v = -(7 * (s' - symScale 7 block)) by
          rw [hs, h]; push_cast; ring,
        abs_neg, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 7)]

/-- **What the code does with small numbers**: a scale that is stored below `F16_MIN_NORMAL` is read
as zero, and the whole block with it. -/
theorem q4_small_block_lost (block : List ℝ) {s' : ℝ} (h : |s'| < fmin) (v : ℝ) :
    q4Read block s' v = 0 := by unfold q4Read; rw [if_pos h, mul_zero]

/-- `[1, -0.5]` with the scale `1 / 7` in the header: half a step is `1 / 14`. -/
example : |q4Read [1, -0.5] (1 / 7) (-0.5) - (-0.5)| ≤ 1 / 14 := by
  have hm : maxAbs [1, -0.5] = 1 := by unfold maxAbs; norm_num [abs_of_pos, abs_of_neg]
  have h := q4_read_back (block := [1, -0.5]) (v := -0.5) (s' := 1 / 7) (by simp)
    (by unfold fmin; norm_num [abs_of_pos])
  unfold symScale at h; rw [hm] at h; norm_num at h ⊢; exact h

/-- Numbers of `0.0004` are lost: their scale is `5.7e-5`, too small for the reader. Every header
number within one part in 2048 of it gives zero. -/
example {s' : ℝ} (h : |s' - symScale 7 [0.0004]| ≤ symScale 7 [0.0004] / 2048) :
    q4Read [0.0004] s' 0.0004 = 0 := by
  apply q4_small_block_lost
  have hm : maxAbs [0.0004] = 0.0004 := by unfold maxAbs; norm_num [abs_of_pos]
  unfold symScale at h; rw [hm] at h; norm_num at h
  unfold fmin; rw [abs_le] at h; rw [abs_lt]; constructor <;> norm_num <;> linarith [h.1, h.2]

end ProvableContracts.Formats
