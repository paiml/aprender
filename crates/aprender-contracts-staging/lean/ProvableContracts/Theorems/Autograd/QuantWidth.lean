import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum

/-!
# Quantization Bit-Width Bounds and Positive Scale

Models `FakeQuantConfig::assert_valid_bits`, `quant_range`, and `QuantObserver::compute_qparams`
(`crates/aprender-core/src/nn/quantization.rs`), plus `validate_bits` and symmetric
`Calibrator::compute_scale_zero_point` in
`crates/aprender-train/src/quant/calibration/calibrator.rs`.
All statements are about real numbers, naturals, and integers (`ℝ`, `ℕ`, `ℤ`), not `f32`.
-/

namespace ProvableContracts.Autograd

/-- Upper integer quantization endpoint: `2^(bits - 1) - 1` (symmetric) or `2^bits - 1`. -/
def qwidthMax (sym : Bool) (bits : ℕ) : ℤ :=
  if sym then (2 : ℤ) ^ (bits - 1) - 1 else (2 : ℤ) ^ bits - 1

/-- Lower integer quantization endpoint: `-qwidthMax true bits` (symmetric) or `0`. -/
def qwidthMin (sym : Bool) (bits : ℕ) : ℤ := if sym then -qwidthMax true bits else 0

/-- Valid bit-width predicate: `2..=30` symmetric, `1..=30` asymmetric. -/
def qwidthOk (sym : Bool) (bits : ℕ) : Prop := (if sym then 2 else 1) ≤ bits ∧ bits ≤ 30

/-- Core scale rule (`QuantObserver::compute_qparams`) for observed `lo ≤ hi`. -/
noncomputable def qwidthScale (sym : Bool) (bits : ℕ) (lo hi : ℝ) : ℝ :=
  if sym then
    if 0 < max |lo| |hi| then max |lo| |hi| / (qwidthMax true bits : ℝ) else 1
  else if (1e-10 : ℝ) < |hi - lo| then
    (hi - lo) / ((qwidthMax false bits : ℝ) - (qwidthMin false bits : ℝ))
  else 1

/-- Trainer symmetric scale rule (`Calibrator::compute_scale_zero_point`). -/
noncomputable def qwidthTrainScale (bits : ℕ) (lo hi : ℝ) : ℝ :=
  if max |lo| |hi| < (1e-10 : ℝ) then (1e-10 : ℝ)
  else max |lo| |hi| / (qwidthMax true bits : ℝ)

private lemma pow2_bounds {k : ℕ} (h1 : 1 ≤ k) (h30 : k ≤ 30) :
    (2 : ℤ) ≤ (2 : ℤ) ^ k ∧ (2 : ℤ) ^ k ≤ 1073741824 := by
  have hlo := (Nat.cast_le (α := ℤ)).mpr <| le_trans (by norm_num : 2 ≤ 2 ^ 1)
    (Nat.pow_le_pow_right (by norm_num : 0 < 2) h1)
  have hhi := (Nat.cast_le (α := ℤ)).mpr <| le_trans
    (Nat.pow_le_pow_right (by norm_num : 0 < 2) h30) (by norm_num : 2 ^ 30 ≤ 1073741824)
  simp only [Nat.cast_pow, Nat.cast_ofNat] at hlo hhi; exact ⟨hlo, hhi⟩

/-- `quant_range` (`nn/quantization.rs`) & `validate_bits` (`calibration/calibrator.rs`):
when `hok` (`qwidthOk sym bits`) holds, `1 ≤ qmax`, `qmin < qmax`, and `qmax ≤ i32::MAX`.
When `hok` fails, `assert_valid_bits` and `validate_bits` panic. -/
theorem qwidth_range (sym : Bool) (bits : ℕ) (hok : qwidthOk sym bits) :
    1 ≤ qwidthMax sym bits ∧ qwidthMin sym bits < qwidthMax sym bits ∧
      qwidthMax sym bits ≤ 2147483647 := by
  cases sym
  · have ⟨hlo, hhi⟩ := pow2_bounds hok.1 hok.2
    change 1 ≤ (2 : ℤ) ^ bits - 1 ∧ (0 : ℤ) < (2 : ℤ) ^ bits - 1 ∧ (2 : ℤ) ^ bits - 1 ≤ 2147483647
    exact ⟨by omega, by omega, by omega⟩
  · have h2 : 2 ≤ bits := hok.1
    have h30 : bits ≤ 30 := hok.2
    have ⟨hlo, hhi⟩ := pow2_bounds (by omega : 1 ≤ bits - 1) (by omega : bits - 1 ≤ 30)
    change 1 ≤ (2 : ℤ) ^ (bits - 1) - 1 ∧
      -((2 : ℤ) ^ (bits - 1) - 1) < (2 : ℤ) ^ (bits - 1) - 1 ∧
      (2 : ℤ) ^ (bits - 1) - 1 ≤ 2147483647
    exact ⟨by omega, by omega, by omega⟩
example : 1 ≤ qwidthMax true 8 ∧ qwidthMin true 8 < qwidthMax true 8 ∧
    qwidthMax true 8 ≤ 2147483647 :=
  qwidth_range true 8 (by unfold qwidthOk; decide)

/-- `QuantObserver::compute_qparams` (`nn/quantization.rs`): under `hok` (valid bit width) and
`hle` (observed `lo ≤ hi`), the computed scale is strictly positive. When `hok` fails,
`assert_valid_bits` panics; when nothing was observed (`lo > hi`), Rust returns scale `1`. -/
theorem qwidthScale_pos (sym : Bool) (bits : ℕ) (lo hi : ℝ)
    (hok : qwidthOk sym bits) (hle : lo ≤ hi) :
    0 < qwidthScale sym bits lo hi := by
  have ⟨hmax, hlt, _⟩ := qwidth_range sym bits hok
  cases sym
  · change 0 < if (1e-10 : ℝ) < |hi - lo| then
        (hi - lo) / ((qwidthMax false bits : ℝ) - (qwidthMin false bits : ℝ)) else 1
    by_cases hd : (1e-10 : ℝ) < |hi - lo|
    · rw [if_pos hd]; rw [abs_of_nonneg (sub_nonneg.mpr hle)] at hd
      exact div_pos (lt_trans (by norm_num : (0 : ℝ) < 1e-10) hd)
        (sub_pos.mpr (Int.cast_lt.mpr hlt))
    · rw [if_neg hd]; norm_num
  · change 0 < if 0 < max |lo| |hi| then max |lo| |hi| / (qwidthMax true bits : ℝ) else 1
    by_cases ha : 0 < max |lo| |hi|
    · rw [if_pos ha]; exact div_pos ha (Int.cast_pos.mpr (by omega))
    · rw [if_neg ha]; norm_num
example : 0 < qwidthScale false 8 (-1) 3 :=
  qwidthScale_pos false 8 (-1) 3 (by unfold qwidthOk; decide) (by norm_num)

/-- `Calibrator::compute_scale_zero_point` (`calibration/calibrator.rs`): under `hok` (symmetric
`bits ∈ 2..=30`), the trainer scale is strictly positive for any `lo, hi`. When `hok` fails,
`validate_bits` panics. -/
theorem qwidthTrainScale_pos (bits : ℕ) (lo hi : ℝ) (hok : qwidthOk true bits) :
    0 < qwidthTrainScale bits lo hi := by
  have hmax : 1 ≤ qwidthMax true bits := (qwidth_range true bits hok).1
  have heps : (0 : ℝ) < (1e-10 : ℝ) := by norm_num
  unfold qwidthTrainScale
  by_cases ha : max |lo| |hi| < (1e-10 : ℝ)
  · rw [if_pos ha]; exact heps
  · rw [if_neg ha]
    exact div_pos (lt_of_lt_of_le heps (not_lt.mp ha)) (Int.cast_pos.mpr (by omega))
example : 0 < qwidthTrainScale 8 (-1) 3 :=
  qwidthTrainScale_pos 8 (-1) 3 (by unfold qwidthOk; decide)

/-- `quant_range` (`nn/quantization.rs`) & `validate_bits` (`calibration/calibrator.rs`):
below the minimum width (`1` symmetric, `0` asymmetric), `qmax = 0`; Rust panics. -/
theorem qwidth_below_fails : qwidthMax true 1 = 0 ∧ qwidthMax false 0 = 0 := by
  change (2 : ℤ) ^ 0 - 1 = 0 ∧ (2 : ℤ) ^ 0 - 1 = 0; exact ⟨by norm_num, by norm_num⟩

/-- `quant_range` (`nn/quantization.rs`) & `validate_bits` (`calibration/calibrator.rs`): at
`32` asymmetric or `33` symmetric, `qmax` exceeds `i32::MAX` (the `i32` shift no longer fits);
Rust rejects widths above `30` by panicking. -/
theorem qwidth_above_overflows :
    2147483647 < qwidthMax false 32 ∧ 2147483647 < qwidthMax true 33 := by
  change (2147483647 : ℤ) < (2 : ℤ) ^ 32 - 1 ∧ (2147483647 : ℤ) < (2 : ℤ) ^ 32 - 1
  exact ⟨by norm_num, by norm_num⟩

end ProvableContracts.Autograd
