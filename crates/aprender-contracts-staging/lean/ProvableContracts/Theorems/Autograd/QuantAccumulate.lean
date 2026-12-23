import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum

/-!
# Quantized Linear Accumulator Bounds

Models `QuantizedLinear::bias_room`, `quantize_bias`, and `forward_quantized` in
`crates/aprender-core/src/nn/quantization_linear.rs`. Weights satisfy `|w i| ≤ 127` (clamped by
`from_float`), `i8` inputs satisfy `|x i| ≤ 128`, the dot product accumulates in order, and bias
`b` is added last with saturation to `[-2147483648, 2147483647]`. All statements are about
naturals and integers (`ℕ`, `ℤ`), not `f32`.
-/

namespace ProvableContracts.Autograd

/-- Partial integer dot-product accumulator over the first `k` features. -/
def accumPartial (w x : ℕ → ℤ) (k : ℕ) : ℤ :=
  ∑ i ∈ Finset.range k, w i * x i

private lemma accumPartial_le_mul (n : ℕ) (w x : ℕ → ℤ)
    (hw : ∀ i < n, |w i| ≤ 127) (hx : ∀ i < n, |x i| ≤ 128) {k : ℕ} (hk : k ≤ n) :
    |accumPartial w x k| ≤ (k : ℤ) * 127 * 128 := by
  unfold accumPartial
  calc |∑ i ∈ Finset.range k, w i * x i|
      ≤ ∑ i ∈ Finset.range k, |w i * x i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ Finset.range k, ((127 : ℤ) * 128) := by
        refine Finset.sum_le_sum fun i hi => ?_
        have hin : i < n := lt_of_lt_of_le (Finset.mem_range.mp hi) hk
        rw [abs_mul]
        exact mul_le_mul (hw i hin) (hx i hin) (abs_nonneg _) (by omega)
    _ = (k : ℤ) * 127 * 128 := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← mul_assoc]

/-- `QuantizedLinear::bias_room` & `forward_quantized` (`nn/quantization_linear.rs`): under `hw`
(`|w i| ≤ 127`), `hx` (`|x i| ≤ 128`), and `hn` (`n * 127 * 128 ≤ i32::MAX`), every partial sum
`k ≤ n` is at most `k * 127 * 128` and `2147483647` in magnitude. When `hn` fails, `bias_room`
panics on `assert!(n <= max_features)`; `from_float` and `i8` enforce `hw` and `hx`. -/
theorem accumPartial_bound (n : ℕ) (w x : ℕ → ℤ)
    (hw : ∀ i < n, |w i| ≤ 127) (hx : ∀ i < n, |x i| ≤ 128)
    (hn : (n : ℤ) * 127 * 128 ≤ 2147483647) :
    ∀ k ≤ n, |accumPartial w x k| ≤ (k : ℤ) * 127 * 128 ∧
      |accumPartial w x k| ≤ 2147483647 := by
  intro k hk
  have h1 := accumPartial_le_mul n w x hw hx hk
  have hkZ : (k : ℤ) ≤ (n : ℤ) := Nat.cast_le.mpr hk
  exact ⟨h1, by omega⟩
example : ∀ k ≤ 2, |accumPartial (fun _ => 3) (fun _ => -4) k| ≤ (k : ℤ) * 127 * 128 ∧
    |accumPartial (fun _ => 3) (fun _ => -4) k| ≤ 2147483647 :=
  accumPartial_bound 2 (fun _ => 3) (fun _ => -4)
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩)
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩) (by norm_num)

/-- `QuantizedLinear::quantize_bias` & `forward_quantized` (`nn/quantization_linear.rs`): under
`hw`, `hx`, and `hb` (`|b| ≤ i32::MAX - n*127*128`, which implies `n*127*128 ≤ i32::MAX`), every
partial sum and the final sum with bias `b` stay within `2147483647` in magnitude. When `hb` fails,
`bias_room` panics if `n > max_features` and `quantize_bias` panics on `assert!(|q| <= room)`. -/
theorem accumTotal_bound (n : ℕ) (w x : ℕ → ℤ) (b : ℤ)
    (hw : ∀ i < n, |w i| ≤ 127) (hx : ∀ i < n, |x i| ≤ 128)
    (hb : |b| ≤ 2147483647 - (n : ℤ) * 127 * 128) :
    (∀ k ≤ n, |accumPartial w x k| ≤ 2147483647) ∧
      |accumPartial w x n + b| ≤ 2147483647 := by
  have ⟨hb1, hb2⟩ := abs_le.mp hb
  have hn : (n : ℤ) * 127 * 128 ≤ 2147483647 := by omega
  have hpart := accumPartial_bound n w x hw hx hn
  have ⟨hf1, hf2⟩ := abs_le.mp (hpart n le_rfl).1
  exact ⟨fun k hk => (hpart k hk).2, abs_le.mpr ⟨by omega, by omega⟩⟩
example : (∀ k ≤ 2, |accumPartial (fun _ => 3) (fun _ => -4) k| ≤ 2147483647) ∧
    |accumPartial (fun _ => 3) (fun _ => -4) 2 + 100| ≤ 2147483647 :=
  accumTotal_bound 2 (fun _ => 3) (fun _ => -4) 100
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩)
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩) (abs_le.mpr ⟨by norm_num, by norm_num⟩)

/-- `QuantizedLinear::forward_quantized` (`nn/quantization_linear.rs`): under `hw`, `hx`, and
`hb` (bias within `bias_room`), the final `saturating_add(bias)` does not saturate. When `hb`
fails, `quantize_bias` panics; bypassing it lets `saturating_add` clamp to `i32::MIN`/`MAX`. -/
theorem accumSaturate_idle (n : ℕ) (w x : ℕ → ℤ) (b : ℤ)
    (hw : ∀ i < n, |w i| ≤ 127) (hx : ∀ i < n, |x i| ≤ 128)
    (hb : |b| ≤ 2147483647 - (n : ℤ) * 127 * 128) :
    max (-2147483648) (min 2147483647 (accumPartial w x n + b)) =
      accumPartial w x n + b := by
  have ⟨h1, h2⟩ := abs_le.mp (accumTotal_bound n w x b hw hx hb).2
  rw [min_eq_right h2, max_eq_right (by omega)]
example : max (-2147483648) (min 2147483647 (accumPartial (fun _ => 3) (fun _ => -4) 2 + 100)) =
    accumPartial (fun _ => 3) (fun _ => -4) 2 + 100 :=
  accumSaturate_idle 2 (fun _ => 3) (fun _ => -4) 100
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩)
    (fun _ _ => abs_le.mpr ⟨by norm_num, by norm_num⟩) (abs_le.mpr ⟨by norm_num, by norm_num⟩)

/-- `QuantizedLinear::bias_room` (`nn/quantization_linear.rs`): exact feature limit
`max_features = i32::MAX / (127 * 128) = 132104`. For `n > 132104`, `bias_room` panics. -/
theorem accumLimit_inputs (n : ℕ) :
    (n : ℤ) * 127 * 128 ≤ 2147483647 ↔ n ≤ 132104 := by
  rw [← Nat.cast_le (α := ℤ), Nat.cast_ofNat]
  constructor <;> intro h <;> omega

/-- `QuantizedLinear::bias_room` & `forward_quantized` (`nn/quantization_linear.rs`): at
`n = 132105` (one past `max_features`), valid `w, x` (`|w i| ≤ 127`, `|x i| ≤ 128`) underflow
`i32::MIN`. In Rust, `bias_room` prevents this by panicking on `assert!(n <= max_features)`. -/
theorem accumOneMore_overflows :
    ∃ w x : ℕ → ℤ, (∀ i, |w i| ≤ 127) ∧ (∀ i, |x i| ≤ 128) ∧
      accumPartial w x 132105 < -2147483648 := by
  refine ⟨fun _ => 127, fun _ => -128, fun _ => abs_le.mpr ⟨by norm_num, by norm_num⟩,
    fun _ => abs_le.mpr ⟨by norm_num, by norm_num⟩, ?_⟩
  change (∑ _i ∈ Finset.range 132105, ((127 : ℤ) * (-128))) < -2147483648
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  norm_num

end ProvableContracts.Autograd
