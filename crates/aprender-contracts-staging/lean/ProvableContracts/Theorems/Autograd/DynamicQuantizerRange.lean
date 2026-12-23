import Mathlib.Algebra.Order.Round
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Dynamic Quantizer Range and Round-Trip

Models `DynamicQuantizer::quantize`/`dequantize` (`nn/quantization_linear.rs`) and
`QuantObserver::compute_qparams` (`nn/quantization.rs`). Asymmetric mode shifts `[0, 2^bits - 1]`
by `2^(bits - 1)` into `i8` with unrounded `z = -lo / s`; symmetric mode uses `z = 0`.
-/

namespace ProvableContracts.Autograd

private lemma round_ge_int {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {a : ℤ} {v : ℝ} (h : (a : ℝ) ≤ v) : a ≤ R v := by
  have h1 : (a : ℝ) < ((R v + 1 : ℤ) : ℝ) := by
    rw [Int.cast_add, Int.cast_one]; linarith [(abs_le.mp (hR v)).1]
  have h2 : a < R v + 1 := Int.cast_lt.mp h1
  omega

private lemma round_le_int {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {b : ℤ} {v : ℝ} (h : v ≤ (b : ℝ)) : R v ≤ b := by
  have h1 : (R v : ℝ) < ((b + 1 : ℤ) : ℝ) := by
    rw [Int.cast_add, Int.cast_one]; linarith [(abs_le.mp (hR v)).2]
  have h2 : R v < b + 1 := Int.cast_lt.mp h1
  omega

private lemma round_int {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) (m : ℤ) :
    R (m : ℝ) = m :=
  le_antisymm (round_le_int hR le_rfl) (round_ge_int hR le_rfl)

private lemma round_half_step (v : ℝ) : |(round v : ℝ) - v| ≤ 1 / 2 := by
  rw [abs_sub_comm]; exact abs_sub_round v

private lemma pow2_le_128 {bits : ℕ} (h8 : bits ≤ 8) : (2 : ℤ) ^ (bits - 1) ≤ 128 := by
  have hN : 2 ^ (bits - 1) ≤ (128 : ℕ) := le_trans
    (Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega : bits - 1 ≤ 7))
    (by norm_num : 2 ^ 7 ≤ 128)
  have h := (Nat.cast_le (α := ℤ)).mpr hN; simp only [Nat.cast_pow, Nat.cast_ofNat] at h; exact h

/-- Asymmetric dynamic quantization stays in `[0, 2^bits - 1]`, fits in `i8` after shifting by
`2^(bits - 1)`, and has half-step roundtrip error. -/
theorem dynQuant_asym_roundtrip
    (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    (bits : ℕ) (h1 : 1 ≤ bits) (h8 : bits ≤ 8) (lo hi x s : ℝ) (hs : 0 < s)
    (hrange : hi - lo ≤ s * (2 ^ bits - 1)) (hx : lo ≤ x) (hx' : x ≤ hi) :
    let z : ℝ := -lo / s
    let r : ℤ := R (x / s + z)
    let o : ℤ := 2 ^ (bits - 1)
    (0 ≤ r ∧ r ≤ 2 ^ bits - 1) ∧ (-128 ≤ r - o ∧ r - o ≤ 127) ∧
      |(((min (max r 0) (2 ^ bits - 1) - o : ℤ) : ℝ) - (z - o)) * s - x| ≤ s / 2 := by
  intro z r o
  have hxz : x / s + z = (x - lo) / s := by dsimp [z]; ring
  have hr_lo : 0 ≤ r := round_ge_int hR (by rw [hxz, Int.cast_zero, le_div_iff₀ hs]; linarith)
  have hr_hi : r ≤ (2 : ℤ) ^ bits - 1 := round_le_int hR <| by
    rw [hxz, div_le_iff₀ hs, Int.cast_sub, Int.cast_pow, Int.cast_ofNat, Int.cast_one]
    have hcomm : ((2 : ℝ) ^ bits - 1) * s = s * ((2 : ℝ) ^ bits - 1) := mul_comm _ _
    linarith
  have ho_le : o ≤ 128 := pow2_le_128 h8
  have hpow2 : (2 : ℤ) ^ bits = 2 * o := by
    calc (2 : ℤ) ^ bits = 2 ^ ((bits - 1) + 1) :=
          congrArg ((2 : ℤ) ^ ·) (by omega : bits = bits - 1 + 1)
      _ = 2 * o := pow_succ' 2 (bits - 1)
  refine ⟨⟨hr_lo, hr_hi⟩, ⟨by omega, by omega⟩, ?_⟩
  rw [max_eq_left hr_lo, min_eq_left hr_hi]
  have hdiff :
      (((r - o : ℤ) : ℝ) - (z - (o : ℝ))) * s - x = ((r : ℝ) - (x / s + z)) * s := by
    conv_rhs => rw [sub_mul, add_mul, div_mul_cancel₀ x hs.ne']
    rw [Int.cast_sub]; ring
  rw [hdiff, abs_mul, abs_of_pos hs]
  linarith [mul_le_mul_of_nonneg_right (hR (x / s + z)) hs.le]

example :
    let z : ℝ := -(-1) / (4 / 255)
    let r : ℤ := round (1 / (4 / 255) + z)
    let o : ℤ := 2 ^ (8 - 1)
    (0 ≤ r ∧ r ≤ 2 ^ 8 - 1) ∧ (-128 ≤ r - o ∧ r - o ≤ 127) ∧
      |(((min (max r 0) (2 ^ 8 - 1) - o : ℤ) : ℝ) - (z - o)) * (4 / 255) - 1| ≤
        (4 / 255) / 2 :=
  dynQuant_asym_roundtrip round round_half_step 8 (by norm_num) (by norm_num)
    (-1) 3 1 (4 / 255) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- Symmetric dynamic quantization stays in `[-qmax, qmax]` and `i8`, with half-step error. -/
theorem dynQuant_sym_roundtrip
    (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    (bits : ℕ) (h8 : bits ≤ 8) (x s : ℝ) (qmax : ℤ)
    (hq : qmax = 2 ^ (bits - 1) - 1) (hs : 0 < s) (hx : |x| ≤ s * qmax) :
    let r := R (x / s)
    (-qmax ≤ r ∧ r ≤ qmax) ∧ (-128 ≤ r ∧ r ≤ 127) ∧
      |((min (max r (-qmax)) qmax : ℤ) : ℝ) * s - x| ≤ s / 2 := by
  intro r
  have hpow_le : (2 : ℤ) ^ (bits - 1) ≤ 128 := pow2_le_128 h8
  have hxb := abs_le.mp hx
  have hcomm : (qmax : ℝ) * s = s * (qmax : ℝ) := mul_comm _ _
  have hr_lo : -qmax ≤ r :=
    round_ge_int hR (by rw [Int.cast_neg, le_div_iff₀ hs, neg_mul]; linarith)
  have hr_hi : r ≤ qmax := round_le_int hR (by rw [div_le_iff₀ hs]; linarith)
  refine ⟨⟨hr_lo, hr_hi⟩, ⟨by omega, by omega⟩, ?_⟩
  rw [max_eq_left hr_lo, min_eq_left hr_hi]
  rw [show (r : ℝ) * s - x = ((r : ℝ) - x / s) * s by rw [sub_mul, div_mul_cancel₀ x hs.ne']]
  rw [abs_mul, abs_of_pos hs]; linarith [mul_le_mul_of_nonneg_right (hR (x / s)) hs.le]

example :
    let r := round ((1 / 2 : ℝ) / (1 / 127))
    (-(127 : ℤ) ≤ r ∧ r ≤ 127) ∧ (-128 ≤ r ∧ r ≤ 127) ∧
      |((min (max r (-127)) 127 : ℤ) : ℝ) * (1 / 127) - 1 / 2| ≤ (1 / 127) / 2 :=
  dynQuant_sym_roundtrip round round_half_step 8 (by norm_num) (1 / 2) (1 / 127) 127
    (by norm_num) (by norm_num) (by rw [abs_of_nonneg (by norm_num)]; norm_num)

/-- Without shifting into `i8`, casting `255` saturates to `127` and creates error over `2`. -/
theorem dynQuant_old_saturation_wrong (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) :
    let s : ℝ := 4 / 255; let z : ℝ := 255 / 4
    let q : ℤ := min (max (min (max (R (3 / s + z)) 0) 255) (-128)) 127
    ((q : ℝ) - z) * s = 253 / 255 ∧ 2 < |((q : ℝ) - z) * s - 3| := by
  intro s z q
  have hr : R (3 / s + z) = 255 := by
    rw [show 3 / s + z = ((255 : ℤ) : ℝ) by norm_num [s, z]]; exact round_int hR 255
  have hq : q = 127 := by dsimp only [q]; rw [hr]; decide
  rw [hq]
  refine ⟨by norm_num [s, z], ?_⟩
  rw [abs_of_neg (by norm_num [s, z])]; norm_num [s, z]

example :
    let s : ℝ := 4 / 255; let z : ℝ := 255 / 4
    let q : ℤ := min (max (min (max (round (3 / s + z)) 0) 255) (-128)) 127
    ((q : ℝ) - z) * s = 253 / 255 ∧ 2 < |((q : ℝ) - z) * s - 3| :=
  dynQuant_old_saturation_wrong round round_half_step

end ProvableContracts.Autograd
