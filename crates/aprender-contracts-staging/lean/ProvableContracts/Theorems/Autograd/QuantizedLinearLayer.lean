import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Round
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Quantized Linear Layer Arithmetic
Models `QuantizedLinear` (`crates/aprender-core/src/nn/quantization_linear.rs`): weights stored as
`clamp(round(w / s), -qmax, qmax)` in `i8` (`s = max|w| / qmax`, `qmax = 2^(bits - 1) - 1`), bias
stored as `round(b / (ws * si))`, summed in integers, scaled by `ws * si`.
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
private lemma round_int {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) (m : ℤ) : R (m : ℝ) = m :=
  le_antisymm (round_le_int hR le_rfl) (round_ge_int hR le_rfl)
private lemma round_half_step (v : ℝ) : |(round v : ℝ) - v| ≤ 1 / 2 := by
  rw [abs_sub_comm]; exact abs_sub_round v
private lemma half_step_err {r : ℤ} {s x : ℝ} (hs : 0 < s) (h : |(r : ℝ) - x / s| ≤ 1 / 2) :
    |(r : ℝ) * s - x| ≤ s / 2 := by
  rw [show (r : ℝ) * s - x = ((r : ℝ) - x / s) * s by rw [sub_mul, div_mul_cancel₀ x hs.ne']]
  rw [abs_mul, abs_of_pos hs]; linarith [mul_le_mul_of_nonneg_right h hs.le]
private lemma sum_quant_dot {n : ℕ} (w x : Fin n → ℝ) (wq xq : Fin n → ℤ) (ws si : ℝ)
    (hw : ∀ i, w i = ws * wq i) (hx : ∀ i, x i = si * xq i) :
    (((∑ i, wq i * xq i : ℤ) : ℝ) * (ws * si)) = ∑ i, x i * w i := by
  rw [Int.cast_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Int.cast_mul, hw i, hx i]; ring

/-- Symmetric weight quantization fits in `[-qmax, qmax]` and `i8`, with half-step error. -/
theorem quantLinear_weight_roundtrip
    (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    (bits : ℕ) (h2 : 2 ≤ bits) (h8 : bits ≤ 8) (M w s : ℝ) (qmax : ℤ)
    (hq : qmax = 2 ^ (bits - 1) - 1) (hM : 0 < M) (hs : s = M / qmax) (hw : |w| ≤ M) :
    let r := R (w / s)
    (-qmax ≤ r ∧ r ≤ qmax) ∧ (-128 ≤ r ∧ r ≤ 127) ∧
      |((min (max r (-qmax)) qmax : ℤ) : ℝ) * s - w| ≤ s / 2 := by
  intro r
  have h1N : (2 : ℕ) ≤ 2 ^ (bits - 1) := le_trans (by norm_num : 2 ≤ 2 ^ 1)
    (Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega : 1 ≤ bits - 1))
  have h2N : 2 ^ (bits - 1) ≤ (128 : ℕ) := le_trans
    (Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega : bits - 1 ≤ 7))
    (by norm_num : 2 ^ 7 ≤ 128)
  have h1Z : (2 : ℤ) ≤ (2 : ℤ) ^ (bits - 1) := by
    have h := (Nat.cast_le (α := ℤ)).mpr h1N
    simp only [Nat.cast_pow, Nat.cast_ofNat] at h; exact h
  have h2Z : (2 : ℤ) ^ (bits - 1) ≤ 128 := by
    have h := (Nat.cast_le (α := ℤ)).mpr h2N
    simp only [Nat.cast_pow, Nat.cast_ofNat] at h; exact h
  have hq_pos : (0 : ℝ) < (qmax : ℝ) := Int.cast_pos.mpr (by omega)
  have hs_pos : 0 < s := by rw [hs]; exact div_pos hM hq_pos
  have hsq : (qmax : ℝ) * s = M := by rw [hs, mul_comm, div_mul_cancel₀ M hq_pos.ne']
  have hwb := abs_le.mp hw
  have hr_lo : -qmax ≤ r :=
    round_ge_int hR (by rw [Int.cast_neg, le_div_iff₀ hs_pos, neg_mul]; linarith)
  have hr_hi : r ≤ qmax := round_le_int hR (by rw [div_le_iff₀ hs_pos]; linarith)
  refine ⟨⟨hr_lo, hr_hi⟩, ⟨by omega, by omega⟩, ?_⟩
  rw [max_eq_left hr_lo, min_eq_left hr_hi]; exact half_step_err hs_pos (hR (w / s))
example : let r := round ((1 / 2 : ℝ) / (1 / 127))
    (-(127 : ℤ) ≤ r ∧ r ≤ 127) ∧ (-128 ≤ r ∧ r ≤ 127) ∧
      |((min (max r (-127)) 127 : ℤ) : ℝ) * (1 / 127) - 1 / 2| ≤ (1 / 127) / 2 :=
  quantLinear_weight_roundtrip round round_half_step 8 (by norm_num) (by norm_num) 1 (1 / 2)
    (1 / 127) 127 (by norm_num) (by norm_num) (by norm_num)
    (by rw [abs_of_nonneg (by norm_num)]; norm_num)

/-- Scaling by `M / 255` while clamping to `[-127, 127]` loses over `1.9` at `w = M = 127/32`. -/
theorem quantLinear_old_weight_range_wrong (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) :
    let M : ℝ := 127 / 32; let w : ℝ := M; let s : ℝ := M / 255
    (1.9 : ℝ) < |((min (max (R (w / s)) (-127)) 127 : ℤ) : ℝ) * s - w| := by
  intro M w s
  have hr : R (w / s) = 255 := by
    rw [show w / s = ((255 : ℤ) : ℝ) by norm_num [w, s, M]]; exact round_int hR 255
  rw [hr, show min (max (255 : ℤ) (-127)) 127 = 127 by decide, abs_of_neg (by norm_num [s, w, M])]
  norm_num [s, w, M]
example : let M : ℝ := 127 / 32; let w : ℝ := M; let s : ℝ := M / 255
    (1.9 : ℝ) < |((min (max (round (w / s)) (-127)) 127 : ℤ) : ℝ) * s - w| :=
  quantLinear_old_weight_range_wrong round round_half_step

/-- Quantized linear forward with bias scaled by `ws * si` has at most half-step error. -/
theorem quantLinear_forward_bias_halfStep (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {n : ℕ} (w x : Fin n → ℝ) (wq xq : Fin n → ℤ) (ws si b : ℝ)
    (hws : 0 < ws) (hsi : 0 < si) (hw : ∀ i, w i = ws * wq i) (hx : ∀ i, x i = si * xq i) :
    |(((∑ i, wq i * xq i) + R (b / (ws * si)) : ℤ) : ℝ) * (ws * si) -
      (∑ i, x i * w i + b)| ≤ ws * si / 2 := by
  have hrew : (((∑ i, wq i * xq i) + R (b / (ws * si)) : ℤ) : ℝ) * (ws * si) -
      (∑ i, x i * w i + b) = (R (b / (ws * si)) : ℝ) * (ws * si) - b := by
    rw [Int.cast_add, add_mul, sum_quant_dot w x wq xq ws si hw hx]; ring
  rw [hrew]; exact half_step_err (mul_pos hws hsi) (hR (b / (ws * si)))
example : |(((∑ _ : Fin 1, (2 : ℤ) * 3) + round ((1 : ℝ) / ((1 / 2) * (1 / 4))) : ℤ) : ℝ) *
      ((1 / 2) * (1 / 4)) - (∑ _ : Fin 1, (3 / 4 : ℝ) * 1 + 1)| ≤ (1 / 2) * (1 / 4) / 2 :=
  quantLinear_forward_bias_halfStep round round_half_step (fun _ => 1) (fun _ => 3 / 4)
    (fun _ => 2) (fun _ => 3) (1 / 2) (1 / 4) 1 (by norm_num) (by norm_num)
    (fun _ => by norm_num) (fun _ => by norm_num)

/-- When the bias is an integer multiple of `ws * si`, quantized linear forward is exact. -/
theorem quantLinear_forward_exact (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {n : ℕ} (w x : Fin n → ℝ) (wq xq : Fin n → ℤ) (ws si b : ℝ) (hws : 0 < ws) (hsi : 0 < si)
    (hw : ∀ i, w i = ws * wq i) (hx : ∀ i, x i = si * xq i) (m : ℤ) (hb : b = m * (ws * si)) :
    (((∑ i, wq i * xq i) + R (b / (ws * si)) : ℤ) : ℝ) * (ws * si) = ∑ i, x i * w i + b := by
  have hdiv : b / (ws * si) = (m : ℝ) := by rw [hb, mul_div_cancel_right₀ _ (mul_pos hws hsi).ne']
  rw [hdiv, round_int hR m, Int.cast_add, add_mul, sum_quant_dot w x wq xq ws si hw hx, hb]
example : (((∑ _ : Fin 1, (2 : ℤ) * 3) + round ((3 / 8 : ℝ) / ((1 / 2) * (1 / 4))) : ℤ) : ℝ) *
      ((1 / 2) * (1 / 4)) = ∑ _ : Fin 1, (3 / 4 : ℝ) * 1 + 3 / 8 :=
  quantLinear_forward_exact round round_half_step (fun _ => 1) (fun _ => 3 / 4) (fun _ => 2)
    (fun _ => 3) (1 / 2) (1 / 4) (3 / 8) (by norm_num) (by norm_num) (fun _ => by norm_num)
    (fun _ => by norm_num) 3 (by norm_num)

/-- Under the old rule storing bias as `R (b / ws)`, output is exact iff `si = 1` or `b = 0`. -/
theorem quantLinear_old_bias_exact_iff (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {n : ℕ} (w x : Fin n → ℝ) (wq xq : Fin n → ℤ) (ws si b : ℝ) (hws : 0 < ws)
    (hw : ∀ i, w i = ws * wq i) (hx : ∀ i, x i = si * xq i) (m : ℤ) (hb : b = m * ws) :
    (((∑ i, wq i * xq i) + R (b / ws) : ℤ) : ℝ) * (ws * si) = ∑ i, x i * w i + b ↔
      si = 1 ∨ b = 0 := by
  have hdiv : b / ws = (m : ℝ) := by rw [hb, mul_div_cancel_right₀ _ hws.ne']
  rw [hdiv, round_int hR m, Int.cast_add, add_mul, sum_quant_dot w x wq xq ws si hw hx,
    show (m : ℝ) * (ws * si) = b * si by rw [hb]; ring]
  constructor
  · intro h
    have hfac : b * (si - 1) = 0 := by
      have : b * (si - 1) = b * si - b := by ring
      linarith
    exact (mul_eq_zero.mp hfac).elim Or.inr fun h1 => Or.inl (by linarith)
  · rintro (rfl | rfl) <;> ring
example : (((∑ _ : Fin 1, (2 : ℤ) * 3) + round ((4 : ℝ) / 2) : ℤ) : ℝ) * (2 * 1) =
      ∑ _ : Fin 1, (3 : ℝ) * 4 + 4 ↔ (1 : ℝ) = 1 ∨ (4 : ℝ) = 0 :=
  quantLinear_old_bias_exact_iff round round_half_step (fun _ => 4) (fun _ => 3) (fun _ => 2)
    (fun _ => 3) 2 1 4 (by norm_num) (fun _ => by norm_num) (fun _ => by norm_num) 2 (by norm_num)

/-- Concrete old bias bug: at `ws = 1`, `si = 1 / 4`, `b = 4`, the result is `1`, not `4`. -/
theorem quantLinear_old_bias_wrong (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) :
    ((R (4 / 1) : ℤ) : ℝ) * (1 * (1 / 4)) = 1 ∧ ((R (4 / 1) : ℤ) : ℝ) * (1 * (1 / 4)) ≠ 4 := by
  rw [show (4 : ℝ) / 1 = ((4 : ℤ) : ℝ) by norm_num, round_int hR 4]; norm_num
example : ((round ((4 : ℝ) / 1) : ℤ) : ℝ) * (1 * (1 / 4)) = 1 ∧
      ((round ((4 : ℝ) / 1) : ℤ) : ℝ) * (1 * (1 / 4)) ≠ 4 :=
  quantLinear_old_bias_wrong round round_half_step

end ProvableContracts.Autograd
