import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Pow
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import ProvableContracts.Theorems.Softmax.PartitionOfUnity
import ProvableContracts.Theorems.Softmax.NonNegativity

/-!
# Softmax: the sum of the rounded output
Contract: `contracts/softmax-kernel-v1.yaml`.

Code: `softmax` and `softmax_1d` in `crates/aprender-core/src/nn/functional.rs` and `softmax_scalar`
in `crates/aprender-compute/src/blis/softmax.rs`. The exponentials are added up in f64, one after the
other; each is then multiplied by the inverse of that sum, rounded to f32.

Rounding is any function whose error is small enough: `u` for f64, `v` for f32, and `η` for an f32
result too small to keep its digits. The exponentials are taken as the f32 values they are, so their
own error does not matter here: the sum is over what the code has stored.
-/

namespace ProvableContracts.Softmax.RoundedSum

open Finset

/-- The loop `sum += f64::from(e)`: each addition is rounded by `add`. -/
def f64Sum (add : ℝ → ℝ) (e : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => add (f64Sum add e n + e n)

/-- The output: `out[i] = out[i] * inv_sum`, rounded by `mul`. -/
def scaled (mul : ℝ → ℝ) (e : ℕ → ℝ) (inv : ℝ) (i : ℕ) : ℝ := mul (e i * inv)

theorem f64Sum_nonneg {add : ℝ → ℝ} {u : ℝ} (hu : u ≤ 1)
    (hadd : ∀ x, |add x - x| ≤ u * |x|) {e : ℕ → ℝ} (he : ∀ i, 0 ≤ e i) (n : ℕ) :
    0 ≤ f64Sum add e n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    have hx : 0 ≤ f64Sum add e n + e n := add_nonneg ih (he n)
    have h := (abs_le.mp (hadd (f64Sum add e n + e n))).1
    rw [abs_of_nonneg hx] at h
    have : u * (f64Sum add e n + e n) ≤ 1 * (f64Sum add e n + e n) :=
      mul_le_mul_of_nonneg_right hu hx
    show 0 ≤ add (f64Sum add e n + e n)
    linarith

/-- After `n` rounded additions the sum lies between `(1 - u)^n` and `(1 + u)^n` times the exact
one. -/
theorem f64Sum_between {add : ℝ → ℝ} {u : ℝ} (hu0 : 0 ≤ u) (hu : u ≤ 1)
    (hadd : ∀ x, |add x - x| ≤ u * |x|) {e : ℕ → ℝ} (he : ∀ i, 0 ≤ e i) (n : ℕ) :
    (1 - u) ^ n * ∑ i ∈ range n, e i ≤ f64Sum add e n ∧
    f64Sum add e n ≤ (1 + u) ^ n * ∑ i ∈ range n, e i := by
  induction n with
  | zero => simp [f64Sum]
  | succ n ih =>
    have hs : 0 ≤ ∑ i ∈ range n, e i := Finset.sum_nonneg fun i _ => he i
    have hx : 0 ≤ f64Sum add e n + e n := add_nonneg (f64Sum_nonneg hu hadd he n) (he n)
    have h := abs_le.mp (hadd (f64Sum add e n + e n))
    rw [abs_of_nonneg hx] at h
    have hlow : (1 - u) ^ n ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have hhigh : 1 ≤ (1 + u) ^ n := one_le_pow₀ (by linarith)
    rw [Finset.sum_range_succ, pow_succ, pow_succ]
    constructor
    · calc (1 - u) ^ n * (1 - u) * (∑ i ∈ range n, e i + e n)
          = (1 - u) * ((1 - u) ^ n * ∑ i ∈ range n, e i + (1 - u) ^ n * e n) := by ring
        _ ≤ (1 - u) * (f64Sum add e n + e n) := by
            refine mul_le_mul_of_nonneg_left (add_le_add ih.1 ?_) (by linarith)
            exact mul_le_of_le_one_left (he n) hlow
        _ ≤ f64Sum add e (n + 1) := by
            show _ ≤ add (f64Sum add e n + e n)
            linarith [h.1]
    · calc f64Sum add e (n + 1) ≤ (1 + u) * (f64Sum add e n + e n) := by
            show add (f64Sum add e n + e n) ≤ _
            linarith [h.2]
        _ ≤ (1 + u) * ((1 + u) ^ n * ∑ i ∈ range n, e i + (1 + u) ^ n * e n) := by
            refine mul_le_mul_of_nonneg_left (add_le_add ih.2 ?_) (by linarith)
            exact le_mul_of_one_le_left (he n) hhigh
        _ = (1 + u) ^ n * (1 + u) * (∑ i ∈ range n, e i + e n) := by ring

/-- With `n u ≤ g < 1`, the exact sum lies between `1 - g` and `1 + 2 g` times the rounded one, for
`g` up to one half. -/
theorem exact_between {S T u g : ℝ} {n : ℕ} (hu0 : 0 ≤ u) (hg : n * u ≤ g) (hg2 : g ≤ 1 / 2)
    (hS : 0 < S) (h1 : (1 - u) ^ n * T ≤ S) (h2 : S ≤ (1 + u) ^ n * T) (hT : 0 ≤ T) (hu : u ≤ 1) :
    (1 - g) * S ≤ T ∧ T ≤ (1 + 2 * g) * S := by
  have hlow : 1 - g ≤ (1 - u) ^ n := by
    have := one_add_mul_le_pow (show (-2 : ℝ) ≤ -u by linarith) n
    rw [← sub_eq_add_neg] at this
    linarith
  have hprod : (1 - u) ^ n * (1 + u) ^ n ≤ 1 := by
    rw [← mul_pow]
    exact pow_le_one₀ (by nlinarith) (by nlinarith)
  have hg0 : 0 ≤ g := le_trans (by positivity) hg
  constructor
  · calc (1 - g) * S ≤ (1 - u) ^ n * S := mul_le_mul_of_nonneg_right hlow hS.le
      _ ≤ (1 - u) ^ n * ((1 + u) ^ n * T) :=
          mul_le_mul_of_nonneg_left h2 (pow_nonneg (by linarith) n)
      _ = (1 - u) ^ n * (1 + u) ^ n * T := by ring
      _ ≤ T := mul_le_of_le_one_left hT hprod
  · have h3 : (1 - g) * T ≤ S := (mul_le_mul_of_nonneg_right hlow hT).trans h1
    nlinarith [mul_nonneg hg0 hS.le]

/-- SM54B5-INV-004 and the sum in SM54B5-POST-002, for the numbers the code computes with. A row of
at most `2^32` entries, whose stored exponentials are not negative and have a positive sum. The f64
additions are off by at most `2^-53` of their value, the inverse of the sum by at most `2^-23`, and
the f32 products by at most `2^-24` of their value plus `2^-150`. Then the output is off from the sum
one by less than one millionth. -/
theorem rounded_output_sums_to_one {n : ℕ} (hn : n ≤ 2 ^ 31) {add mul : ℝ → ℝ} {inv : ℝ}
    {e : ℕ → ℝ} (he : ∀ i, 0 ≤ e i) (hpos : 0 < f64Sum add e n)
    (hadd : ∀ x, |add x - x| ≤ 1 / 2 ^ 53 * |x|)
    (hinv : |inv * f64Sum add e n - 1| ≤ 1 / 2 ^ 23)
    (hmul : ∀ x, |mul x - x| ≤ 1 / 2 ^ 24 * |x| + 1 / 2 ^ 150) :
    |∑ i ∈ range n, scaled mul e inv i - 1| < 1 / 10 ^ 6 := by
  set S := f64Sum add e n with hSdef
  set T := ∑ i ∈ range n, e i with hTdef
  have hT : 0 ≤ T := Finset.sum_nonneg fun i _ => he i
  have hnR : (n : ℝ) ≤ 2 ^ 31 := by exact_mod_cast hn
  obtain ⟨h1, h2⟩ := f64Sum_between (by positivity) (by norm_num) hadd he n
  obtain ⟨hlo, hhi⟩ := exact_between (n := n) (u := 1 / 2 ^ 53) (g := 1 / 2 ^ 22) (by positivity)
    (by linarith [mul_le_mul_of_nonneg_right hnR (show (0 : ℝ) ≤ 1 / 2 ^ 53 by positivity)])
    (by norm_num) hpos h1 h2 hT (by norm_num)
  -- the exact product of the exact sum and the inverse
  have hi := abs_le.mp hinv
  have hinv0 : 0 ≤ inv := by
    by_contra hneg
    have : inv * S < 0 := mul_neg_of_neg_of_pos (not_le.mp hneg) hpos
    linarith [hi.1, show (1 : ℝ) / 2 ^ 23 < 1 by norm_num]
  have hTi1 : (1 - 1 / 2 ^ 22) * (inv * S) ≤ T * inv := by
    calc _ = (1 - 1 / 2 ^ 22) * S * inv := by ring
      _ ≤ T * inv := mul_le_mul_of_nonneg_right hlo hinv0
  have hTi2 : T * inv ≤ (1 + 2 * (1 / 2 ^ 22)) * (inv * S) := by
    calc T * inv ≤ (1 + 2 * (1 / 2 ^ 22)) * S * inv := mul_le_mul_of_nonneg_right hhi hinv0
      _ = _ := by ring
  -- the rounding of the products
  have hr : |∑ i ∈ range n, scaled mul e inv i - T * inv| ≤
      1 / 2 ^ 24 * (T * inv) + n * (1 / 2 ^ 150) := by
    rw [hTdef, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ i ∈ range n, |scaled mul e inv i - e i * inv|
        ≤ ∑ i ∈ range n, (1 / 2 ^ 24 * (e i * inv) + 1 / 2 ^ 150) := by
          refine Finset.sum_le_sum fun i _ => ?_
          have := hmul (e i * inv)
          rwa [abs_of_nonneg (mul_nonneg (he i) hinv0)] at this
      _ = _ := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, card_range, nsmul_eq_mul]
  have hη : (n : ℝ) * (1 / 2 ^ 150) ≤ 1 / 2 ^ 100 := by
    calc (n : ℝ) * (1 / 2 ^ 150) ≤ 2 ^ 31 * (1 / 2 ^ 150) :=
          mul_le_mul_of_nonneg_right hnR (by positivity)
      _ ≤ 1 / 2 ^ 100 := by norm_num
  have hr' := abs_le.mp hr
  rw [abs_lt]
  norm_num at *
  constructor <;> linarith [hi.1, hi.2, hr'.1, hr'.2]

/-- SM54B5-POST-002. In exact arithmetic every output lies above 0 and is at most 1, and the outputs
sum to one. For the numbers the code computes with, under the assumptions of
`rounded_output_sums_to_one` and a rounding that keeps a sign, no output is negative or above
`1 + 10^-6`, and the sum is off from one by less than `10^-6`. -/
theorem a_distribution_up_to_rounding :
    (∀ (n : ℕ) (x : RVec (n + 1)),
      (∀ i, 0 < softmax x i ∧ softmax x i ≤ 1) ∧ ∑ i, softmax x i = 1) ∧
    (∀ (n : ℕ), n ≤ 2 ^ 31 → ∀ (add mul : ℝ → ℝ) (inv : ℝ) (e : ℕ → ℝ), (∀ i, 0 ≤ e i) →
      0 < f64Sum add e n → 0 ≤ inv → (∀ x, 0 ≤ x → 0 ≤ mul x) →
      (∀ x, |add x - x| ≤ 1 / 2 ^ 53 * |x|) → |inv * f64Sum add e n - 1| ≤ 1 / 2 ^ 23 →
      (∀ x, |mul x - x| ≤ 1 / 2 ^ 24 * |x| + 1 / 2 ^ 150) →
      (∀ i < n, 0 ≤ scaled mul e inv i ∧ scaled mul e inv i ≤ 1 + 1 / 10 ^ 6) ∧
        |∑ i ∈ range n, scaled mul e inv i - 1| < 1 / 10 ^ 6) := by
  constructor
  · intro n x
    refine ⟨fun i => ⟨softmax_pos x i, ?_⟩, partition_of_unity x⟩
    rw [← partition_of_unity x]
    exact Finset.single_le_sum (f := softmax x) (fun k _ => (softmax_pos x k).le)
      (Finset.mem_univ i)
  · intro n hn add mul inv e he hpos hinv0 hsign hadd hinv hmul
    have hsum := rounded_output_sums_to_one hn he hpos hadd hinv hmul
    have h0 : ∀ i, 0 ≤ scaled mul e inv i := fun i => hsign _ (mul_nonneg (he i) hinv0)
    refine ⟨fun i hi => ⟨h0 i, ?_⟩, hsum⟩
    have h1 := Finset.single_le_sum (f := scaled mul e inv) (fun k _ => h0 k)
      (Finset.mem_range.mpr hi)
    linarith [(abs_lt.mp hsum).2]

end ProvableContracts.Softmax.RoundedSum
