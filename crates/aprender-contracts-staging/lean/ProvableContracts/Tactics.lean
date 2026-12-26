import ProvableContracts.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# ProvableContracts — Shared Tactic Prelude

Reusable tactic macros for recurring contract obligations (clamping,
ratios, convex combinations, finite-vector sums, and ceiling division).
Expands directly into kernel-checked Mathlib proof terms inside calling
theorem modules, with zero `sorry` and standard kernel axioms only.
-/

namespace ProvableContracts.Tactics

/-- Close clamping goals of the form `min hi (max lo x) ≤ hi`,
`lo ≤ min hi (max lo x)`, or their conjunction (given `lo ≤ hi` in context). -/
macro "pvl_clamp" : tactic =>
  `(tactic| first
    | exact min_le_left _ _
    | exact le_min (by assumption) (le_max_left _ _)
    | exact ⟨le_min (by assumption) (le_max_left _ _), min_le_left _ _⟩)

/-- Close ratio and contraction bounds (`0 ≤ a / b`, `a / b ≤ 1`, `x * r ≤ x`). -/
macro "pvl_ratio" : tactic =>
  `(tactic| first
    | exact div_nonneg (by assumption) (le_of_lt (by assumption))
    | exact (div_le_one (by assumption)).2 (by assumption)
    | exact mul_le_of_le_one_right (by assumption) (by assumption)
    | positivity)

/-- Close convex-combination bounds `lo ≤ w * a + (1 - w) * b ∧ ... ≤ hi`. -/
macro "pvl_weighted_bounds" : tactic =>
  `(tactic| (
    try apply And.intro
    all_goals nlinarith))

/-- Unfold `RVec.sum` and close non-negativity, monotonicity, or constant-sum goals. -/
macro "pvl_rvec_sum" : tactic =>
  `(tactic| (
    unfold ProvableContracts.RVec.sum
    first
    | exact Finset.sum_nonneg (fun i _ => by solve_by_elim)
    | exact Finset.sum_le_sum (fun i _ => by solve_by_elim)
    | (simp [Finset.sum_const, nsmul_eq_mul]; done)))

/-- Close ceiling-division monotonicity and `((a + b - 1) / b) * b ≥ a` goals. -/
macro "pvl_ceil_div" : tactic =>
  `(tactic| first
    | exact Nat.div_le_div_right (by omega)
    | (have h_ceil : ∀ x y : ℕ, 0 < y → x ≤ ((x + y - 1) / y) * y := fun x y hy => by
         have hlt := Nat.lt_div_mul_add (a := x + y - 1) hy
         omega
       exact h_ceil _ _ (by omega))
    | (have h_ceil : ∀ x y : ℕ, 0 < y → x ≤ y * ((x + y - 1) / y) := fun x y hy => by
         have hlt := Nat.lt_div_mul_add (a := x + y - 1) hy
         rw [Nat.mul_comm]
         omega
       exact h_ceil _ _ (by omega))
    | omega)

/-! Anonymous smoke tests: elaborate and kernel-check every macro branch without
    adding named `theorem`/`lemma` constants to the environment. -/

example (lo hi x : ℝ) : min hi (max lo x) ≤ hi := by pvl_clamp
example (lo hi x : ℝ) (h : lo ≤ hi) : lo ≤ min hi (max lo x) := by pvl_clamp
example (lo hi x : ℝ) (h : lo ≤ hi) :
    lo ≤ min hi (max lo x) ∧ min hi (max lo x) ≤ hi := by pvl_clamp

example (a b : ℝ) (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by pvl_ratio
example (a b : ℝ) (hb : 0 < b) (hab : a ≤ b) : a / b ≤ 1 := by pvl_ratio
example (x r : ℝ) (hx : 0 ≤ x) (hr : r ≤ 1) : x * r ≤ x := by pvl_ratio
example (a b : ℝ) : 0 ≤ a ^ 2 + b ^ 2 := by pvl_ratio

example (lo hi a b w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1)
    (ha0 : lo ≤ a) (ha1 : a ≤ hi) (hb0 : lo ≤ b) (hb1 : b ≤ hi) :
    lo ≤ w * a + (1 - w) * b ∧ w * a + (1 - w) * b ≤ hi := by pvl_weighted_bounds
example (a b : ℕ) : a ≤ a + b := by pvl_weighted_bounds

example {n : ℕ} (v : RVec n) (hv : ∀ i, 0 ≤ v i) : 0 ≤ RVec.sum v := by pvl_rvec_sum
example {n : ℕ} (u v : RVec n) (h : ∀ i, u i ≤ v i) : RVec.sum u ≤ RVec.sum v := by pvl_rvec_sum
example {n : ℕ} (c : ℝ) : RVec.sum (fun _ : Fin n => c) = (n : ℝ) * c := by pvl_rvec_sum

example (a b c : ℕ) (h : a ≤ c) : (a + b - 1) / b ≤ (c + b - 1) / b := by pvl_ceil_div
example (a b : ℕ) (hb : 0 < b) : ((a + b - 1) / b) * b ≥ a := by pvl_ceil_div
example (a b : ℕ) (hb : 0 < b) : b * ((a + b - 1) / b) ≥ a := by pvl_ceil_div
example (a : ℕ) : (a + 3) / 4 ≤ a + 1 := by pvl_ceil_div

end ProvableContracts.Tactics
