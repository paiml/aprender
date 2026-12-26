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

open Finset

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
    try constructor
    all_goals nlinarith))

/-- Unfold `RVec.sum` and close non-negativity, monotonicity, or constant-sum goals. -/
macro "pvl_rvec_sum" : tactic =>
  `(tactic| (
    unfold ProvableContracts.RVec.sum
    first
    | exact Finset.sum_nonneg (fun i _ => by solve_by_elim)
    | exact Finset.sum_le_sum (fun i _ => by solve_by_elim)
    | simp [Finset.sum_const, nsmul_eq_mul]))

/-- Close ceiling-division monotonicity and `((a + b - 1) / b) * b ≥ a` goals. -/
macro "pvl_ceil_div" : tactic =>
  `(tactic| first
    | exact Nat.div_le_div_right (by omega)
    | exact Nat.sub_add_cancel (by assumption)
    | omega)

end ProvableContracts.Tactics
