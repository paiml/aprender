import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Softmax along the axis that was asked for
Contract: `contracts/nn-softmax-dim-v1.yaml`.

Code: `Softmax::forward` in `crates/aprender-core/src/nn/activation.rs`. It takes the last axis
directly. For axis 0 of a matrix it transposes, takes the last axis, and transposes back. Any other
request panics; that is `none` here.

The softmax of one row is a parameter `f`, so what is said about the axis holds for the f32 kernel
too. `RoundedSum.lean` bounds the sum of its output.
-/

namespace ProvableContracts.Softmax.ChosenAxis

open Finset

/-- A function on rows of any length. -/
abbrev RowFn := ∀ n : ℕ, (Fin n → ℝ) → Fin n → ℝ

/-- `if self.dim < 0 { ndim + self.dim } else { self.dim }`. -/
def resolvedAxis (ndim dim : ℤ) : ℤ := if dim < 0 then ndim + dim else dim

/-- The kernel on the last axis of a matrix: each row by itself. -/
def onRows (f : RowFn) {R C : ℕ} (x : Fin R → Fin C → ℝ) : Fin R → Fin C → ℝ := fun r => f C (x r)

/-- `transpose`. -/
def flipped {R C : ℕ} (x : Fin R → Fin C → ℝ) : Fin C → Fin R → ℝ := fun c r => x r c

/-- `Softmax::new(dim).forward(x)` for a matrix. -/
def forwardMatrix (f : RowFn) (dim : ℤ) {R C : ℕ} (x : Fin R → Fin C → ℝ) :
    Option (Fin R → Fin C → ℝ) :=
  if resolvedAxis 2 dim = 1 then some (onRows f x)
  else if resolvedAxis 2 dim = 0 then some (flipped (onRows f (flipped x)))
  else none

/-- Softmax of one row over the reals. -/
noncomputable def rowSoftmax : RowFn := fun _ v i => Real.exp (v i) / ∑ j, Real.exp (v j)

/-- NSD-POST-001. For axis 0 entry `(r, c)` is the row function of column `c` at `r`. So if the
outputs of the row function sum to one up to `ε`, every column of the result does. -/
theorem columns_sum_to_one (f : RowFn) {R C : ℕ} (x : Fin R → Fin C → ℝ) :
    ∃ y, forwardMatrix f 0 x = some y ∧ (∀ r c, y r c = f R (fun k => x k c) r) ∧
      ∀ ε : ℝ, (∀ v : Fin R → ℝ, |∑ i, f R v i - 1| < ε) → ∀ c, |∑ r, y r c - 1| < ε :=
  ⟨flipped (onRows f (flipped x)), by simp [forwardMatrix, resolvedAxis], fun _ _ => rfl,
    fun _ h c => h fun k => x k c⟩

/-- NSD-INV-003. The last axis is reached by `-1` and by `ndim - 1`, for any number of axes, and for
a matrix both give the kernel on each row. -/
theorem last_axis_is_the_row_kernel :
    (∀ ndim : ℤ, 1 ≤ ndim → resolvedAxis ndim (-1) = ndim - 1 ∧
      resolvedAxis ndim (ndim - 1) = ndim - 1) ∧
    (∀ (f : RowFn) {R C : ℕ} (x : Fin R → Fin C → ℝ),
      forwardMatrix f (-1) x = some (onRows f x) ∧ forwardMatrix f 1 x = some (onRows f x)) := by
  refine ⟨fun ndim h => ⟨by simp [resolvedAxis]; omega, ?_⟩, fun f R C x => ?_⟩
  · simp only [resolvedAxis]
    split <;> omega
  · simp [forwardMatrix, resolvedAxis]

/-- `[[1, 2], [3, 4]]`. -/
def sample : Fin 2 → Fin 2 → ℝ := ![![1, 2], ![3, 4]]

/-- NSD-CLS-002. For `[[1, 2], [3, 4]]` axis 0 gives `1 / (1 + e^2)`, about 0.1192, in the first
place, and the last axis gives `1 / (1 + e)`, about 0.2689. -/
theorem the_axis_is_told_apart :
    ∃ y z, forwardMatrix rowSoftmax 0 sample = some y ∧ forwardMatrix rowSoftmax 1 sample = some z ∧
      |y 0 0 - 0.1192| < 0.0001 ∧ |z 0 0 - 0.2689| < 0.0001 := by
  refine ⟨_, _, by simp [forwardMatrix, resolvedAxis]; rfl,
    by simp [forwardMatrix, resolvedAxis]; rfl, ?_, ?_⟩
  · have hv : flipped (onRows rowSoftmax (flipped sample)) 0 0 =
        1 / (1 + Real.exp 1 * Real.exp 1) := by
      simp only [flipped, onRows, rowSoftmax, sample, Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [show (3 : ℝ) = 1 + (1 + 1) by norm_num, Real.exp_add 1 (1 + 1), Real.exp_add 1 1]
      field_simp
    have h1 := Real.exp_one_gt_d9
    have h2 := Real.exp_one_lt_d9
    have h3 : 7.389 < Real.exp 1 * Real.exp 1 := by nlinarith
    have h4 : Real.exp 1 * Real.exp 1 < 7.3891 := by nlinarith
    rw [hv, abs_lt]
    constructor
    · rw [lt_sub_iff_add_lt, lt_div_iff₀ (by positivity)]
      nlinarith
    · rw [sub_lt_iff_lt_add, div_lt_iff₀ (by positivity)]
      nlinarith
  · have hv : onRows rowSoftmax sample 0 0 = 1 / (1 + Real.exp 1) := by
      simp only [onRows, rowSoftmax, sample, Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add 1 1]
      field_simp
    have h1 := Real.exp_one_gt_d9
    have h2 := Real.exp_one_lt_d9
    rw [hv, abs_lt]
    constructor
    · rw [lt_sub_iff_add_lt, lt_div_iff₀ (by positivity)]
      nlinarith
    · rw [sub_lt_iff_lt_add, div_lt_iff₀ (by positivity)]
      nlinarith

end ProvableContracts.Softmax.ChosenAxis
