import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Data.List.FinRange

/-!
# Gradients: what a backward step and a backward pass have to do

Two notions. `RightBackward` says when the backward step of one operation is right. `pass` is the
order in which a tape runs those steps: every step once, the newest value first.

The definitions are about real numbers. The code computes with floats and is tied to them by tests.
-/

namespace ProvableContracts.Autograd

section Step

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- A gradient as a linear map: `v ↦ ∑ j, g j * v j`. -/
noncomputable def asMap (g : ι → ℝ) : (ι → ℝ) →L[ℝ] ℝ :=
  ∑ j, g j • ContinuousLinearMap.proj j

/-- `bwd` is the right backward step of the operation `F` at the input `x`: for every gradient `g`
that arrives on the result, `bwd g` is the gradient of `y ↦ ∑ i, g i * F y i` at `x`.
An operation with two inputs is a function on a sum type, `F : (ι₁ ⊕ ι₂ → ℝ) → κ → ℝ`. -/
def RightBackward (F : (ι → ℝ) → κ → ℝ) (bwd : (κ → ℝ) → ι → ℝ) (x : ι → ℝ) : Prop :=
  ∀ g : κ → ℝ, HasFDerivAt (fun y => ∑ i, g i * F y i) (asMap (bwd g)) x

end Step

section Tape

variable {n : ℕ}

/-- `J k j` is the derivative of the operation that made value `k` by value `j`.
An operation only reads values that were made before its own result. -/
def Older (J : Fin n → Fin n → ℝ) : Prop := ∀ k j, k ≤ j → J k j = 0

/-- One backward step: value `k` hands what has arrived on it to the values it was made from. -/
def step (J : Fin n → Fin n → ℝ) (g : Fin n → ℝ) (k : Fin n) : Fin n → ℝ :=
  fun j => g j + g k * J k j

/-- The pass: every step once, the newest value first. -/
def pass (J : Fin n → Fin n → ℝ) (seed : Fin n → ℝ) : Fin n → ℝ :=
  (List.finRange n).reverse.foldl (step J) seed

end Tape

end ProvableContracts.Autograd
