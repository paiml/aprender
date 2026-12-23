import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Linear

/-!
# Backward step for elementwise maps

Shared lemma showing that applying a differentiable scalar function `φ` to each
coordinate of a vector has backward step `g i ↦ g i * d (x i)`. Used for
elementwise operations such as `silu` in
`crates/aprender-core/src/nn/functional.rs` (via `silu_scalar` in
`crates/aprender-compute/src/activations.rs`).
-/

namespace ProvableContracts.Autograd

/-- If a scalar function `φ` has derivative `d (x i)` at each coordinate `x i`,
then applying `φ` elementwise (as in `crates/aprender-core/src/nn/functional.rs`
`silu`) has the right backward step `g i ↦ g i * d (x i)` at `x`. -/
theorem rightBackward_elementwise {ι : Type*} [Fintype ι]
    (φ d : ℝ → ℝ) (x : ι → ℝ) (hφ : ∀ i, HasDerivAt φ (d (x i)) (x i)) :
    RightBackward (fun y i => φ (y i)) (fun g i => g i * d (x i)) x := by
  intro g
  unfold asMap
  refine HasFDerivAt.fun_sum fun i _ => ?_
  have hp : HasFDerivAt (fun y : ι → ℝ => y i) (ContinuousLinearMap.proj i) x :=
    (ContinuousLinearMap.proj i : (ι → ℝ) →L[ℝ] ℝ).hasFDerivAt
  have hcomp : HasFDerivAt (fun y : ι → ℝ => φ (y i)) _ x :=
    (hφ i).hasFDerivAt.comp x hp
  have hfun : (fun y : ι → ℝ => g i * φ (y i)) = fun y => g i • φ (y i) :=
    funext fun y => (smul_eq_mul (g i) (φ (y i))).symm
  rw [hfun]
  convert hcomp.const_smul (g i) using 1
  ext v
  simp
  ring

example : RightBackward (fun (y : Fin 2 → ℝ) i => y i) (fun g i => g i * 1)
    (fun i : Fin 2 => (i : ℝ)) :=
  rightBackward_elementwise (fun t => t) (fun _ => 1) (fun i : Fin 2 => (i : ℝ))
    (fun i => hasDerivAt_id (i : ℝ))

end ProvableContracts.Autograd
