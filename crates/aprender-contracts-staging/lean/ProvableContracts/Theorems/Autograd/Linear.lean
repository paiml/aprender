import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Linear

/-!
# Backward steps of linear operations

What every linear operation needs: how `asMap g` acts, and that a `bwd` which is the transpose of a
linear `F` is the right backward step at every input.
-/

namespace ProvableContracts.Autograd

/-- `asMap g` is the scalar product with `g`. -/
lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by
  let eval : ((ι → ℝ) →L[ℝ] ℝ) →+ ℝ :=
    { toFun := fun L => L v, map_zero' := by simp, map_add' := fun _ _ => by simp }
  have h : eval (asMap g) = ∑ j, eval (g j • ContinuousLinearMap.proj j) := by
    unfold asMap; rw [map_sum]
  exact h.trans (Finset.sum_congr rfl fun j _ => by
    change (g j • ContinuousLinearMap.proj j : (ι → ℝ) →L[ℝ] ℝ) v = g j * v j; simp)

/-- A linear operation has the right backward step when `bwd` is its transpose:
`∑ i, g i * F y i = asMap (bwd g) y` for all `g` and `y`. -/
lemma rightBackward_of_eq {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h : ∀ (g : κ → ℝ) (y : ι → ℝ), ∑ i, g i * F y i = asMap (bwd g) y) :
    RightBackward F bwd x := fun g => by
  rw [show (fun y => ∑ i, g i * F y i) = ⇑(asMap (bwd g)) from funext (h g)]
  exact (asMap (bwd g)).hasFDerivAt

end ProvableContracts.Autograd
