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

/-- Two right backward steps for the same operation at the same input agree everywhere. This is how
a wrong backward step is refuted. -/
theorem rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd₁ bwd₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h₁ : RightBackward F bwd₁ x) (h₂ : RightBackward F bwd₂ x) (g : κ → ℝ) (j : ι) :
    bwd₁ g j = bwd₂ g j := by
  classical
  have heval : asMap (bwd₁ g) (fun i => if i = j then 1 else 0) =
      asMap (bwd₂ g) (fun i => if i = j then 1 else 0) := by
    rw [(h₁ g).unique (h₂ g)]
  have hsum : ∀ h : ι → ℝ, ∑ i : ι, h i * (if i = j then (1 : ℝ) else 0) = h j := by
    intro _
    rw [Finset.sum_eq_single j]
    · simp
    · intro _ _ hij; simp [hij]
    · intro hj; exact absurd (Finset.mem_univ j) hj
  rw [asMap_apply, asMap_apply, hsum, hsum] at heval
  exact heval

end ProvableContracts.Autograd
