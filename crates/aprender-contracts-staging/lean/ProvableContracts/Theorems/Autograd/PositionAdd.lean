import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Analysis.Calculus.FDeriv.Add

/-!
# Constant-table addition: positional encoding and ALiBi

Proves that passing the arriving gradient through unchanged (`bwd g = g`) is the right backward
step for adding a constant table to a tensor, modelling `PositionalEncoding`
(`add_positional_encoding`: `out[i] = x[i] + pe[i']`) and `ALiBi::apply`
(`out[i] = scores[i] + bias[i']`). Also refutes the pre-repair zero backward step.
-/

namespace ProvableContracts.Autograd

/-- Adds a constant table `c` entrywise to `x`, modelling `PositionalEncoding`
(`add_positional_encoding`: `out[i] = x[i] + pe[i']`) and `ALiBi::apply`
(`out[i] = scores[i] + bias[i']`), where the constant table lookup is folded into `c`. -/
def addConstant {ι : Type*} (c x : ι → ℝ) : ι → ℝ :=
  fun i => x i + c i

/-- Passing the arriving gradient through unchanged (`g ↦ g`) is the right backward step for
`PositionalEncoding` (`add_positional_encoding`) and `ALiBi::apply` at every input `x` and
constant table `c`. -/
theorem addConstant_rightBackward {ι : Type*} [Fintype ι] (c x : ι → ℝ) :
    RightBackward (addConstant c) (fun g => g) x := by
  intro g
  have hfun : (fun y => ∑ i, g i * addConstant c y i) =
      fun y => asMap g y + ∑ i, g i * c i := by
    funext y
    rw [asMap_apply]
    simp only [addConstant, mul_add, Finset.sum_add_distrib]
  rw [hfun]
  have h : HasFDerivAt (fun y => asMap g y + ∑ i, g i * c i) (asMap g + 0) x :=
    (asMap g).hasFDerivAt.add (hasFDerivAt_const (∑ i, g i * c i) x)
  rwa [add_zero] at h

/-- Recording no backward step (zero gradient), as `PositionalEncoding`
(`add_positional_encoding`) and `ALiBi::apply` did before the repair, violates `RightBackward`. -/
theorem addConstant_zero_wrong :
    ¬ RightBackward (addConstant (fun _ : Fin 1 => (1 : ℝ))) (fun _ _ => 0) (fun _ => 0) := by
  intro hzero
  have h := rightBackward_unique
    (addConstant_rightBackward (fun _ : Fin 1 => (1 : ℝ)) (fun _ => 0))
    hzero (fun _ => 1) 0
  exact one_ne_zero h

end ProvableContracts.Autograd
