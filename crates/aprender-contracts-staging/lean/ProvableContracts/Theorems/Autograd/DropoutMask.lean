import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! # Backward step for fixed-mask dropout layers
In training mode, each dropout form draws a mask once; for that fixed mask every output entry is
`y i = m i * x i + o i` and the recorded backward step is `g i * m i`, where `m i` is the slope:
- `Dropout::forward` (`nn/dropout/mod.rs`) and `nn::functional::dropout` (`nn/functional.rs`):
  `m i ∈ {0, 1 / (1 - p)}`, `o i = 0`.
- `Dropout2d::forward` (`nn/dropout/mod.rs`): `m i` is the value for the channel of `i`, `o i = 0`.
- `DropBlock::forward` (`nn/dropout/drop_connect.rs`): `m i = mask i * norm`, `o i = 0`.
- `DropConnect::forward` and `DropConnect::apply_to_weights` (`nn/dropout/drop_connect.rs`):
  `m i ∈ {0, 1 / (1 - p)}`, `o i = 0`.
- `AlphaDropout::forward` (`nn/dropout/mod.rs`): `m i = 0`, `o i = a * alpha' + b` when dropped;
  `m i = a`, `o i = b` when kept.
`maskMap_rightBackward` holds for every slope vector `m` and offset vector `o` over `ℝ`; it
claims nothing about randomness, mask sampling, or floating-point rounding. -/

namespace ProvableContracts.Autograd

/-- Fixed-mask elementwise affine forward map `y i = m i * x i + o i` modelling training-mode
`Dropout::forward`, `nn::functional::dropout`, `Dropout2d::forward`, `DropBlock::forward`,
`DropConnect::forward`, `DropConnect::apply_to_weights`, and `AlphaDropout::forward`. -/
def maskMap {ι : Type*} (m o x : ι → ℝ) : ι → ℝ := fun i => m i * x i + o i

/-- The backward step `g i ↦ g i * m i` is `RightBackward` for `maskMap m o` at every input `x`,
slope `m`, and offset `o` (not linear when `o ≠ 0`), covering `Dropout`, `nn::functional::dropout`,
`Dropout2d`, `DropBlock`, `DropConnect`, and `AlphaDropout` for any fixed mask. -/
theorem maskMap_rightBackward {ι : Type*} [Fintype ι] (m o x : ι → ℝ) :
    RightBackward (maskMap m o) (fun g i => g i * m i) x := by
  intro g
  have hadd := (asMap (fun i => g i * m i)).hasFDerivAt.add
    (hasFDerivAt_const (∑ i, g i * o i) x)
  rw [add_zero] at hadd
  refine hadd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun y => ?_)
  change ∑ i, g i * (m i * y i + o i) = asMap (fun i => g i * m i) y + ∑ i, g i * o i
  rw [asMap_apply, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

-- Concrete affine mask (kept slope 2, dropped slope 0, non-zero offsets as in `AlphaDropout`).
example :
    RightBackward
      (maskMap (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 0)
        (fun i : Fin 2 => if i = 0 then (1 : ℝ) else -3))
      (fun g i => g i * (if i = 0 then (2 : ℝ) else 0)) 0 :=
  maskMap_rightBackward _ _ 0

/-- Recording no backward step (zero gradient, as in the pre-repair `Dropout2d`,
`DropBlock`, `DropConnect`, and `AlphaDropout` paths) violates `RightBackward` on a 2-element
mask with one kept entry (slope `2`) and one dropped entry (slope `0`). -/
theorem maskMap_zero_wrong :
    ¬ RightBackward (maskMap (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 0) 0)
      (fun _ _ => 0) 0 := by
  intro hzero
  have heq := rightBackward_unique
    (maskMap_rightBackward (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 0) 0 0)
    hzero (fun _ => 1) 0
  dsimp only at heq
  rw [if_pos (rfl : (0 : Fin 2) = 0)] at heq
  norm_num at heq

/-- Passing the arriving gradient unchanged (`g ↦ g`, ignoring the dropout mask) violates
`RightBackward` on the same 2-element mask (kept slope `2`, dropped slope `0`). -/
theorem maskMap_passthrough_wrong :
    ¬ RightBackward (maskMap (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 0) 0)
      (fun g => g) 0 := by
  intro hpass
  have heq := rightBackward_unique
    (maskMap_rightBackward (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 0) 0 0)
    hpass (fun _ => 1) 0
  dsimp only at heq
  rw [if_pos (rfl : (0 : Fin 2) = 0)] at heq
  norm_num at heq

end ProvableContracts.Autograd
