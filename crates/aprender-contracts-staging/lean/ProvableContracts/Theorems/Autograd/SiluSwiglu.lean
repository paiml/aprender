import ProvableContracts.Theorems.Autograd.ElementwiseMap
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # Backward steps for `silu` and `swiglu`
Proves `RightBackward` for `silu` and `swiglu` (`crates/aprender-core/src/nn/functional.rs`),
with scalar ops in `crates/aprender-compute/src/activations.rs`, `SiluBackward` in
`functional_backward.rs`, and `MulBackward` in `crates/aprender-core/src/autograd/grad_fn.rs`,
and refutes the pre-repair zero backward step on a 1-element input. -/

namespace ProvableContracts.Autograd

/-- `sigmoid_scalar(x) = 1 / (1 + exp(-x))` in `crates/aprender-compute/src/activations.rs`. -/
noncomputable def sigmoidScalar (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))
/-- `silu_scalar(x) = x / (1 + exp(-x))` in `crates/aprender-compute/src/activations.rs`. -/
noncomputable def siluScalar (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
/-- Derivative `s + x * s * (1 - s)` (`SiluBackward` in `functional_backward.rs`). -/
noncomputable def siluDeriv (x : ℝ) : ℝ :=
  sigmoidScalar x + x * sigmoidScalar x * (1 - sigmoidScalar x)

/-- Scalar derivative of `silu_scalar` matching `SiluBackward` in `functional_backward.rs`. -/
theorem hasDerivAt_siluScalar (x : ℝ) : HasDerivAt siluScalar (siluDeriv x) x := by
  have hne : 1 + Real.exp (-x) ≠ 0 := ne_of_gt (by positivity)
  have hden : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (Real.exp (-x) * -1) x :=
    ((Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_id x).neg).const_add 1
  convert (hasDerivAt_id x).div hden hne using 1
  unfold siluDeriv sigmoidScalar; dsimp; field_simp; ring

/-- `silu` (`crates/aprender-core/src/nn/functional.rs`) with `SiluBackward`
(`functional_backward.rs`) satisfies `RightBackward` at every input of any size. -/
theorem silu_rightBackward {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    RightBackward (fun y i => siluScalar (y i)) (fun g i => g i * siluDeriv (x i)) x :=
  rightBackward_elementwise siluScalar siluDeriv x (fun i => hasDerivAt_siluScalar (x i))

/-- Forward `swiglu(x, gate)` (`functional.rs`) on `ι ⊕ ι` (`inl` = `x`, `inr` = `gate`). -/
noncomputable def swigluFwd {ι : Type*} (y : ι ⊕ ι → ℝ) (i : ι) : ℝ :=
  y (Sum.inl i) * siluScalar (y (Sum.inr i))
/-- Backward `swiglu`: `MulBackward` (`crates/aprender-core/src/autograd/grad_fn.rs`) then
`SiluBackward` (`functional_backward.rs`). -/
noncomputable def swigluBwd {ι : Type*} (y : ι ⊕ ι → ℝ) (g : ι → ℝ) : ι ⊕ ι → ℝ
  | Sum.inl i => g i * siluScalar (y (Sum.inr i))
  | Sum.inr i => (g i * y (Sum.inl i)) * siluDeriv (y (Sum.inr i))

/-- `swiglu` (`functional.rs`) with `MulBackward` then `SiluBackward` is `RightBackward`. -/
theorem swiglu_rightBackward {ι : Type*} [Fintype ι] (y : ι ⊕ ι → ℝ) :
    RightBackward swigluFwd (swigluBwd y) y := by
  intro g
  have hmap : asMap (swigluBwd y g) = ∑ i : ι,
      (swigluBwd y g (Sum.inl i) • ContinuousLinearMap.proj (Sum.inl i) +
        swigluBwd y g (Sum.inr i) • ContinuousLinearMap.proj (Sum.inr i)) := by
    unfold asMap; rw [Fintype.sum_sum_type, ← Finset.sum_add_distrib]
  rw [hmap]
  refine HasFDerivAt.fun_sum fun i _ => ?_
  have p (k : ι ⊕ ι) : HasFDerivAt (fun z : ι ⊕ ι → ℝ => z k) (ContinuousLinearMap.proj k) y :=
    (ContinuousLinearMap.proj k : (ι ⊕ ι → ℝ) →L[ℝ] ℝ).hasFDerivAt
  have hs := (hasDerivAt_siluScalar (y (Sum.inr i))).hasFDerivAt.comp
    (f := fun z : ι ⊕ ι → ℝ => z (Sum.inr i)) y (p (Sum.inr i))
  rw [show (fun z : ι ⊕ ι → ℝ => g i * swigluFwd z i) =
      fun z => g i • (z (Sum.inl i) * siluScalar (z (Sum.inr i))) from
    funext fun z => (smul_eq_mul (g i) (swigluFwd z i)).symm]
  convert ((p (Sum.inl i)).mul hs).const_smul (g i) using 1
  ext v; simp [swigluBwd]; ring

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by unfold asMap; simp
private lemma siluDeriv_zero : siluDeriv 0 = 1 / 2 := by
  unfold siluDeriv sigmoidScalar; rw [neg_zero, Real.exp_zero]; norm_num

/-- Pre-repair `silu` recorded no backward step (zero gradient), failing `RightBackward`. -/
theorem silu_zero_not_rightBackward :
    ¬ RightBackward (fun (y : Fin 1 → ℝ) i => siluScalar (y i)) (fun _ _ => 0) (fun _ => 0) := by
  intro hzero
  have hv := DFunLike.congr_fun
    ((silu_rightBackward (ι := Fin 1) (fun _ => 0) (fun _ => 1)).unique (hzero (fun _ => 1)))
    (fun _ => 1)
  simp only [asMap_apply, Fintype.sum_unique, siluDeriv_zero] at hv; norm_num at hv

/-- Pre-repair `swiglu` recorded no backward step (zero gradient), failing `RightBackward`. -/
theorem swiglu_zero_not_rightBackward :
    ¬ RightBackward (swigluFwd (ι := Fin 1)) (fun _ _ => 0)
        (Sum.elim (fun _ => 1) (fun _ => 0)) := by
  intro hzero
  have hv := DFunLike.congr_fun
    ((swiglu_rightBackward (ι := Fin 1) (Sum.elim (fun _ => 1) (fun _ => 0)) (fun _ => 1)).unique
      (hzero (fun _ => 1)))
    (Sum.elim (fun _ => 0) (fun _ => 1))
  simp only [asMap_apply, Fintype.sum_sum_type, Fintype.sum_unique,
    swigluBwd, Sum.elim_inl, Sum.elim_inr, mul_zero, siluDeriv_zero] at hv
  norm_num at hv

end ProvableContracts.Autograd
