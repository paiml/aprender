import ProvableContracts.Theorems.Autograd.ElementwiseMap
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.Linarith

/-! # Backward step for tanh-approximation GELU
Proves `RightBackward` over `ℝ` for parameterized tanh-GELU (`geluTanhScalar c k`,
`geluTanhDeriv c k`), specialized to `c = sqrt(2 / pi)` (`aprender-core` `Tensor::gelu`,
`nn::functional::gelu`, and `GeluBackward`) and to `c = 7978846 / 10 ^ 7` (matching both sides
with the literal in `aprender-train` `GeluBackward`; the mixed pair with `trueno::gelu_scalar`'s
`sqrt(2 / pi)` forward is tested in `f32`, not proved over `ℝ`). Also proves
`7978846 / 10 ^ 7 ≠ sqrt(2 / pi)` over `ℝ` and refutes the pre-repair zero backward step of
`nn::functional::gelu`. -/

namespace ProvableContracts.Autograd

/-- Parameterized tanh-GELU forward: `0.5 * x * (1 + tanh (c * (x + k * x ^ 3)))`. -/
noncomputable def geluTanhScalar (c k x : ℝ) : ℝ :=
  0.5 * x * (1 + Real.tanh (c * (x + k * x ^ 3)))
/-- Parameterized tanh-GELU derivative matching `GeluBackward` in `aprender-core`
(`crates/aprender-core/src/autograd/grad_fn.rs`) and `aprender-train`
(`crates/aprender-train/src/autograd/ops/activations.rs`). -/
noncomputable def geluTanhDeriv (c k x : ℝ) : ℝ :=
  let z := c * (x + k * x ^ 3)
  0.5 * (1 + Real.tanh z) + 0.5 * x * (1 - Real.tanh z ^ 2) * (c * (1 + 3 * k * x ^ 2))

/-- Derivative of `Real.tanh`, derived from `sinh / cosh`: `(tanh z)' = 1 - (tanh z) ^ 2`. -/
private theorem hasDerivAt_tanh (z : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh z ^ 2) z := by
  have hne : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
  rw [show Real.tanh = fun t => Real.sinh t / Real.cosh t from funext Real.tanh_eq_sinh_div_cosh]
  convert (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hne using 1
  dsimp only; field_simp
/-- General scalar derivative of `geluTanhScalar c k` for every `c` and `k`. -/
theorem hasDerivAt_geluTanhScalar (c k x : ℝ) :
    HasDerivAt (geluTanhScalar c k) (geluTanhDeriv c k x) x := by
  have hz : HasDerivAt (fun t : ℝ => c * (t + k * t ^ 3)) (c * (1 + 3 * k * x ^ 2)) x := by
    convert ((hasDerivAt_id x).add ((hasDerivAt_pow 3 x).const_mul k)).const_mul c using 1
    norm_num; exact Or.inl (by ring)
  have ht := ((hasDerivAt_tanh (c * (x + k * x ^ 3))).comp x hz).const_add 1
  convert ((hasDerivAt_id x).const_mul 0.5).mul ht using 1
  unfold geluTanhDeriv; dsimp; ring

/-- Elementwise tanh-GELU satisfies `RightBackward` for every `c`, `k`, finite index type,
and input `x`, with no hypotheses. -/
theorem geluTanh_rightBackward {ι : Type*} [Fintype ι] (c k : ℝ) (x : ι → ℝ) :
    RightBackward (fun y i => geluTanhScalar c k (y i))
      (fun g i => g i * geluTanhDeriv c k (x i)) x :=
  rightBackward_elementwise (geluTanhScalar c k) (geluTanhDeriv c k) x
    (fun i => hasDerivAt_geluTanhScalar c k (x i))

/-- Exact constant `sqrt(2 / pi)` in `Tensor::gelu`, `GeluBackward` (`aprender-core`),
and `trueno::gelu_scalar` (`crates/aprender-compute/src/activations.rs`). -/
noncomputable def geluCoreC : ℝ := Real.sqrt (2 / Real.pi)
/-- Literal `0.7978846 = 7978846 / 10 ^ 7` in `aprender-train` (`activations.rs` `GeluBackward`). -/
noncomputable def geluTrainC : ℝ := 7978846 / 10 ^ 7
/-- Cubic coefficient `0.044715 = 44715 / 1000000` shared by core and train tanh-GELU. -/
noncomputable def geluK : ℝ := 44715 / 1000000

/-- Real-valued tanh-GELU with `c = sqrt(2 / pi)`, `k = 44715 / 1000000`, matching the formula of
`aprender-core` `Tensor::gelu` (`activation.rs`), `nn::functional::gelu`, and `GeluBackward`. -/
theorem geluCore_rightBackward {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    RightBackward (fun y i => geluTanhScalar geluCoreC geluK (y i))
      (fun g i => g i * geluTanhDeriv geluCoreC geluK (x i)) x :=
  geluTanh_rightBackward geluCoreC geluK x

/-- Over `ℝ`, the literal `geluTrainC = 7978846 / 10 ^ 7` in `aprender-train` `GeluBackward` is
not equal to `geluCoreC = sqrt(2 / pi)`. (Compares only the constants; e.g. at `x = 0`,
`geluTanhDeriv_zero` gives `1 / 2` for every `c`.) -/
theorem geluTrainC_ne_geluCoreC : geluTrainC ≠ geluCoreC := by
  intro h
  have hsq : geluTrainC ^ 2 = 2 / Real.pi := by
    rw [h, geluCoreC, Real.sq_sqrt (div_nonneg (by norm_num) Real.pi_pos.le)]
  have hmul : geluTrainC ^ 2 * Real.pi = 2 := by rw [hsq, div_mul_cancel₀ _ Real.pi_pos.ne']
  have hval : 2 < geluTrainC ^ 2 * (314159265 / 10 ^ 8 : ℝ) := by unfold geluTrainC; norm_num
  have hpi : (314159265 / 10 ^ 8 : ℝ) < Real.pi := lt_trans (by norm_num) Real.pi_gt_d20
  have hpos : (0 : ℝ) < geluTrainC ^ 2 := by unfold geluTrainC; norm_num
  linarith [mul_lt_mul_of_pos_left hpi hpos]
/-- Real-valued tanh-GELU with `c = 7978846 / 10 ^ 7` in both forward and backward
(`aprender-train` `GeluBackward` uses this literal while its forward calls `trueno::gelu_scalar`
with `sqrt(2 / pi)`; the mixed `f32` pair is tested, not proved). -/
theorem geluTrainBwd_rightBackward {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    RightBackward (fun y i => geluTanhScalar geluTrainC geluK (y i))
      (fun g i => g i * geluTanhDeriv geluTrainC geluK (x i)) x :=
  geluTanh_rightBackward geluTrainC geluK x

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by unfold asMap; simp
/-- At `x = 0`, the derivative of `geluTanhScalar c k` is `1 / 2` for every `c` and `k`. -/
theorem geluTanhDeriv_zero (c k : ℝ) : geluTanhDeriv c k 0 = 1 / 2 := by
  unfold geluTanhDeriv; dsimp
  rw [show c * (0 + k * (0 : ℝ) ^ 3) = 0 by ring,
    Real.tanh_eq_sinh_div_cosh, Real.sinh_zero, zero_div]; ring
/-- Before the repair, `nn::functional::gelu` (`crates/aprender-core/src/nn/functional.rs`)
recorded no backward step (gradient `0`), failing `RightBackward` at `x = 0` (derivative `1/2`). -/
theorem geluCore_zero_not_rightBackward :
    ¬ RightBackward (fun (y : Fin 1 → ℝ) i => geluTanhScalar geluCoreC geluK (y i))
        (fun _ _ => 0) (fun _ => 0) := by
  intro hzero
  have hok := geluCore_rightBackward (ι := Fin 1) (fun _ => 0) (fun _ => 1)
  have hv := DFunLike.congr_fun (hok.unique (hzero (fun _ => 1))) (fun _ => 1)
  rw [asMap_apply, asMap_apply, Fintype.sum_unique, Fintype.sum_unique, geluTanhDeriv_zero] at hv
  norm_num at hv

end ProvableContracts.Autograd
