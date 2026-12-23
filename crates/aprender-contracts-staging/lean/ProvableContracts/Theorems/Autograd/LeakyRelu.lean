import ProvableContracts.Theorems.Autograd.ElementwiseMap
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Topology.Order.Basic
import Mathlib.Tactic.Linarith

/-! # Backward step for `leaky_relu`
Proves `RightBackward` away from `0` for `Tensor::leaky_relu` (`aprender-core/src/autograd/ops/`
`activation.rs`) and `LeakyReluBackward` (`grad_fn.rs`), shows scalar non-differentiability at `0`
when `slope ≠ 1` (so taking the `slope` side at `0` is a choice when `slope ≠ 1`, not a
derivative), and refutes the pre-repair zero backward step of `nn::functional::leaky_relu`
(`nn/functional.rs`). -/

namespace ProvableContracts.Autograd

/-- Scalar Leaky ReLU `if x > 0 then x else slope * x` (`Tensor::leaky_relu` in
`crates/aprender-core/src/autograd/ops/activation.rs` and `nn::functional::leaky_relu`
in `crates/aprender-core/src/nn/functional.rs`). -/
noncomputable def leakyReluScalar (slope x : ℝ) : ℝ := if x > 0 then x else slope * x
/-- Local derivative `if x > 0 then 1 else slope` (`LeakyReluBackward` in `grad_fn.rs`). -/
noncomputable def leakyReluDeriv (slope x : ℝ) : ℝ := if x > 0 then 1 else slope

/-- Away from `0`, `leakyReluScalar slope` has derivative `leakyReluDeriv slope x`
(`LeakyReluBackward` in `crates/aprender-core/src/autograd/grad_fn.rs`). -/
theorem hasDerivAt_leakyReluScalar (slope x : ℝ) (hx : x ≠ 0) :
    HasDerivAt (leakyReluScalar slope) (leakyReluDeriv slope x) x := by
  unfold leakyReluDeriv
  rcases lt_or_gt_of_ne hx with hlt | hgt
  · rw [if_neg (not_lt.mpr hlt.le)]
    have hlin : HasDerivAt (fun t : ℝ => slope * t) slope x := by
      have h := (hasDerivAt_id x).const_mul slope; rwa [mul_one] at h
    exact hlin.congr_of_eventuallyEq (Filter.eventually_of_mem (Iio_mem_nhds hlt)
      fun _ ht => if_neg (not_lt.mpr (Set.mem_Iio.mp ht).le))
  · rw [if_pos hgt]
    exact (hasDerivAt_id x).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds hgt) fun _ ht => if_pos (Set.mem_Ioi.mp ht))
example : HasDerivAt (leakyReluScalar (1 / 100)) (leakyReluDeriv (1 / 100) (-2)) (-2) :=
  hasDerivAt_leakyReluScalar (1 / 100) (-2) (by norm_num)

/-- `Tensor::leaky_relu` (`crates/aprender-core/src/autograd/ops/activation.rs`) with
`LeakyReluBackward` (`crates/aprender-core/src/autograd/grad_fn.rs`) satisfies `RightBackward`
for every finite index type, any `slope`, and every input `x` with `x i ≠ 0` for all `i`. -/
theorem leakyRelu_rightBackward {ι : Type*} [Fintype ι] (slope : ℝ) (x : ι → ℝ)
    (hx : ∀ i, x i ≠ 0) :
    RightBackward (fun y i => if y i > 0 then y i else slope * y i)
      (fun g i => if x i > 0 then g i else g i * slope) x := by
  have h := rightBackward_elementwise (leakyReluScalar slope) (leakyReluDeriv slope) x
    (fun i => hasDerivAt_leakyReluScalar slope (x i) (hx i))
  have hbwd : (fun (g : ι → ℝ) i => g i * leakyReluDeriv slope (x i)) =
      (fun (g : ι → ℝ) i => if x i > 0 then g i else g i * slope) := by
    funext g i; unfold leakyReluDeriv
    by_cases hpos : x i > 0
    · rw [if_pos hpos, if_pos hpos, mul_one]
    · rw [if_neg hpos, if_neg hpos]
  rwa [hbwd] at h
example : RightBackward
    (fun (y : Fin 2 → ℝ) i => if y i > 0 then y i else (1 / 100) * y i)
    (fun g i => if (if i.val = 0 then (-1 : ℝ) else 2) > 0 then g i else g i * (1 / 100))
    (fun i : Fin 2 => if i.val = 0 then (-1 : ℝ) else 2) :=
  leakyRelu_rightBackward (1 / 100) _ fun i => by
    by_cases h : i.val = 0
    · rw [if_pos h]; norm_num
    · rw [if_neg h]; norm_num

/-- At `x = 0`, `LeakyReluBackward` (`crates/aprender-core/src/autograd/grad_fn.rs`) picks
the `slope` side (`0 > 0` is false); when `slope ≠ 1` this is a choice, not a derivative,
because the scalar function `leakyReluScalar slope` is not differentiable at `0`. -/
theorem leakyReluScalar_not_differentiableAt_zero (slope : ℝ) (hs : slope ≠ 1) :
    ¬ DifferentiableAt ℝ (leakyReluScalar slope) 0 := by
  intro hdiff
  have hd := hdiff.hasDerivAt; set d := deriv (leakyReluScalar slope) 0
  have hε : 0 < |1 - slope| / 2 := div_pos (abs_pos.mpr (sub_ne_zero.mpr hs.symm)) two_pos
  obtain ⟨δ, hδ, hball⟩ := Metric.tendsto_nhds_nhds.mp (hasDerivAt_iff_tendsto.mp hd) _ hε
  set t := δ / 2 with ht
  have hp : (0 : ℝ) < t := half_pos hδ; have hn : ¬ (-t > 0) := by linarith
  have h0 : leakyReluScalar slope 0 = 0 := by
    rw [leakyReluScalar, if_neg (lt_irrefl (0 : ℝ)), mul_zero]
  have h1 := hball (show dist t 0 < δ by
    rw [Real.dist_eq, sub_zero, abs_of_pos hp]; linarith [ht])
  rw [Real.dist_eq, h0, leakyReluScalar, if_pos hp] at h1
  simp only [sub_zero, smul_eq_mul, Real.norm_eq_abs] at h1
  rw [show t - t * d = t * (1 - d) by ring, abs_mul t (1 - d), abs_of_pos hp,
    inv_mul_cancel_left₀ hp.ne', abs_abs] at h1
  have h2 := hball (show dist (-t) 0 < δ by
    rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos hp]; linarith [ht])
  rw [Real.dist_eq, h0, leakyReluScalar, if_neg hn] at h2
  simp only [sub_zero, smul_eq_mul, Real.norm_eq_abs] at h2
  rw [abs_neg, show slope * -t - -t * d = t * (d - slope) by ring, abs_mul t (d - slope),
    abs_of_pos hp, inv_mul_cancel_left₀ hp.ne', abs_abs] at h2
  linarith [abs_sub_le (1 : ℝ) d slope]
example : ¬ DifferentiableAt ℝ (leakyReluScalar (1 / 100)) 0 :=
  leakyReluScalar_not_differentiableAt_zero (1 / 100) (by norm_num)

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by unfold asMap; simp
/-- Before the repair, `nn::functional::leaky_relu` (`crates/aprender-core/src/nn/functional.rs`)
recorded no backward step (gradient `0`), failing `RightBackward` on the 1-element input `1`. -/
theorem leakyRelu_zero_not_rightBackward (slope : ℝ) :
    ¬ RightBackward (fun (y : Fin 1 → ℝ) i => if y i > 0 then y i else slope * y i)
        (fun _ _ => 0) (fun _ => 1) := by
  intro hzero
  have hok := leakyRelu_rightBackward slope (fun _ : Fin 1 => (1 : ℝ)) (fun _ => one_ne_zero)
  have hv := DFunLike.congr_fun ((hok (fun _ => 1)).unique (hzero (fun _ => 1))) (fun _ => 1)
  rw [asMap_apply, asMap_apply, Fintype.sum_unique, Fintype.sum_unique] at hv
  norm_num at hv

end ProvableContracts.Autograd
