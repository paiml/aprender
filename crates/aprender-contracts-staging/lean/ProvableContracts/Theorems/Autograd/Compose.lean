import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Tactic.NormNum

/-!
# Composing backward steps

Rules for composing `RightBackward` steps and counterexamples for three wrong forms: one (a step
run once per path) is repaired in the code; the other two (the current `PredictionGrad::backward`
loss step, and `LinearProbe::forward` with no backward step) are still in the code.
The theorems are about real numbers; floats and the fact that the Rust code computes these
formulas are tested, not proved.
-/

namespace ProvableContracts.Autograd

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

private lemma asMap_apply (g v : ι → ℝ) : asMap g v = ∑ j, g j * v j := by simp [asMap]
private lemma asMap_injective {g₁ g₂ : ι → ℝ} (h : asMap g₁ = asMap g₂) : g₁ = g₂ := by
  classical
  funext j
  simpa [asMap_apply, Pi.single_apply] using congrArg (fun L => L (Pi.single j 1)) h
private lemma rightBackward_id (x : ι → ℝ) :
    RightBackward (fun y => y) (fun g => g) x := fun g => by
  convert (asMap g).hasFDerivAt using 1; funext y; exact (asMap_apply g y).symm

/-- Scaling an operation's output by `c` scales the arriving gradient by `c`:
`ScaleBackward::backward` in `crates/aprender-train/src/autograd/ops/basic.rs`. -/
theorem rightBackward_const_mul {F : (ι → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h : RightBackward F bwd x) (c : ℝ) :
    RightBackward (fun y i => c * F y i) (fun g => bwd (fun i => c * g i)) x := fun g => by
  convert h (fun i => c * g i) using 1
  funext y; exact Finset.sum_congr rfl fun i _ => by rw [← mul_assoc, mul_comm (g i) c]
example : RightBackward (fun (y : Fin 1 → ℝ) i => 4 * y i) (fun g i => 4 * g i) (fun _ => 2) :=
  rightBackward_const_mul (rightBackward_id (fun _ : Fin 1 => 2)) 4

/-- Evaluating a right backward step on unit vector `i` gives the derivative of output `i`. -/
theorem rightBackward_hasFDerivAt [DecidableEq κ] {F : (ι → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι → ℝ}
    {x : ι → ℝ} (h : RightBackward F bwd x) (i : κ) :
    HasFDerivAt (fun y => F y i) (asMap (bwd (Pi.single i 1))) x := by
  convert h (Pi.single i 1) using 1; funext y; simp [Pi.single_apply]
example : HasFDerivAt (fun y : Fin 1 → ℝ => 2 * y 0)
    (asMap (fun j => 2 * (Pi.single 0 1 : Fin 1 → ℝ) j)) (fun _ => 5) :=
  rightBackward_hasFDerivAt (rightBackward_const_mul (rightBackward_id (fun _ : Fin 1 => 5)) 2) 0

/-- Chain rule for blocks from single operations (`crates/aprender-train/src/autograd/backward.rs`,
where each step runs after all users of its result). -/
theorem rightBackward_comp {μ : Type*} [Fintype μ] {F : (ι → ℝ) → κ → ℝ} {G : (κ → ℝ) → μ → ℝ}
    {bF : (κ → ℝ) → ι → ℝ} {bG : (μ → ℝ) → κ → ℝ} {x : ι → ℝ}
    (hF : RightBackward F bF x) (hG : RightBackward G bG (F x)) :
    RightBackward (fun y => G (F y)) (fun g => bF (bG g)) x := fun g => by
  classical
  have hF' := hasFDerivAt_pi.mpr fun j => rightBackward_hasFDerivAt hF j
  have hlin := (asMap (bG g)).hasFDerivAt.comp x hF'
  have heq : (asMap (bG g) ∘ F) = fun y => ∑ j, bG g j * F y j := funext fun y => asMap_apply _ _
  rw [heq] at hlin
  have hcomp := (hG g).comp x hF'
  rwa [hlin.unique (hF (bG g))] at hcomp
example : RightBackward (fun (y : Fin 1 → ℝ) i => 3 * (2 * y i))
    (fun g j => 2 * (3 * g j)) (fun _ => 1) :=
  rightBackward_comp (rightBackward_const_mul (rightBackward_id (fun _ : Fin 1 => 1)) 2)
    (rightBackward_const_mul (rightBackward_id _) 3)

/-- Adding two paths from the same input adds their backward steps: `AddBackward::backward` in
`crates/aprender-train/src/autograd/ops/basic.rs` and `Tensor::accumulate_grad` in
`crates/aprender-train/src/autograd/tensor.rs`. -/
theorem rightBackward_add {F G : (ι → ℝ) → κ → ℝ} {bF bG : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (hF : RightBackward F bF x) (hG : RightBackward G bG x) :
    RightBackward (fun y i => F y i + G y i) (fun g => bF g + bG g) x := fun g => by
  convert (hF g).add (hG g) using 1
  · funext y; simp [mul_add, Finset.sum_add_distrib]
  · ext v; simp [asMap_apply, add_mul, Finset.sum_add_distrib]
example : RightBackward (fun (y : Fin 1 → ℝ) i => 2 * y i + 5 * y i)
    (fun g => (fun i => 2 * g i) + fun i => 5 * g i) (fun _ => 1) :=
  rightBackward_add (rightBackward_const_mul (rightBackward_id (fun _ : Fin 1 => 1)) 2)
    (rightBackward_const_mul (rightBackward_id _) 5)

/-- Old recursion before numbered steps gave 12 instead of 6 on `v = 3 * x`, `out = v + v`;
`Step::backward` and `pass` in `crates/aprender-train/src/autograd/backward.rs` run each once. -/
theorem runOnEachPath_wrong (x : Fin 1 → ℝ) :
    let v : (Fin 1 → ℝ) → Fin 1 → ℝ := fun y j => 3 * y j
    let out : (Fin 1 → ℝ) → Fin 1 → ℝ := fun y j => v y j + v y j
    let bF : (Fin 1 → ℝ) → Fin 1 → ℝ := fun g j => 3 * g j
    let oldStep : (Fin 1 → ℝ) → Fin 1 → ℝ := fun g => bF (g + g) + bF (g + g)
    oldStep (fun _ => 1) 0 = 12 ∧ RightBackward out (fun g => bF g + bF g) x ∧
      (bF (fun _ => 1) + bF (fun _ => 1)) 0 = 6 ∧ ¬ RightBackward out oldStep x := by
  intro v out bF oldStep
  have h12 : oldStep (fun _ => 1) 0 = 12 := by simp only [oldStep, bF, Pi.add_apply]; norm_num
  have h3 := rightBackward_const_mul (rightBackward_id x) 3
  have hR : RightBackward out (fun g => bF g + bF g) x := rightBackward_add h3 h3
  have h6 : (bF (fun _ => 1) + bF (fun _ => 1)) 0 = 6 := by simp only [bF, Pi.add_apply]; norm_num
  refine ⟨h12, hR, h6, fun hO => ?_⟩
  have heq := congrFun (asMap_injective ((hR (fun _ => 1)).unique (hO (fun _ => 1)))) 0
  dsimp only at heq; rw [h6, h12] at heq; norm_num at heq

private lemma hasFDerivAt_sq_three :
    HasFDerivAt (fun y : Fin 1 → ℝ => y 0 ^ 2) (asMap (fun _ => 6)) (fun _ => 3) := by
  let p : (Fin 1 → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj 0
  have hp : HasFDerivAt p p (fun _ => 3) := p.hasFDerivAt
  convert hp.mul hp using 1
  · funext y; simp [p, sq]
  · ext v; rw [asMap_apply, Fintype.sum_unique]; simp [p]
    rw [← add_mul, show (3 : ℝ) + 3 = 6 by norm_num]

/-- A loss step multiplies `grad` by what arrived on the loss: what `PredictionGrad::backward` in
`crates/aprender-train/src/train/loss/prediction_grad.rs` must compute. -/
theorem rightBackward_loss {l : (ι → ℝ) → ℝ} {grad x : ι → ℝ}
    (hl : HasFDerivAt l (asMap grad) x) :
    RightBackward (fun y (_ : Unit) => l y) (fun g j => g () * grad j) x := fun g => by
  convert hl.const_smul (g ()) using 1
  · funext y; rw [Fintype.sum_unique, Pi.smul_apply, smul_eq_mul]
  · ext v; simp [asMap_apply, Finset.mul_sum, mul_assoc]
example : RightBackward (fun (y : Fin 1 → ℝ) (_ : Unit) => y 0 ^ 2)
    (fun g _ => g () * 6) (fun _ => 3) := rightBackward_loss hasFDerivAt_sq_three

/-- Adding `grad` without reading what arrived on the loss is wrong for `grad ≠ 0`. The current
`PredictionGrad::backward` (`crates/aprender-train/src/train/loss/prediction_grad.rs`) does this;
no repair is part of this change. -/
theorem handOnGrad_wrong {l : (ι → ℝ) → ℝ} {grad x : ι → ℝ}
    (hl : HasFDerivAt l (asMap grad) x) (hgrad : grad ≠ 0) :
    ¬ RightBackward (fun y (_ : Unit) => l y) (fun _ => grad) x := fun h => by
  have heq := asMap_injective (((rightBackward_loss hl) 0).unique (h 0))
  apply hgrad; funext j; simpa using (congrFun heq j).symm
example : ¬ RightBackward (fun (y : Fin 1 → ℝ) (_ : Unit) => y 0 ^ 2)
    (fun _ _ => 6) (fun _ => 3) :=
  handOnGrad_wrong hasFDerivAt_sq_three fun h => absurd (congrFun h 0) (by norm_num)

/-- Scaling a loss by `c ≠ 1` exposes the current `PredictionGrad::backward` bug in
`crates/aprender-train/src/train/loss/prediction_grad.rs`: `0.1 * loss` trains like `loss` today
(no repair is part of this change). -/
theorem handOnGrad_scaled_wrong {l : (ι → ℝ) → ℝ} {grad x : ι → ℝ} {c : ℝ}
    (hl : HasFDerivAt l (asMap grad) x) (hgrad : grad ≠ 0) (hc : c ≠ 1) :
    ¬ RightBackward (fun y (_ : Unit) => c * l y) (fun _ => grad) x ∧
      RightBackward (fun y (_ : Unit) => c * l y) (fun g j => c * g () * grad j) x := by
  have hR := rightBackward_const_mul (rightBackward_loss hl) c
  refine ⟨fun h => ?_, hR⟩
  have heq := asMap_injective ((hR (fun _ => 1)).unique (h (fun _ => 1)))
  apply hgrad; funext j
  have h1 : (c - 1) * grad j = 0 := by
    rw [sub_mul, one_mul, sub_eq_zero]; simpa using congrFun heq j
  exact (mul_eq_zero.mp h1).resolve_left (sub_ne_zero.mpr hc)
example : let f := fun (y : Fin 1 → ℝ) (_ : Unit) => (1 / 10 : ℝ) * y 0 ^ 2
    ¬ RightBackward f (fun _ _ => 6) (fun _ => 3) ∧
    RightBackward f (fun g _ => (1 / 10 : ℝ) * g () * 6) (fun _ => 3) :=
  handOnGrad_scaled_wrong hasFDerivAt_sq_three
    (fun h => absurd (congrFun h 0) (by norm_num)) (by norm_num)

/-- Freezing the right input keeps the left slice right: `requires_grad` checks in
`AddBackward::backward` (`crates/aprender-train/src/autograd/ops/basic.rs`). -/
theorem rightBackward_fix_inr {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]
    {F : (ι₁ ⊕ ι₂ → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι₁ ⊕ ι₂ → ℝ} {a : ι₁ → ℝ} {b : ι₂ → ℝ}
    (h : RightBackward F bwd (Sum.elim a b)) :
    RightBackward (fun u => F (Sum.elim u b)) (fun g j => bwd g (Sum.inl j)) a := by
  have hE : RightBackward (fun u => Sum.elim u b) (fun g j => g (Sum.inl j)) a := fun g => by
    convert (asMap (fun j => g (Sum.inl j))).hasFDerivAt.add_const
      (∑ k, g (Sum.inr k) * b k) using 1
    funext u; simp [Fintype.sum_sum_type, asMap_apply]
  exact rightBackward_comp hE h
example : RightBackward (fun u : Fin 1 → ℝ => Sum.elim u (fun _ : Fin 1 => (5 : ℝ)))
    (fun g j => g (Sum.inl j)) (fun _ => 2) :=
  rightBackward_fix_inr (rightBackward_id (Sum.elim (fun _ : Fin 1 => (2 : ℝ)) (fun _ => 5)))

/-- Freezing the left input keeps the right slice right: `requires_grad` checks in
`AddBackward::backward` (`crates/aprender-train/src/autograd/ops/basic.rs`). -/
theorem rightBackward_fix_inl {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]
    {F : (ι₁ ⊕ ι₂ → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι₁ ⊕ ι₂ → ℝ} {a : ι₁ → ℝ} {b : ι₂ → ℝ}
    (h : RightBackward F bwd (Sum.elim a b)) :
    RightBackward (fun v => F (Sum.elim a v)) (fun g j => bwd g (Sum.inr j)) b := by
  have hE : RightBackward (fun v => Sum.elim a v) (fun g k => g (Sum.inr k)) b := fun g => by
    convert (asMap (fun k => g (Sum.inr k))).hasFDerivAt.const_add
      (∑ j, g (Sum.inl j) * a j) using 1
    funext v; simp [Fintype.sum_sum_type, asMap_apply]
  exact rightBackward_comp hE h
example : RightBackward (fun v : Fin 1 → ℝ => Sum.elim (fun _ : Fin 1 => (2 : ℝ)) v)
    (fun g j => g (Sum.inr j)) (fun _ => 5) :=
  rightBackward_fix_inl (rightBackward_id (Sum.elim (fun _ : Fin 1 => (2 : ℝ)) (fun _ => 5)))

/-- A zero step is right iff every output derivative is zero: `Tensor::from_vec` with no step,
like `LinearProbe::forward` in `crates/aprender-train/src/finetune/linear_probe.rs`. -/
theorem rightBackward_zero_iff (F : (ι → ℝ) → κ → ℝ) (x : ι → ℝ) :
    RightBackward F (fun _ _ => 0) x ↔
      ∀ i, HasFDerivAt (fun y => F y i) (0 : (ι → ℝ) →L[ℝ] ℝ) x := by
  refine ⟨fun h i => ?_, fun h g => ?_⟩
  · classical
    convert rightBackward_hasFDerivAt h i using 1; ext v; simp [asMap_apply]
  · convert (asMap g).hasFDerivAt.comp x (hasFDerivAt_pi.mpr h) using 1
    · funext y; exact (asMap_apply g (F y)).symm
    · ext v; simp [asMap_apply]

/-- Returning the input with no backward step (`Tensor::from_vec`, as in `LinearProbe::forward`
in `crates/aprender-train/src/finetune/linear_probe.rs`) is wrong on any nonempty domain. -/
theorem handOnNothing_wrong [Nonempty ι] (x : ι → ℝ) :
    ¬ RightBackward (fun y => y) (fun _ _ => 0) x := fun h => by
  obtain ⟨i⟩ := ‹Nonempty ι›
  have heq := asMap_injective ((rightBackward_id x (fun _ => 1)).unique (h (fun _ => 1)))
  exact one_ne_zero (congrFun heq i)

end ProvableContracts.Autograd
