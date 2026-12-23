import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! # BCE With Logits Loss Autograd -/

namespace ProvableContracts.Autograd

/-- A backward step at `x` is unique. -/
private lemma rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    {F : (ι → ℝ) → κ → ℝ} {b1 b2 : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h1 : RightBackward F b1 x) (h2 : RightBackward F b2 x) (g : κ → ℝ) (i : ι) :
    b1 g i = b2 g i := by
  simpa [asMap, Pi.single_apply] using
    congrArg (fun L => L (Pi.single i (1 : ℝ))) ((h1 g).unique (h2 g))

/-- Composing elementwise `RightBackward` with a scaled sum reduction (`1` sum, `N⁻¹` mean). -/
private lemma rightBackward_scaledSum {α ι : Type*} [Fintype α] [Fintype ι]
    {F : (α → ℝ) → ι → ℝ} {bwd : (ι → ℝ) → α → ℝ} {x : α → ℝ} (c : ℝ)
    (h : RightBackward F bwd x) : RightBackward (fun y (_ : Unit) => (∑ i, F y i) * c)
      (fun g => bwd (fun _ => g () * c)) x := by
  intro g; convert h (fun _ => g () * c) using 1
  ext y; rw [Fintype.sum_unique,
    show g () * ((∑ i, F y i) * c) = (g () * c) * ∑ i, F y i by ring, Finset.mul_sum]

/-- Stable softplus term `log(1 + exp(-|x|)) + max(-x, 0)`. -/
noncomputable def bceLogTerm (x : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-|x|)) + max (-x) 0

/-- Logistic sigmoid `1 / (1 + exp(-t))`. -/
noncomputable def bceSigmoid (t : ℝ) : ℝ :=
  1 / (1 + Real.exp (-t))

/-- Per-element stable BCE with logits loss with positive weight `w`. -/
noncomputable def bceElem (w x y : ℝ) : ℝ :=
  (1 - y) * x + (1 + (w - 1) * y) * bceLogTerm x

/-- Elementwise (`Reduction::None`) BCE with logits forward pass on `(logits, targets)`. -/
noncomputable def bceNone {ι : Type*} (w : ℝ) (z : ι ⊕ ι → ℝ) (i : ι) : ℝ :=
  bceElem w (z (Sum.inl i)) (z (Sum.inr i))

/-- Elementwise (`Reduction::None`) BCE with logits backward pass on `(logits, targets)`. -/
noncomputable def bceNoneBwd {ι : Type*} (w : ℝ) (z : ι ⊕ ι → ℝ) (g : ι → ℝ) : ι ⊕ ι → ℝ
  | Sum.inl i =>
    g i * ((1 - z (Sum.inr i)) - (1 + (w - 1) * z (Sum.inr i)) * bceSigmoid (-z (Sum.inl i)))
  | Sum.inr i =>
    g i * ((w - 1) * bceLogTerm (z (Sum.inl i)) - z (Sum.inl i))

/-- The stable log term equals `log(1 + exp(-x))` for every real `x`. -/
theorem bceLogTerm_eq (x : ℝ) : bceLogTerm x = Real.log (1 + Real.exp (-x)) := by
  unfold bceLogTerm
  rcases le_total 0 x with hx | hx
  · rw [abs_of_nonneg hx, max_eq_right (by linarith), add_zero]
  · calc Real.log (1 + Real.exp (-|x|)) + max (-x) 0
        = Real.log (1 + Real.exp x) + Real.log (Real.exp (-x)) := by
          rw [abs_of_nonpos hx, neg_neg, max_eq_left (by linarith), Real.log_exp]
      _ = Real.log ((1 + Real.exp x) * Real.exp (-x)) :=
          (Real.log_mul (by positivity) (by positivity)).symm
      _ = Real.log (1 + Real.exp (-x)) := by
          rw [add_mul, one_mul, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]

/-- The stable BCE with logits form equals plain weighted BCE for all real `x`, `y`, `w`. -/
theorem bceElem_eq_plain (w x y : ℝ) :
    bceElem w x y =
      -(w * y * Real.log (bceSigmoid x) + (1 - y) * Real.log (1 - bceSigmoid x)) := by
  have hlogs : Real.log (bceSigmoid x) = -Real.log (1 + Real.exp (-x)) := by
    rw [bceSigmoid, one_div, Real.log_inv]
  have h1s : 1 - bceSigmoid x = Real.exp (-x) / (1 + Real.exp (-x)) := by
    rw [bceSigmoid, sub_eq_iff_eq_add, ← add_div, add_comm (Real.exp (-x)) 1,
      div_self (by positivity)]
  have hlog1s : Real.log (1 - bceSigmoid x) = -x - Real.log (1 + Real.exp (-x)) := by
    rw [h1s, Real.log_div (by positivity) (by positivity), Real.log_exp]
  rw [bceElem, bceLogTerm_eq, hlogs, hlog1s]; ring

/-- Derivative of `bceLogTerm`: `d/dx log(1 + exp(-x)) = -bceSigmoid (-x)`. -/
private lemma hasDerivAt_bceLogTerm (x : ℝ) :
    HasDerivAt bceLogTerm (-bceSigmoid (-x)) x := by
  rw [show bceLogTerm = fun t => Real.log (1 + Real.exp (-t)) from funext bceLogTerm_eq]
  have h1 : HasDerivAt (fun t => 1 + Real.exp (-t)) (-Real.exp (-x)) x := by
    simpa using ((hasDerivAt_id' x).neg.exp).const_add 1
  have h2 := (Real.hasDerivAt_log (by positivity : 1 + Real.exp (-x) ≠ 0)).comp x h1
  have hval : (1 + Real.exp (-x))⁻¹ * -Real.exp (-x) = -bceSigmoid (-x) := by
    rw [bceSigmoid, neg_neg, mul_neg, neg_inj, ← div_eq_inv_mul,
      div_eq_div_iff (by positivity) (by positivity)]
    have hmul : Real.exp (-x) * Real.exp x = 1 := by
      rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
    rw [mul_add, mul_one, hmul]; ring
  rwa [hval] at h2

/-- `RightBackward` for elementwise (`Reduction::None`) BCE with logits loss. -/
theorem bceNone_rightBackward {ι : Type*} [Fintype ι] (w : ℝ) (z : ι ⊕ ι → ℝ) :
    RightBackward (bceNone w) (bceNoneBwd w z) z := by
  intro g
  suffices HasFDerivAt (fun y => ∑ i, g i * bceNone w y i)
      (∑ i, (bceNoneBwd w z g (Sum.inl i) • ContinuousLinearMap.proj (Sum.inl i) +
        bceNoneBwd w z g (Sum.inr i) • ContinuousLinearMap.proj (Sum.inr i))) z by
    convert this using 1; unfold asMap; rw [Fintype.sum_sum_type, Finset.sum_add_distrib]
  refine HasFDerivAt.fun_sum fun i _ => ?_
  let px : (ι ⊕ ι → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (Sum.inl i)
  let py : (ι ⊕ ι → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (Sum.inr i)
  have ht1 := ((hasFDerivAt_const (1 : ℝ) z).sub py.hasFDerivAt).mul px.hasFDerivAt
  have hwy := (hasFDerivAt_const (1 : ℝ) z).add (py.hasFDerivAt.const_smul (w - 1))
  have hL := (hasDerivAt_bceLogTerm (z (Sum.inl i))).comp_hasFDerivAt z px.hasFDerivAt
  convert (ht1.add (hwy.mul hL)).const_smul (g i) using 1
  ext v; simp [px, py, bceNoneBwd]; ring

/-- `RightBackward` for `Reduction::Sum` BCE with logits loss. -/
theorem bceSum_rightBackward {ι : Type*} [Fintype ι] (w : ℝ) (z : ι ⊕ ι → ℝ) :
    RightBackward (fun y (_ : Unit) => ∑ i, bceNone w y i)
      (fun g => bceNoneBwd w z (fun _ => g ())) z := by
  simpa only [mul_one] using rightBackward_scaledSum 1 (bceNone_rightBackward w z)

/-- `RightBackward` for `Reduction::Mean` BCE with logits loss (`Nonempty ι` excludes empty
inputs, where Rust's `Tensor::mean` computes `0.0 / 0.0 = NaN`). -/
theorem bceMean_rightBackward {ι : Type*} [Fintype ι] [Nonempty ι] (w : ℝ) (z : ι ⊕ ι → ℝ) :
    RightBackward (fun y (_ : Unit) => (∑ i, bceNone w y i) / Fintype.card ι)
      (fun g => bceNoneBwd w z (fun _ => g () / Fintype.card ι)) z := by
  simpa only [← div_eq_mul_inv] using
    rightBackward_scaledSum (Fintype.card ι : ℝ)⁻¹ (bceNone_rightBackward w z)

/-- `RightBackward` for BCE with logits loss under `Reduction::None`, `Sum`, and `Mean`,
together with `bceLogTerm x = log(1 + exp(-x))` (`Nonempty ι` excludes empty inputs, where
Rust's `Tensor::mean` computes `0.0 / 0.0 = NaN`). -/
theorem bce_rightBackward {ι : Type*} [Fintype ι] [Nonempty ι] (w : ℝ) (z : ι ⊕ ι → ℝ) :
    RightBackward (bceNone w) (bceNoneBwd w z) z ∧
    RightBackward (fun y (_ : Unit) => ∑ i, bceNone w y i)
      (fun g => bceNoneBwd w z (fun _ => g ())) z ∧
    RightBackward (fun y (_ : Unit) => (∑ i, bceNone w y i) / Fintype.card ι)
      (fun g => bceNoneBwd w z (fun _ => g () / Fintype.card ι)) z ∧
    (∀ x : ℝ, bceLogTerm x = Real.log (1 + Real.exp (-x))) :=
  ⟨bceNone_rightBackward w z, bceSum_rightBackward w z,
    bceMean_rightBackward w z, bceLogTerm_eq⟩

example : RightBackward (bceNone (ι := Unit) 3)
    (bceNoneBwd 3 (Sum.elim (fun _ => 0.5) (fun _ => 2)))
    (Sum.elim (fun _ => 0.5) (fun _ => 2)) :=
  bceNone_rightBackward 3 _

/-- Recording no backward step (zero backward) fails `RightBackward` for BCE with logits. -/
theorem bceNone_zero_bwd_wrong :
    ¬ RightBackward (bceNone (ι := Unit) 1) (fun _ _ => 0) (fun _ => 0) := by
  intro h0
  have h := rightBackward_unique (bceNone_rightBackward (ι := Unit) 1 (fun _ => 0)) h0
    (fun _ => 1) (Sum.inl ())
  simp only [bceNoneBwd, bceSigmoid, neg_zero, Real.exp_zero] at h; norm_num at h

end ProvableContracts.Autograd
