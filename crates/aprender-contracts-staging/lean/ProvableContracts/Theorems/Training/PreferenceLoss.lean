import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Fintype.BigOperators

/-!
# The loss of Direct Preference Optimization

Models `DpoLoss::compute` and `DpoLoss::gradient` (`crates/aprender-core/src/online/dpo.rs`). `w` and `l`
are the log ratios of the chosen and the rejected answer, `log pi(y|x) - log pi_ref(y|x)`; without a
reference (`use_reference = false`) they are the log-probabilities themselves. `ε` is `label_smoothing`,
which is 0 for the loss of the paper.

`log_sigmoid` computes `-log(1 + exp(-x))` for `x ≥ 0` and `x - log(1 + exp x)` below, so that no
exponential overflows. `logSigmoid_eq` shows that both are `log(σ(x))`.

All over the reals: the rounding of `f64` is not covered.
-/

namespace ProvableContracts.Training.PreferenceLoss

open Real

/-- `sigmoid` -/
noncomputable def sigm (x : ℝ) : ℝ := 1 / (1 + exp (-x))

/-- `log_sigmoid` -/
noncomputable def logSigmoid (x : ℝ) : ℝ :=
  if 0 ≤ x then -log (1 + exp (-x)) else x - log (1 + exp x)

/-- `DpoLoss::compute` -/
noncomputable def dpo (β ε w l : ℝ) : ℝ :=
  if 0 < ε then -(1 - ε) * logSigmoid (β * (w - l)) - ε * logSigmoid (-(β * (w - l)))
  else -logSigmoid (β * (w - l))

/-- `s` in `DpoLoss::gradient`: how fast the loss falls in `z = β (w - l)` -/
noncomputable def fallRate (ε z : ℝ) : ℝ :=
  if 0 < ε then (1 - ε) * sigm (-z) - ε * sigm z else sigm (-z)

/-- `DpoLoss::gradient`, the pair for the chosen and the rejected answer -/
noncomputable def dpoGrad (β ε w l : ℝ) : ℝ × ℝ :=
  (-β * fallRate ε (β * (w - l)), β * fallRate ε (β * (w - l)))

theorem one_add_exp_pos (x : ℝ) : 0 < 1 + exp x := by positivity

/-- The code computes the logarithm of the sigmoid. -/
theorem logSigmoid_eq (x : ℝ) : logSigmoid x = log (sigm x) := by
  have h : log (sigm x) = -log (1 + exp (-x)) := by rw [sigm, one_div, log_inv]
  unfold logSigmoid
  split_ifs
  · exact h.symm
  · have : 1 + exp x = exp x * (1 + exp (-x)) := by
      rw [mul_add, mul_one, ← exp_add, add_neg_cancel, exp_zero, add_comm]
    rw [h, this, log_mul (exp_pos x).ne' (one_add_exp_pos _).ne', log_exp]
    ring

theorem logSigmoid_eq' (x : ℝ) : logSigmoid x = -log (1 + exp (-x)) := by
  rw [logSigmoid_eq, sigm, one_div, log_inv]

theorem logSigmoid_neg (x : ℝ) : logSigmoid x < 0 := by
  rw [logSigmoid_eq', neg_lt_zero]
  exact log_pos (by linarith [exp_pos (-x)])

theorem sigm_pos (x : ℝ) : 0 < sigm x := div_pos one_pos (one_add_exp_pos _)

theorem hasDerivAt_logSigmoid (x : ℝ) : HasDerivAt logSigmoid (sigm (-x)) x := by
  have hf : logSigmoid = fun x => -log (1 + exp (-x)) := funext logSigmoid_eq'
  rw [hf]
  have h := (((hasDerivAt_neg x).exp.const_add 1).log (one_add_exp_pos (-x)).ne').neg
  refine h.congr_deriv ?_
  have h1 := (one_add_exp_pos (-x)).ne'
  have h2 := (one_add_exp_pos x).ne'
  have h3 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
  rw [sigm, neg_neg]
  field_simp
  linarith

/-- The derivative of the loss along any curve of the two log ratios, with label smoothing. -/
theorem hasDerivAt_dpo {β ε : ℝ} {w l : ℝ → ℝ} {w' l' θ : ℝ} (hw : HasDerivAt w w' θ)
    (hl : HasDerivAt l l' θ) :
    HasDerivAt (fun t => dpo β ε (w t) (l t))
      ((dpoGrad β ε (w θ) (l θ)).1 * w' + (dpoGrad β ε (w θ) (l θ)).2 * l') θ := by
  have hz : HasDerivAt (fun t => β * (w t - l t)) (β * (w' - l')) θ := (hw.sub hl).const_mul β
  have h1 := (hasDerivAt_logSigmoid (β * (w θ - l θ))).comp θ hz
  have h2 := (hasDerivAt_logSigmoid (-(β * (w θ - l θ)))).comp θ hz.neg
  rw [neg_neg] at h2
  by_cases hε : 0 < ε
  · have h := (h1.const_mul (-(1 - ε))).sub (h2.const_mul ε)
    have hf : (fun t => dpo β ε (w t) (l t)) = fun t =>
        -(1 - ε) * (logSigmoid ∘ fun t => β * (w t - l t)) t -
          ε * (logSigmoid ∘ fun t => -(β * (w t - l t))) t := by
      funext t; simp [dpo, hε]
    rw [hf]
    refine h.congr_deriv ?_
    simp only [dpoGrad, fallRate, hε, if_true]
    ring
  · have hf : (fun t => dpo β ε (w t) (l t)) = -(logSigmoid ∘ fun t => β * (w t - l t)) := by
      funext t; simp [dpo, hε]
    rw [hf]
    refine h1.neg.congr_deriv ?_
    simp only [dpoGrad, fallRate, hε, if_false]
    ring

theorem sigm_neg (x : ℝ) : sigm (-x) = 1 - sigm x := by
  have h1 := (one_add_exp_pos (-x)).ne'
  have h2 := (one_add_exp_pos x).ne'
  have h3 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
  rw [sigm, sigm, neg_neg]
  field_simp
  linarith

/-- With the two parts of the smoothed gradient put together, the loss falls while `σ(z) < 1 - ε`. -/
theorem fallRate_eq {ε : ℝ} (hε : 0 ≤ ε) (z : ℝ) : fallRate ε z = 1 - ε - sigm z := by
  unfold fallRate
  split_ifs with h
  · rw [sigm_neg]; ring
  · rw [sigm_neg, le_antisymm (not_lt.1 h) hε]; ring

-- Status: proved
/-- **A log ratio is finite, with a bound**: if each of the `T` tokens has a probability of at least
`m > 0` under both policies, the log ratio is at most `T * log (1 / m)` in size. For the smallest positive
`f64`, `2^-1074`, that is less than `745 * T`. -/
theorem log_ratio_bounded {T : ℕ} {m : ℝ} (hm : 0 < m) (pi ref : Fin T → ℝ)
    (hpi : ∀ t, m ≤ pi t ∧ pi t ≤ 1) (href : ∀ t, m ≤ ref t ∧ ref t ≤ 1) :
    |∑ t, (log (pi t) - log (ref t))| ≤ T * log (1 / m) := by
  have hb : ∀ q : ℝ, m ≤ q ∧ q ≤ 1 → log m ≤ log q ∧ log q ≤ 0 := fun q hq =>
    ⟨log_le_log hm hq.1, log_nonpos (hm.le.trans hq.1) hq.2⟩
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine (Finset.sum_le_sum fun t _ => ?_).trans (b := ∑ _t : Fin T, log (1 / m)) ?_
  · have h1 := hb _ (hpi t)
    have h2 := hb _ (href t)
    rw [one_div, log_inv, abs_le]
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  · simp

-- Status: proved
/-- **A larger log ratio of the preferred answer means a smaller loss**: the slope is what
`DpoLoss::gradient` returns, it is negative, and the loss falls strictly over the whole line. -/
theorem loss_falls_with_preferred_ratio {β : ℝ} (hβ : 0 < β) (l : ℝ) :
    (∀ w, HasDerivAt (fun t => dpo β 0 t l) (dpoGrad β 0 w l).1 w ∧ (dpoGrad β 0 w l).1 < 0) ∧
      StrictAnti fun w => dpo β 0 w l := by
  have hd : ∀ w, HasDerivAt (fun t => dpo β 0 t l) (dpoGrad β 0 w l).1 w := fun w => by
    simpa using hasDerivAt_dpo (β := β) (hasDerivAt_id w) (hasDerivAt_const w l)
  have hneg : ∀ w, (dpoGrad β 0 w l).1 < 0 := fun w => by
    have := mul_pos hβ (sigm_pos (-(β * (w - l))))
    simp only [dpoGrad, fallRate, lt_irrefl, if_false]
    linarith
  exact ⟨fun w => ⟨hd w, hneg w⟩, strictAnti_of_hasDerivAt_neg hd hneg⟩

-- Status: proved
/-- **At the reference policy** both log ratios are 0 and the gradient in them is `(-β/2, β/2)`. Along any
direction of the parameters, in which the log ratios move at the speeds `w'` and `l'`, the loss changes at
`β/2 * (l' - w')`. So with `β > 0` it is stationary exactly in the directions that move both alike. -/
theorem gradient_at_reference {β : ℝ} (hβ : 0 < β) {w l : ℝ → ℝ} {w' l' θ : ℝ} (hw : HasDerivAt w w' θ)
    (hl : HasDerivAt l l' θ) (hw0 : w θ = 0) (hl0 : l θ = 0) :
    dpoGrad β 0 (w θ) (l θ) = (-(β / 2), β / 2) ∧
      HasDerivAt (fun t => dpo β 0 (w t) (l t)) (β / 2 * (l' - w')) θ ∧
      (β / 2 * (l' - w') = 0 ↔ w' = l') := by
  have hg : dpoGrad β 0 (w θ) (l θ) = (-(β / 2), β / 2) := by
    rw [hw0, hl0]
    simp only [dpoGrad, fallRate, lt_irrefl, if_false, sigm, sub_self, mul_zero, neg_zero, exp_zero]
    ext <;> ring
  refine ⟨hg, ?_, ?_⟩
  · refine (hasDerivAt_dpo hw hl).congr_deriv ?_
    rw [hg]
    ring
  · rw [mul_eq_zero, or_iff_right (by positivity), sub_eq_zero, eq_comm]

-- Status: proved
/-- **`DpoLoss::gradient` is the gradient of `DpoLoss::compute`** for every `β` and every label smoothing
`ε ≥ 0`: the slope in each log ratio, the other one fixed. For `β > 0` it is 0 exactly where the model gives
the chosen answer the probability `σ(β (w - l)) = 1 - ε`; at the reference it is `β/2 (1 - 2ε)` in size. -/
theorem gradient_with_label_smoothing {ε : ℝ} (hε : 0 ≤ ε) (β w l : ℝ) :
    HasDerivAt (fun t => dpo β ε t l) (dpoGrad β ε w l).1 w ∧
      HasDerivAt (fun t => dpo β ε w t) (dpoGrad β ε w l).2 l ∧
      (0 < β → (dpoGrad β ε w l = (0, 0) ↔ sigm (β * (w - l)) = 1 - ε)) ∧
      dpoGrad β ε 0 0 = (-(β / 2 * (1 - 2 * ε)), β / 2 * (1 - 2 * ε)) := by
  refine ⟨?_, ?_, fun hβ => ?_, ?_⟩
  · simpa using hasDerivAt_dpo (β := β) (ε := ε) (hasDerivAt_id w) (hasDerivAt_const w l)
  · simpa using hasDerivAt_dpo (β := β) (ε := ε) (hasDerivAt_const l w) (hasDerivAt_id l)
  · simp only [dpoGrad, fallRate_eq hε, Prod.mk.injEq, mul_eq_zero, neg_eq_zero, hβ.ne', false_or, and_self]
    constructor <;> intro h <;> linarith
  · simp only [dpoGrad, fallRate_eq hε, sigm, sub_self, mul_zero, neg_zero, exp_zero]
    ext <;> ring

-- Status: proved
/-- **`DpoLoss::accuracy` counts the pairs with a loss below `log 2`**, the loss without label smoothing of a
model that has no preference: those where the chosen answer has the larger log ratio. -/
theorem ranked_right_iff_loss_below_log_two {β : ℝ} (hβ : 0 < β) (w l : ℝ) :
    l < w ↔ dpo β 0 w l < log 2 := by
  have h : dpo β 0 l l = log 2 := by
    simp only [dpo, lt_irrefl, if_false, sub_self, mul_zero, logSigmoid_eq', neg_zero, exp_zero, neg_neg]
    norm_num
  rw [← h]
  have hanti : StrictAnti fun w => dpo β 0 w l := (loss_falls_with_preferred_ratio hβ l).2
  exact (hanti.lt_iff_gt (a := w) (b := l)).symm

-- Status: proved
/-- **The loss is not negative**, for all log ratios, any `β` and any label smoothing below 1. -/
theorem dpo_loss_not_negative (β w l : ℝ) {ε : ℝ} (hε : ε < 1) : 0 ≤ dpo β ε w l := by
  have h1 := logSigmoid_neg (β * (w - l))
  have h2 := logSigmoid_neg (-(β * (w - l)))
  unfold dpo
  split_ifs with h
  · nlinarith [mul_pos (sub_pos.2 hε) (neg_pos.2 h1), mul_pos h (neg_pos.2 h2)]
  · linarith

-- Status: proved
/-- **At the reference policy the loss is `log 2`**, for any `β` and any label smoothing. -/
theorem dpo_loss_at_reference (β ε : ℝ) : dpo β ε 0 0 = log 2 := by
  have h : logSigmoid 0 = -log 2 := by
    rw [logSigmoid_eq', neg_zero, exp_zero]
    norm_num
  unfold dpo
  split_ifs <;> simp only [sub_self, mul_zero, neg_zero, h] <;> ring

end ProvableContracts.Training.PreferenceLoss
