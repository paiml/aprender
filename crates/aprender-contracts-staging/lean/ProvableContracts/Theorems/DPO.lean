import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Topology.Order.Basic

/-!
# Direct Preference Optimization (DPO) Loss

Proves properties of the DPO loss function from Rafailov et al. (2023).

## Contract: dpo-alignment-v1

### DPO Loss Function
L_DPO(π_θ; π_ref) = -E[log σ(β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x)))]

where:
- y_w is the preferred (chosen) response
- y_l is the rejected response
- π_θ is the policy model
- π_ref is the reference model
- β is the temperature parameter
- σ is the sigmoid function
-/

namespace ProvableContracts.DPO

/-- Sigmoid function -/
noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

/-- DPO loss for a single preference pair -/
noncomputable def dpo_loss (β : ℝ) (log_ratio_w log_ratio_l : ℝ) : ℝ :=
  -Real.log (sigmoid (β * (log_ratio_w - log_ratio_l)))

-- Status: proved
/-- Sigmoid is bounded in (0, 1): the denominator `1 + exp(-x)` exceeds 1 because `exp(-x) > 0`. -/
theorem sigmoid_bounded (x : ℝ) : 0 < sigmoid x ∧ sigmoid x < 1 := by
  have he := Real.exp_pos (-x)
  unfold sigmoid
  refine ⟨div_pos one_pos (by linarith), ?_⟩
  rw [div_lt_one (by linarith)]
  linarith

-- Status: proved
/-- DPO loss is non-negative when sigmoid argument is in (0,1) -/
theorem dpo_loss_nonneg (β : ℝ) (lrw lrl : ℝ) (_hβ : β > 0) :
    dpo_loss β lrw lrl ≥ 0 := by
  unfold dpo_loss
  have hs := sigmoid_bounded (β * (lrw - lrl))
  have hlog : Real.log (sigmoid (β * (lrw - lrl))) ≤ 0 := by
    exact Real.log_nonpos hs.1.le hs.2.le
  linarith

/-- The loss in closed form: `-log σ(z) = log (1 + exp (-z))`. -/
theorem dpo_loss_eq_log (β lrw lrl : ℝ) :
    dpo_loss β lrw lrl = Real.log (1 + Real.exp (-(β * (lrw - lrl)))) := by
  unfold dpo_loss sigmoid
  rw [one_div, Real.log_inv, neg_neg]

-- Status: proved
/-- When chosen is strongly preferred (log_ratio_w >> log_ratio_l), loss → 0.
    Witness: `M = -log (exp ε - 1)`; past it `1 + exp(-Δ) < exp ε`, so the loss is below `ε`. -/
theorem dpo_loss_zero_at_strong_preference :
    ∀ ε > 0, ∃ M : ℝ, ∀ lrw lrl : ℝ, lrw - lrl > M →
    dpo_loss 1 lrw lrl < ε := by
  intro ε hε
  have hpos : 0 < Real.exp ε - 1 := by
    have := Real.add_one_lt_exp (ne_of_gt hε)
    linarith
  refine ⟨-Real.log (Real.exp ε - 1), fun lrw lrl h => ?_⟩
  rw [dpo_loss_eq_log, one_mul]
  have hlt : Real.exp (-(lrw - lrl)) < Real.exp ε - 1 := by
    rw [← Real.exp_log hpos]
    exact Real.exp_lt_exp.mpr (by linarith)
  have h1 : 0 < 1 + Real.exp (-(lrw - lrl)) := by linarith [Real.exp_pos (-(lrw - lrl))]
  rw [Real.log_lt_iff_lt_exp h1]
  linarith

open Filter Topology in
-- Status: proved
/-- The same limit as a `Tendsto`: with β = 1, the loss tends to 0 as the preference margin grows. -/
theorem dpo_loss_tendsto_zero :
    Tendsto (fun Δ : ℝ => dpo_loss 1 Δ 0) atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨M, hM⟩ := dpo_loss_zero_at_strong_preference ε hε
  refine ⟨M + 1, fun Δ hΔ => ?_⟩
  have hlt := hM Δ 0 (by linarith)
  have hnn := dpo_loss_nonneg 1 Δ 0 one_pos
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hnn]
  exact hlt

-- Status: proved
/-- DPO gradient (Rafailov et al.): `d/dΔ [-log σ(βΔ)] = -β * σ(-βΔ)`. The chain rule through
    `log (1 + exp (-βΔ))`, then `exp(-a) / (1 + exp(-a)) = σ(-a)`. -/
theorem dpo_gradient_formula (β Δ : ℝ) :
    HasDerivAt (fun d => dpo_loss β d 0) (-β * sigmoid (-β * Δ)) Δ := by
  have hfun : (fun d => dpo_loss β d 0) = fun d => Real.log (1 + Real.exp (-(β * d))) := by
    funext d
    rw [dpo_loss_eq_log, sub_zero]
  rw [hfun]
  have hpos : 0 < 1 + Real.exp (-(β * Δ)) := by linarith [Real.exp_pos (-(β * Δ))]
  have hd := (((hasDerivAt_id Δ).const_mul β).neg.exp.const_add 1).log hpos.ne'
  convert hd using 1
  simp only [Pi.neg_apply, id]
  unfold sigmoid
  have hE := Real.exp_pos (β * Δ)
  rw [show -(-β * Δ) = β * Δ by ring, Real.exp_neg]
  field_simp
  ring

-- Status: proved
/-- For β ≥ 0 the gradient scale is non-positive. (The old axiom asserted this for every β, which is false
    for β < 0: the scale `-β * σ(-βΔ)` is then positive.) -/
theorem dpo_gradient_scale_nonpos (β Δ : ℝ) (hβ : 0 ≤ β) : -β * sigmoid (-β * Δ) ≤ 0 := by
  have := (sigmoid_bounded (-β * Δ)).1
  nlinarith

/-- Per-token log-probability ratio `log π_θ(y_t) - log π_ref(y_t)`. -/
noncomputable def tokenLogRatio (p_theta p_ref : ℝ) : ℝ :=
  Real.log p_theta - Real.log p_ref

/-- Sequence-level log-probability ratio summed over token positions. -/
noncomputable def seqLogRatio (ps_theta ps_ref : List ℝ) : ℝ :=
  (List.zipWith tokenLogRatio ps_theta ps_ref).sum

-- Status: proved
/-- DL-BND-001: For positive policy and reference probabilities, the log-ratio is well-defined
    (`exp(r) = p_theta / p_ref`), and equals `0` whenever `π_θ = π_ref` (token- and sequence-level). -/
theorem log_ratio_well_defined_and_zero_at_ref
    (p_theta p_ref : ℝ) (hθ : 0 < p_theta) (href : 0 < p_ref) (ps : List ℝ) :
    Real.exp (tokenLogRatio p_theta p_ref) = p_theta / p_ref ∧
    tokenLogRatio p_ref p_ref = 0 ∧
    seqLogRatio ps ps = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold tokenLogRatio
    rw [Real.exp_sub, Real.exp_log hθ, Real.exp_log href]
  · unfold tokenLogRatio
    ring
  · unfold seqLogRatio
    induction ps with
    | nil => simp
    | cons x xs ih =>
      simp only [List.zipWith_cons_cons, List.sum_cons, ih, add_zero]
      unfold tokenLogRatio
      ring

-- Status: proved
/-- DL-MON-002: For `β > 0`, DPO loss strictly decreases as the preferred log-ratio increases. -/
theorem dpo_loss_strictly_decreasing_in_preferred
    (β lrw₁ lrw₂ lrl : ℝ) (hβ : 0 < β) (hlt : lrw₁ < lrw₂) :
    dpo_loss β lrw₂ lrl < dpo_loss β lrw₁ lrl := by
  rw [dpo_loss_eq_log, dpo_loss_eq_log]
  have h1 : 0 < 1 + Real.exp (-(β * (lrw₂ - lrl))) := by
    linarith [Real.exp_pos (-(β * (lrw₂ - lrl)))]
  have hexp : Real.exp (-(β * (lrw₂ - lrl))) < Real.exp (-(β * (lrw₁ - lrl))) := by
    apply Real.exp_lt_exp.mpr
    nlinarith
  exact Real.log_lt_log h1 (by linarith)

-- Status: proved
/-- DL-INV-003: At the reference policy (`log π_θ(y_w) = log π_ref(y_w)` and
    `log π_θ(y_l) = log π_ref(y_l)` at `θ₀`), the chain-rule derivative of `L_DPO` with
    respect to `θ` equals `-(β / 2) · (g_w - g_l)`, where `g_w, g_l` are the derivatives of
    `log π_θ(y_w)` and `log π_θ(y_l)` at `θ₀`. -/
theorem dpo_gradient_at_reference_policy
    (β θ₀ log_ref_w log_ref_l g_w g_l : ℝ)
    (log_p_w log_p_l : ℝ → ℝ)
    (hw_eq : log_p_w θ₀ = log_ref_w)
    (hl_eq : log_p_l θ₀ = log_ref_l)
    (hw_deriv : HasDerivAt log_p_w g_w θ₀)
    (hl_deriv : HasDerivAt log_p_l g_l θ₀) :
    HasDerivAt (fun θ => dpo_loss β (log_p_w θ - log_ref_w) (log_p_l θ - log_ref_l))
      (-(β / 2) * (g_w - g_l)) θ₀ := by
  have hmargin : HasDerivAt (fun θ => (log_p_w θ - log_ref_w) - (log_p_l θ - log_ref_l))
      (g_w - g_l) θ₀ :=
    (hw_deriv.sub_const log_ref_w).sub (hl_deriv.sub_const log_ref_l)
  have hzero : (log_p_w θ₀ - log_ref_w) - (log_p_l θ₀ - log_ref_l) = 0 := by
    rw [hw_eq, hl_eq]
    ring
  have houter : HasDerivAt (fun d => dpo_loss β d 0) (-(β / 2)) 0 := by
    have h := dpo_gradient_formula β 0
    have hs0 : sigmoid (-β * 0) = 1 / 2 := by
      unfold sigmoid
      simp only [mul_zero, neg_zero, Real.exp_zero]
      norm_num
    rw [hs0] at h
    convert h using 1
    ring
  have houter' : HasDerivAt (fun d => dpo_loss β d 0) (-(β / 2))
      ((log_p_w θ₀ - log_ref_w) - (log_p_l θ₀ - log_ref_l)) := by
    rw [hzero]
    exact houter
  have hcomp := houter'.comp θ₀ hmargin
  have hfun : (fun θ => dpo_loss β ((log_p_w θ - log_ref_w) - (log_p_l θ - log_ref_l)) 0) =
      (fun θ => dpo_loss β (log_p_w θ - log_ref_w) (log_p_l θ - log_ref_l)) := by
    funext θ
    unfold dpo_loss
    ring_nf
  rw [Function.comp_def, hfun] at hcomp
  exact hcomp

-- Status: proved
/-- DL-EQ-005: At the reference policy (`lrw = lrl = 0`), DPO loss equals `log 2` for any `β`. -/
theorem dpo_loss_at_reference_eq_log_two (β : ℝ) :
    dpo_loss β 0 0 = Real.log 2 := by
  rw [dpo_loss_eq_log]
  simp only [sub_self, mul_zero, neg_zero, Real.exp_zero]
  norm_num

#check @sigmoid_bounded
#check @dpo_loss_nonneg
#check @dpo_gradient_formula
#check @dpo_loss_tendsto_zero
#check @dpo_gradient_scale_nonpos
#check @log_ratio_well_defined_and_zero_at_ref
#check @dpo_loss_strictly_decreasing_in_preferred
#check @dpo_gradient_at_reference_policy
#check @dpo_loss_at_reference_eq_log_two

end ProvableContracts.DPO
