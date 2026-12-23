import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Beta draw log-space algebra

Proves real-number algebraic identities behind the log-space Beta and small-shape Gamma sampling
formulas in `crates/aprender-core/src/regularization/mod.rs` (`sample_beta` and
`sample_log_gamma`).

`sample_beta` draws `log_x` and `log_y` and returns `1 / (1 + exp (log_y - log_x))`. For
`shape < 1`, `sample_log_gamma` adds `ln u / shape` to `sample_log_gamma (1 + shape)` with `u` in
`(0, 1]`. Computing in log space via the logistic formula and using the small-shape boost are
implementation choices of the sampling code, not derivatives.

These theorems are purely deterministic real-number identities. Nothing is proved here about the
probability distribution of the draws, and nothing is proved about floating-point rounding (in
floating-point arithmetic the returned value can underflow or round to `0` or `1`).
-/

namespace ProvableContracts.Autograd

/-- Log-space Beta ratio `1 / (1 + exp (ly - lx))` computed from log-Gamma samples `lx` and `ly`.
Evaluating the ratio in log space via the logistic form is a numerical choice of `sample_beta`,
not a derivative. -/
noncomputable def betaDrawFromLogs (lx ly : ℝ) : ℝ :=
  1 / (1 + Real.exp (ly - lx))

/-- For positive reals `x` and `y`, the direct ratio `x / (x + y)` equals the log-space formula
applied to `Real.log x` and `Real.log y`. `hx` says `x > 0` and `hy` says `y > 0` so both logs
exist and `exp (log ·)` recovers each value. Rewriting the ratio in log space is a numerical
choice of `sample_beta`, not a derivative. -/
theorem betaDraw_ratio_eq_logForm {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x / (x + y) = betaDrawFromLogs (Real.log x) (Real.log y) := by
  unfold betaDrawFromLogs
  rw [Real.exp_sub, Real.exp_log hx, Real.exp_log hy]
  have h : 1 + y / x = (x + y) / x := by
    rw [add_div, div_self (ne_of_gt hx)]
  rw [h, one_div_div]

/-- Over the reals, `betaDrawFromLogs lx ly` lies strictly in the open interval `(0, 1)` for all
real inputs `lx` and `ly` (no extra hypotheses). In floating-point arithmetic, rounding can still
yield `0` or `1`. The log-space formula is a choice of `sample_beta`, not a derivative. -/
theorem betaDraw_logForm_mem_Ioo (lx ly : ℝ) :
    betaDrawFromLogs lx ly ∈ Set.Ioo (0 : ℝ) 1 := by
  unfold betaDrawFromLogs
  have hexp : 0 < Real.exp (ly - lx) := Real.exp_pos (ly - lx)
  have hden : 0 < 1 + Real.exp (ly - lx) := by linarith
  refine ⟨div_pos one_pos hden, ?_⟩
  rw [div_lt_one hden]
  linarith

/-- Over the reals, the ratio `x / (x + y)` lies strictly in `(0, 1)` whenever `x` and `y` are
positive. `hx` says `x > 0` and `hy` says `y > 0`. In floats, extreme values can still round to
`0` or `1`. Forming `x / (x + y)` from two samples is a choice of the algorithm, not a
derivative. -/
theorem betaDraw_ratio_mem_Ioo {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x / (x + y) ∈ Set.Ioo (0 : ℝ) 1 := by
  rw [betaDraw_ratio_eq_logForm hx hy]
  exact betaDraw_logForm_mem_Ioo (Real.log x) (Real.log y)

/-- Over the reals, `betaDrawFromLogs lx ly` equals `1 / 2` if and only if `lx = ly` (no extra
hypotheses). The log-space logistic expression is a choice of `sample_beta`, not a derivative. -/
theorem betaDraw_logForm_eq_half_iff (lx ly : ℝ) :
    betaDrawFromLogs lx ly = 1 / 2 ↔ lx = ly := by
  unfold betaDrawFromLogs
  rw [one_div, one_div, inv_inj]
  constructor
  · intro h
    have hexp : Real.exp (ly - lx) = 1 := by linarith
    have hsub : ly - lx = 0 := Real.exp_injective (hexp.trans Real.exp_zero.symm)
    linarith
  · rintro rfl
    rw [sub_self, Real.exp_zero]
    ring

/-- The log of the small-shape Gamma boost `g * u ^ (1 / a)` equals `log g + log u / a`.
`hg` says the base draw `g` is positive (`0 < g`), `hu` says the uniform draw `u` is positive
(`0 < u`), and `a` is any real shape parameter (in code `0 < a < 1`, and at `a = 0` both sides
agree under Lean's `x / 0 = 0`). Moving the boost into log space is a choice of `sample_log_gamma`,
not a derivative; nothing is proved about the resulting probability distribution. -/
theorem betaDraw_smallShape_log_boost {g u : ℝ} (hg : 0 < g) (hu : 0 < u) (a : ℝ) :
    Real.log (g * u ^ (1 / a)) = Real.log g + Real.log u / a := by
  have hpow : 0 < u ^ (1 / a) := Real.rpow_pos_of_pos hu (1 / a)
  rw [Real.log_mul (ne_of_gt hg) (ne_of_gt hpow), Real.log_rpow hu]
  ring

example :
    (1 : ℝ) / (1 + 3) = betaDrawFromLogs (Real.log 1) (Real.log 3) ∧
    betaDrawFromLogs 0 0 ∈ Set.Ioo (0 : ℝ) 1 ∧
    (1 : ℝ) / (1 + 3) ∈ Set.Ioo (0 : ℝ) 1 ∧
    betaDrawFromLogs 0 0 = 1 / 2 ∧
    Real.log ((2 : ℝ) * (1 / 2 : ℝ) ^ (1 / (1 / 2 : ℝ))) =
      Real.log 2 + Real.log (1 / 2) / (1 / 2) :=
  ⟨betaDraw_ratio_eq_logForm (by linarith) (by linarith),
   betaDraw_logForm_mem_Ioo 0 0,
   betaDraw_ratio_mem_Ioo (by linarith) (by linarith),
   (betaDraw_logForm_eq_half_iff 0 0).mpr rfl,
   betaDraw_smallShape_log_boost (by linarith) (by linarith) (1 / 2)⟩

end ProvableContracts.Autograd
