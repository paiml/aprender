import ProvableContracts.Defs.Autograd
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! # Training Loss Gradients (Elementwise and Wrapper Losses)
Proves over ℝ that gradients in `crates/aprender-train/src/train/loss/` equal true Fréchet
derivatives (`Fintype.card ι` = `predictions.len()`; length `0` gives `NaN` in Rust, `0` in Lean).
-/

namespace ProvableContracts.Autograd

open Set Filter
open ContinuousLinearMap (proj sum_apply smul_apply proj_apply)

variable {ι : Type*} [Fintype ι]

/-- Evaluating `asMap g` at `v` is `∑ j, g j * v j` (`Autograd.lean`, `asMap`). -/
theorem asMap_apply (g v : ι → ℝ) : asMap g v = ∑ j, g j * v j := by
  simp only [asMap, sum_apply, smul_apply, proj_apply, smul_eq_mul]

/-- Distinct gradient vectors give distinct linear maps (`Autograd.lean`, `asMap`). -/
theorem asMap_inj {g₁ g₂ : ι → ℝ} (h : asMap g₁ = asMap g₂) : g₁ = g₂ := by
  classical
  funext i
  have ev (g : ι → ℝ) : asMap g (Pi.single i (1 : ℝ) : ι → ℝ) = g i := by
    rw [asMap_apply, Fintype.sum_eq_single i]
    · rw [Pi.single_eq_same, mul_one]
    · intro j hji
      rw [Pi.single_eq_of_ne hji, mul_zero]
  have hi := ContinuousLinearMap.ext_iff.mp h (Pi.single i (1 : ℝ) : ι → ℝ)
  rwa [ev, ev] at hi

example : (fun _ : Fin 1 => (2 : ℝ)) = (fun _ => 2) := asMap_inj rfl

/-- Scaling a gradient linear map scales its gradient vector (`Autograd.lean`, `asMap`). -/
theorem smul_asMap (c : ℝ) (g : ι → ℝ) : c • asMap g = asMap (fun i => c * g i) := by
  ext v
  simp only [smul_apply, smul_eq_mul, asMap_apply, Finset.mul_sum, ← mul_assoc]

/-- Coordinatewise sum has Fréchet derivative `asMap g` (shared helper for `train/loss/`). -/
theorem hasFDerivAt_sum_coord {f : ι → ℝ → ℝ} {g y : ι → ℝ}
    (hf : ∀ i, HasDerivAt (f i) (g i) (y i)) :
    HasFDerivAt (fun z => ∑ i, f i (z i)) (asMap g) y := by
  unfold asMap
  exact HasFDerivAt.fun_sum fun i _ =>
    (hf i).comp_hasFDerivAt y (proj i : (ι → ℝ) →L[ℝ] ℝ).hasFDerivAt

example : HasFDerivAt (fun z : Fin 1 → ℝ => ∑ i, z i) (asMap (fun _ => (1 : ℝ))) (fun _ => 3) :=
  hasFDerivAt_sum_coord (fun _ => hasDerivAt_id' (3 : ℝ))

/-- Mean of coordinatewise terms has gradient divided by `card ι` (helper for `train/loss/`). -/
theorem hasFDerivAt_mean {f : ι → ℝ → ℝ} {g y : ι → ℝ}
    (hf : ∀ i, HasDerivAt (f i) (g i) (y i)) :
    HasFDerivAt (fun z => (∑ i, f i (z i)) / Fintype.card ι)
      (asMap (fun i => g i / Fintype.card ι)) y := by
  simp_rw [Finset.sum_div]
  exact hasFDerivAt_sum_coord fun i => (hf i).div_const _

example : HasFDerivAt (fun z : Fin 1 → ℝ => (∑ i, z i) / Fintype.card (Fin 1))
    (asMap (fun _ => (1 : ℝ) / Fintype.card (Fin 1))) (fun _ => 3) :=
  hasFDerivAt_mean (fun _ => hasDerivAt_id' (3 : ℝ))

/-- Scaling a loss gradient by `s ()` satisfies `RightBackward` (`PredictionGrad::backward` in
    `prediction_grad.rs` ignores incoming upstream, so it is right only for seed `1`). -/
theorem rightBackward_of_grad {L : (ι → ℝ) → ℝ} {g y : ι → ℝ} (hL : HasFDerivAt L (asMap g) y) :
    RightBackward (fun z (_ : Unit) => L z) (fun s i => s () * g i) y := by
  intro s
  simp only [Fintype.sum_unique]
  rw [← smul_asMap]
  exact (hasDerivAt_const_mul (s ())).comp_hasFDerivAt y hL

example : RightBackward (fun (z : Fin 1 → ℝ) (_ : Unit) => ∑ i, z i)
    (fun s _ => s () * 1) (fun _ => 2) :=
  rightBackward_of_grad (hasFDerivAt_sum_coord (fun _ => hasDerivAt_id' (2 : ℝ)))

/-- Ignoring incoming gradient fails `RightBackward` (`prediction_grad.rs`, `PredictionGrad`). -/
theorem upstream_ignored_wrong {L : (ι → ℝ) → ℝ} {g y : ι → ℝ}
    (hg : g ≠ 0) (hL : HasFDerivAt L (asMap g) y) :
    ¬ RightBackward (fun z (_ : Unit) => L z) (fun _ i => g i) y := by
  intro hbad
  have heq := asMap_inj ((rightBackward_of_grad hL (fun _ => 0)).unique (hbad (fun _ => 0)))
  exact hg (funext fun i => by simpa using (congrFun heq i).symm)

example : ¬ RightBackward (fun (z : Fin 1 → ℝ) (_ : Unit) => ∑ i, z i)
    (fun _ _ => (1 : ℝ)) (fun _ => 2) :=
  upstream_ignored_wrong (fun h => one_ne_zero (congrFun h 0))
    (hasFDerivAt_sum_coord (fun _ => hasDerivAt_id' (2 : ℝ)))

/-- MSE value `(∑ (y i - t i)^2) / n` (`aprender-core/src/loss/mod.rs`, `mse_loss`). -/
noncomputable def mseValue (t y : ι → ℝ) : ℝ :=
  (∑ i, (y i - t i) ^ 2) / Fintype.card ι

/-- MSE gradient `(y i - t i) * (2 / n)` (`mse/mse_loss.rs`, `MSELoss::forward`). -/
noncomputable def mseGrad (t y : ι → ℝ) (i : ι) : ℝ :=
  (y i - t i) * (2 / Fintype.card ι)

/-- `MSELoss::forward` (`mse/mse_loss.rs`) gives the exact gradient of `mse_loss`. -/
theorem mse_backward (t y : ι → ℝ) : HasFDerivAt (mseValue t) (asMap (mseGrad t y)) y := by
  have h : HasFDerivAt (mseValue t)
      (asMap (fun i => (2 * (y i - t i)) / Fintype.card ι)) y :=
    hasFDerivAt_mean (f := fun i x => (x - t i) ^ 2) (g := fun i => 2 * (y i - t i)) fun i => by
      dsimp only
      have hd := (hasDerivAt_id' (y i)).sub_const (t i)
      have hsq : (fun x => (x - t i) ^ 2) = fun x => (x - t i) * (x - t i) :=
        funext fun _ => sq _
      rw [hsq]
      exact (hd.fun_mul hd).congr_deriv (by ring)
  rw [show mseGrad t y = fun i => (2 * (y i - t i)) / Fintype.card ι from
    funext fun _ => by unfold mseGrad; ring]
  exact h

/-- Sign matching `f32::signum` on `+0.0`: `-1` if `d < 0`, else `1` (`mse/l1_loss.rs`,
    `L1Loss::forward` BEFORE the repair; for the repaired gradient see `LmBatches.lean`,
    `l1GradZero`). Difference +0.0 gave +1/n, -0.0 gave -1/n (both valid subgradients);
    the theorem over the reals models +0.0 only. -/
noncomputable def signum (d : ℝ) : ℝ := if d < 0 then -1 else 1

/-- L1 (MAE) value `(∑ |y i - t i|) / n` (`aprender-core/src/loss/mod.rs`, `mae_loss`). -/
noncomputable def l1Value (t y : ι → ℝ) : ℝ :=
  (∑ i, |y i - t i|) / Fintype.card ι

/-- L1 gradient `signum (y i - t i) / n` (`mse/l1_loss.rs`, `L1Loss::forward` BEFORE the
    repair; see `LmBatches.lean`, `l1GradZero`, for the repaired gradient). -/
noncomputable def l1Grad (t y : ι → ℝ) (i : ι) : ℝ :=
  signum (y i - t i) / Fintype.card ι

/-- `L1Loss::forward` (`mse/l1_loss.rs`, BEFORE the repair; see `LmBatches.lean`, `l1GradZero`)
    gives the exact gradient when `∀ i, y i ≠ t i`. -/
theorem l1_backward (t y : ι → ℝ) (h : ∀ i, y i ≠ t i) :
    HasFDerivAt (l1Value t) (asMap (l1Grad t y)) y :=
  hasFDerivAt_mean (f := fun i x => |x - t i|) (g := fun i => signum (y i - t i)) fun i => by
    have hd := (hasDerivAt_id' (y i)).sub_const (t i)
    by_cases hlt : y i - t i < 0
    · simpa only [signum, if_pos hlt, mul_one] using (hasDerivAt_abs_neg hlt).comp (y i) hd
    · have hgt : 0 < y i - t i := lt_of_le_of_ne (not_lt.mp hlt) (sub_ne_zero.mpr (h i)).symm
      simpa only [signum, if_neg hlt, mul_one] using (hasDerivAt_abs_pos hgt).comp (y i) hd

example : HasFDerivAt (l1Value (fun _ : Fin 2 => (0 : ℝ)))
    (asMap (l1Grad (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 2))) (fun _ => 2) :=
  l1_backward (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 2) (fun _ => by norm_num)

/-- `mae_loss` (`aprender-core/src/loss/mod.rs`) is not differentiable if any `y i = t i`. -/
theorem l1_not_differentiable (t y : ι → ℝ) (h : ∃ i, y i = t i) :
    ¬ DifferentiableAt ℝ (l1Value t) y := by
  classical
  obtain ⟨i, hi⟩ := h
  intro hdiff
  have hn : (Fintype.card ι : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Fintype.card_pos_iff.mpr ⟨i⟩).ne'
  have hdiff' : DifferentiableAt ℝ (l1Value t) (Function.update y i (y i + 0)) := by
    simpa only [add_zero, Function.update_eq_self] using hdiff
  have hφ : DifferentiableAt ℝ (fun s => l1Value t (Function.update y i (y i + s))) 0 :=
    DifferentiableAt.comp (0 : ℝ) (f := fun s => Function.update y i (y i + s)) (g := l1Value t)
      hdiff' (DifferentiableAt.comp (0 : ℝ) (f := fun s => y i + s) (g := Function.update y i)
        (hasFDerivAt_update y _).differentiableAt ((hasDerivAt_id' _).const_add _).differentiableAt)
  have habs : (abs : ℝ → ℝ) = fun s => (Fintype.card ι : ℝ) *
      l1Value t (Function.update y i (y i + s)) - ∑ j ∈ Finset.univ.erase i, |y j - t j| := by
    funext s
    have hsum : ∑ j, |Function.update y i (y i + s) j - t j| =
        |s| + ∑ j ∈ Finset.univ.erase i, |y j - t j| := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self, hi]
      congr 1
      · congr 1
        ring
      · refine Finset.sum_congr rfl fun j hj => ?_
        rw [Function.update_apply, if_neg (Finset.ne_of_mem_erase hj)]
    rw [l1Value, hsum, mul_div_cancel₀ _ hn]
    ring
  apply not_differentiableAt_abs_zero
  rw [habs]
  exact ((differentiableAt_const (Fintype.card ι : ℝ)).fun_mul hφ).sub_const _

example : ¬ DifferentiableAt ℝ (l1Value (fun _ : Fin 1 => (1 : ℝ))) (fun _ => 1) :=
  l1_not_differentiable (fun _ : Fin 1 => (1 : ℝ)) (fun _ => 1) ⟨0, rfl⟩

/-- At `y i = t i` (`mse/l1_loss.rs`, `L1Loss::forward` BEFORE the repair; see `LmBatches.lean`,
    `l1GradZero` for the repaired gradient): difference +0.0 gave +1/n, -0.0 gave -1/n (both
    valid subgradients); the theorem over the reals models +0.0 only. -/
theorem l1_at_zero (t y : ι → ℝ) {i : ι} (h : y i = t i) :
    l1Grad t y i = 1 / Fintype.card ι := by
  simp [l1Grad, signum, h]

example : l1Grad (fun _ : Fin 2 => (3 : ℝ)) (fun _ => 3) 0 = 1 / 2 := by
  simpa using l1_at_zero (fun _ : Fin 2 => (3 : ℝ)) (fun _ => 3) (i := 0) rfl

/-- `L1Loss::forward` (`mse/l1_loss.rs`, BEFORE the repair; see `LmBatches.lean`, `l1GradZero`)
    returned a valid subgradient of `mae_loss` everywhere. -/
theorem l1_subgradient (t y y' : ι → ℝ) :
    l1Value t y + ∑ i, l1Grad t y i * (y' i - y i) ≤ l1Value t y' := by
  have hlhs : l1Value t y + ∑ i, l1Grad t y i * (y' i - y i) =
      (∑ i, (|y i - t i| + signum (y i - t i) * (y' i - y i))) / Fintype.card ι := by
    simp only [l1Value, l1Grad, div_mul_eq_mul_div, ← Finset.sum_div, ← add_div,
      ← Finset.sum_add_distrib]
  rw [hlhs, l1Value]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  unfold signum
  split_ifs with hlt
  · rw [abs_of_neg hlt]
    linarith [neg_le_abs (y' i - t i)]
  · rw [abs_of_nonneg (not_lt.mp hlt)]
    linarith [le_abs_self (y' i - t i)]

/-- Per-element Huber loss (`aprender-core/src/loss/mod.rs`, `huber_loss`). -/
noncomputable def huberTerm (δ d : ℝ) : ℝ :=
  if |d| ≤ δ then 0.5 * d * d else δ * (|d| - 0.5 * δ)

/-- Mean Huber loss (`aprender-core/src/loss/mod.rs`, `huber_loss`). -/
noncomputable def huberValue (δ : ℝ) (t y : ι → ℝ) : ℝ :=
  (∑ i, huberTerm δ (y i - t i)) / Fintype.card ι

/-- Huber gradient (`mse/huber_loss.rs`, `HuberLoss::forward`). -/
noncomputable def huberGrad (δ : ℝ) (t y : ι → ℝ) (i : ι) : ℝ :=
  (if |y i - t i| ≤ δ then y i - t i else δ * signum (y i - t i)) / Fintype.card ι

/-- `HuberLoss::forward` (`mse/huber_loss.rs`, `HuberLoss::new` asserts `δ > 0`) gives the exact
    gradient of `huber_loss` at every point, including `|y i - t i| = δ`. -/
theorem huber_backward {δ : ℝ} (hδ : 0 < δ) (t y : ι → ℝ) :
    HasFDerivAt (huberValue δ t) (asMap (huberGrad δ t y)) y := by
  have h05 : (0.5 : ℝ) = 1 / 2 := by norm_num
  have heven (x : ℝ) : huberTerm δ (-x) = huberTerm δ x := by
    simp only [huberTerm, abs_neg]
    split_ifs <;> ring
  have hQ (d : ℝ) (hd : d ∈ Icc (-δ) δ) : HasDerivWithinAt (huberTerm δ) d (Icc (-δ) δ) d :=
    ((((hasDerivAt_id' d).const_mul (0.5 : ℝ)).fun_mul (hasDerivAt_id' d)).congr_deriv (g' := d)
      (by rw [h05]; ring)).hasDerivWithinAt.congr_of_mem
      (fun _ hx => by simp only [huberTerm, if_pos (abs_le.mpr hx)]) hd
  have hR (d : ℝ) (hd : δ ≤ d) : HasDerivWithinAt (huberTerm δ) δ (Ici δ) d :=
    ((((hasDerivAt_id' d).sub_const (0.5 * δ)).const_mul δ).congr_deriv
      (mul_one δ)).hasDerivWithinAt.congr_of_mem (fun x hx => by
        have hx' : δ ≤ x := hx
        unfold huberTerm
        rw [abs_of_pos (by linarith)]
        split_ifs
        · rw [show x = δ by linarith, h05]
          ring
        · rfl) hd
  have hpos (d : ℝ) (h0 : 0 ≤ d) : HasDerivAt (huberTerm δ) (if d ≤ δ then d else δ) d := by
    rcases lt_trichotomy d δ with h2 | h2 | h2
    · rw [if_pos h2.le]
      exact (hQ d ⟨by linarith, h2.le⟩).hasDerivAt
        (inter_mem (Ici_mem_nhds (by linarith : -δ < d)) (Iic_mem_nhds h2))
    · rw [h2, if_pos le_rfl, ← hasDerivWithinAt_univ, ← Iic_union_Ici (a := δ)]
      exact ((hQ δ ⟨by linarith, le_rfl⟩).mono_of_mem_nhdsWithin
        (Icc_mem_nhdsLE (by linarith : -δ < δ))).union (hR δ le_rfl)
    · rw [if_neg h2.not_ge]
      exact (hR d h2.le).hasDerivAt (Ici_mem_nhds h2)
  have hd (d : ℝ) : HasDerivAt (huberTerm δ) (if |d| ≤ δ then d else δ * signum d) d := by
    by_cases h0 : 0 ≤ d
    · simpa only [abs_of_nonneg h0, signum, if_neg (not_lt.mpr h0), mul_one] using hpos d h0
    · have hlt := not_le.mp h0
      have hc := (hpos (-d) (by linarith)).comp d (hasDerivAt_neg d)
      rw [show huberTerm δ ∘ Neg.neg = huberTerm δ from funext heven] at hc
      rw [abs_of_neg hlt, signum, if_pos hlt]
      exact hc.congr_deriv (by split_ifs <;> ring)
  refine hasFDerivAt_mean (f := fun i x => huberTerm δ (x - t i))
    (g := fun i => if |y i - t i| ≤ δ then y i - t i else δ * signum (y i - t i)) fun i => ?_
  dsimp only
  have h1 := (hd (y i - t i)).comp (y i) ((hasDerivAt_id' (y i)).sub_const (t i))
  simpa only [mul_one] using h1

example : HasFDerivAt (huberValue 1 (fun _ : Fin 1 => (0 : ℝ)))
    (asMap (huberGrad 1 (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1))) (fun _ => 1) :=
  huber_backward (by norm_num) (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1)

/-- Numerically stable sigmoid (`bce_with_logits.rs`, `BCEWithLogitsLoss::sigmoid`). -/
noncomputable def bceSigmoid (v : ℝ) : ℝ :=
  if 0 ≤ v then 1 / (1 + Real.exp (-v)) else Real.exp v / (1 + Real.exp v)

/-- Mean stable BCE-with-logits value (`bce_with_logits.rs`, `BCEWithLogitsLoss::forward`). -/
noncomputable def bceValue (t y : ι → ℝ) : ℝ :=
  (∑ i, (max (y i) 0 - y i * t i + Real.log (1 + Real.exp (-|y i|)))) / Fintype.card ι

/-- BCE-with-logits gradient (`bce_with_logits.rs`, `BCEWithLogitsLoss::forward`). -/
noncomputable def bceGrad (t y : ι → ℝ) (i : ι) : ℝ :=
  (bceSigmoid (y i) - t i) / Fintype.card ι

/-- `BCEWithLogitsLoss::forward` (`bce_with_logits.rs`) gives the exact gradient everywhere. -/
theorem bce_backward (t y : ι → ℝ) : HasFDerivAt (bceValue t) (asMap (bceGrad t y)) y := by
  have hsig (v : ℝ) : bceSigmoid v = Real.exp v / (1 + Real.exp v) := by
    unfold bceSigmoid
    split_ifs
    · rw [div_eq_div_iff (add_pos one_pos (Real.exp_pos (-v))).ne'
        (add_pos one_pos (Real.exp_pos v)).ne']
      rw [one_mul, mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]
    · rfl
  have ht (v a : ℝ) : max v 0 - v * a + Real.log (1 + Real.exp (-|v|)) =
      Real.log (1 + Real.exp v) - v * a := by
    by_cases hv : 0 ≤ v
    · rw [max_eq_left hv, abs_of_nonneg hv]
      have he : Real.exp v * (1 + Real.exp (-v)) = 1 + Real.exp v := by
        rw [mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]
      have hl : v + Real.log (1 + Real.exp (-v)) = Real.log (1 + Real.exp v) :=
        calc v + Real.log (1 + Real.exp (-v))
            = Real.log (Real.exp v) + Real.log (1 + Real.exp (-v)) := by rw [Real.log_exp]
          _ = Real.log (Real.exp v * (1 + Real.exp (-v))) :=
              (Real.log_mul (Real.exp_pos v).ne' (add_pos one_pos (Real.exp_pos (-v))).ne').symm
          _ = Real.log (1 + Real.exp v) := by rw [he]
      linarith
    · have hlt := not_le.mp hv
      rw [max_eq_right hlt.le, abs_of_neg hlt, neg_neg]
      ring
  have hval : bceValue t = fun z =>
      (∑ i, (Real.log (1 + Real.exp (z i)) - z i * t i)) / Fintype.card ι :=
    funext fun _ => by simp only [bceValue, ht]
  rw [hval]
  change HasFDerivAt _ (asMap (fun i => (bceSigmoid (y i) - t i) / Fintype.card ι)) y
  refine hasFDerivAt_mean (f := fun i x => Real.log (1 + Real.exp x) - x * t i)
    (g := fun i => bceSigmoid (y i) - t i) fun i => ?_
  dsimp only
  have hl := ((Real.hasDerivAt_exp (y i)).const_add 1).log
    (add_pos one_pos (Real.exp_pos (y i))).ne'
  have hm := (hasDerivAt_id' (y i)).mul_const (t i)
  simpa only [hsig, one_mul] using hl.fun_sub hm

/-- Weighted MSE divided by `n` (not `∑ w`); `SampleWeightedLoss::forward_weighted` (`weighted.rs`)
    computes this weighted MSE whatever `inner` is. -/
noncomputable def sampleWeightedValue (w t y : ι → ℝ) : ℝ :=
  (∑ i, w i * (y i - t i) * (y i - t i)) / Fintype.card ι

/-- Per-sample weighted MSE gradient `2 * w i * (y i - t i) / n` (`weighted.rs`). -/
noncomputable def sampleWeightedGrad (w t y : ι → ℝ) (i : ι) : ℝ :=
  2 * w i * (y i - t i) / Fintype.card ι

/-- `SampleWeightedLoss::forward_weighted` (`weighted.rs`) gives the exact gradient of its MSE. -/
theorem sample_weighted_backward (w t y : ι → ℝ) :
    HasFDerivAt (sampleWeightedValue w t) (asMap (sampleWeightedGrad w t y)) y := by
  refine hasFDerivAt_mean (f := fun i x => w i * (x - t i) * (x - t i))
    (g := fun i => 2 * w i * (y i - t i)) fun i => ?_
  dsimp only
  have hd := (hasDerivAt_id' (y i)).sub_const (t i)
  exact ((hd.const_mul (w i)).fun_mul hd).congr_deriv (by ring)

/-- Uniform weights `w = 1` match `MSELoss::forward` (`weighted.rs`, `mse/mse_loss.rs`). -/
theorem sample_weighted_uniform (t y : ι → ℝ) :
    sampleWeightedValue (fun _ => 1) t y = mseValue t y ∧
      sampleWeightedGrad (fun _ => 1) t y = mseGrad t y :=
  ⟨by simp only [sampleWeightedValue, mseValue, one_mul, sq],
   funext fun _ => by unfold sampleWeightedGrad mseGrad; ring⟩

/-- Scaling a loss by `c` scales its gradient by `c` (`weighted.rs`, `WeightedLoss::forward`). -/
theorem weighted_backward {L : (ι → ℝ) → ℝ} {g y : ι → ℝ} {c : ℝ}
    (hL : HasFDerivAt L (asMap g) y) :
    HasFDerivAt (fun z => L z * c) (asMap (fun i => g i * c)) y := by
  have hm : asMap (fun i => g i * c) = c • asMap g := by
    rw [smul_asMap]
    congr 1
    funext _
    exact mul_comm _ _
  rw [hm]
  exact (hasDerivAt_mul_const c).comp_hasFDerivAt y hL

example : HasFDerivAt (fun z : Fin 1 → ℝ => mseValue (fun _ => 0) z * (2.5 : ℝ))
    (asMap (fun i => mseGrad (fun _ => 0) (fun _ => 3) i * 2.5)) (fun _ => 3) :=
  weighted_backward (mse_backward (fun _ => 0) (fun _ => 3))

/-- Model of `Tensor::accumulate_grad` (`src/autograd/tensor.rs`). -/
def accumulate {κ : Type*} (cell : Option (κ → ℝ)) (g : κ → ℝ) : Option (κ → ℝ) :=
  match cell with | none => some g | some prev => some (fun i => prev i + g i)

/-- Model of `Tensor::scale_grad` (`src/autograd/tensor.rs`). -/
def scaleGrad {κ : Type*} (factor : ℝ) (cell : Option (κ → ℝ)) : Option (κ → ℝ) :=
  cell.map (fun g i => g i * factor)

/-- Model of `WeightedBackward::backward` (`weighted.rs`): take, inner into empty, scale, add. -/
def weightedCell {κ : Type*} (c : ℝ) (earlier : Option (κ → ℝ)) (g : κ → ℝ) : Option (κ → ℝ) :=
  let s := scaleGrad c (accumulate none g)
  match earlier with | none => s | some prev => accumulate s prev

/-- `WeightedBackward::backward` (`weighted.rs`) scales only `g`, not any earlier gradient. -/
theorem weightedCell_eq {κ : Type*} (c : ℝ) (earlier : Option (κ → ℝ)) (g : κ → ℝ) :
    weightedCell c earlier g = some (fun i => c * g i + (earlier.map (· i)).getD 0) := by
  cases earlier <;> (dsimp [weightedCell, scaleGrad, accumulate]; congr 1; funext i; ring)

/-- Scaling after accumulating onto an earlier gradient differs (`22 ≠ 12`, `weighted.rs`). -/
theorem scale_after_accumulate_wrong :
    scaleGrad (2 : ℝ) (accumulate (some (fun _ : Unit => (10 : ℝ))) (fun _ => 1)) ≠
      weightedCell (2 : ℝ) (some (fun _ : Unit => (10 : ℝ))) (fun _ => 1) := by
  intro h
  have h0 := congrFun (Option.some.inj h) ()
  dsimp [scaleGrad, accumulate, weightedCell] at h0
  norm_num at h0

end ProvableContracts.Autograd
