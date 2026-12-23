import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Round
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import ProvableContracts.Defs.Autograd

/-!
# Training Fake-Quantize Forward and Straight-Through Backward

Models `FakeQuantize` (`crates/aprender-train/src/quant/fake_quantize/quantize.rs`): forward
applies `(clamp(round(x / s + z), qmin, qmax) - z) * s`, unclamped backward passes gradients
unchanged, and clamped backward zeroes outside `[(qmin - z) * s, (qmax - z) * s]`.
-/

namespace ProvableContracts.Autograd

/-- Fake-quantize forward map: quantize with `R`, clamp to `[qmin, qmax]`, and dequantize. -/
noncomputable def trainFqForward {ι : Type*} (R : ℝ → ℤ) (s : ℝ) (z qmin qmax : ℤ)
    (x : ι → ℝ) : ι → ℝ :=
  fun i => (((min (max (R (x i / s + z)) qmin) qmax : ℤ) : ℝ) - z) * s

/-- Clamped STE backward: zeroes `g` outside `[(qmin - z) * s, (qmax - z) * s]`. -/
noncomputable def trainFqClamped (s : ℝ) (z qmin qmax : ℤ) (x g : ℝ) : ℝ :=
  if x < ((qmin : ℝ) - z) * s ∨ x > ((qmax : ℝ) - z) * s then 0 else g

/-- The identity backward step is not the Fréchet derivative of fake quantization at `0`, where
the forward map is locally constant `0`. -/
theorem trainFq_identityStep_not_derivative :
    ¬ RightBackward (trainFqForward round 1 0 (-127) 127 (ι := Fin 1))
        (fun g => g) (fun _ => 0) := by
  intro h
  have hg := h (fun _ => 1)
  have hev :
      (fun y : Fin 1 → ℝ =>
          ∑ i, (1 : ℝ) * trainFqForward round 1 0 (-127) 127 y i) =ᶠ[nhds (fun _ => 0)]
        (fun _ => (0 : ℝ)) := by
    refine Filter.mem_of_superset
      (Metric.ball_mem_nhds (fun _ : Fin 1 => (0 : ℝ)) (by norm_num : (0 : ℝ) < 1 / 4)) ?_
    intro y hy
    have hy0 : dist (y 0) 0 < 1 / 4 :=
      lt_of_le_of_lt (dist_le_pi_dist y (fun _ => 0) 0) (Metric.mem_ball.mp hy)
    rw [Real.dist_eq, sub_zero, abs_lt] at hy0
    have hr : round (y 0 / 1 + ((0 : ℤ) : ℝ)) = 0 := by
      rw [div_one, Int.cast_zero, add_zero, round_eq]
      exact Int.floor_eq_zero_iff.mpr ⟨by linarith, by linarith⟩
    change ∑ i, (1 : ℝ) * trainFqForward round 1 0 (-127) 127 y i = 0
    rw [Fin.sum_univ_one]
    dsimp only [trainFqForward]
    rw [hr, show min (max (0 : ℤ) (-127)) 127 = 0 by decide]; norm_num
  have h0 : HasFDerivAt
      (fun y : Fin 1 → ℝ => ∑ i, (1 : ℝ) * trainFqForward round 1 0 (-127) 127 y i)
      (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) (fun _ => 0) :=
    (hasFDerivAt_const (0 : ℝ) (fun _ : Fin 1 => (0 : ℝ))).congr_of_eventuallyEq hev
  have heq : asMap (fun _ : Fin 1 => (1 : ℝ)) = 0 := hg.unique h0
  have hval : asMap (fun _ : Fin 1 => (1 : ℝ)) (fun _ => 1) = 0 := by rw [heq]; rfl
  have hone : asMap (fun _ : Fin 1 => (1 : ℝ)) (fun _ => 1) = 1 := by
    unfold asMap; rw [Fin.sum_univ_one]; simp
  linarith

/-- Two straight-through layers in sequence form an `Older` Jacobian tape and pass `g` from
node `2` to node `0`. -/
theorem trainFq_chain_pass (g : ℝ) :
    let J : Fin 3 → Fin 3 → ℝ := fun k j => if k.val = j.val + 1 then 1 else 0
    Older J ∧ pass J (fun k => if k = 2 then g else 0) 0 = g := by
  intro J
  constructor
  · intro k j hkj
    change (if k.val = j.val + 1 then (1 : ℝ) else 0) = 0
    have hne : k.val ≠ j.val + 1 := by have : k.val ≤ j.val := hkj; omega
    rw [if_neg hne]
  · unfold pass
    rw [show (List.finRange 3).reverse = [(2 : Fin 3), 1, 0] by decide]
    simp [step, J, Fin.ext_iff]

/-- For positive scale and nonzero gradient, clamped STE passes `g` iff `x / s + z` lies in
`[qmin, qmax]`. -/
theorem trainFq_clamped_passes_iff (s x g : ℝ) (z qmin qmax : ℤ) (hs : 0 < s) (hg : g ≠ 0) :
    trainFqClamped s z qmin qmax x g = g ↔ ((qmin : ℝ) ≤ x / s + z ∧ x / s + z ≤ qmax) := by
  unfold trainFqClamped
  rw [ite_eq_right_iff]
  constructor
  · intro h
    have hnot : ¬ (x < ((qmin : ℝ) - z) * s ∨ x > ((qmax : ℝ) - z) * s) :=
      fun hbad => hg (h hbad).symm
    have h1 : (qmin : ℝ) - z ≤ x / s :=
      (le_div_iff₀ hs).mpr (not_lt.mp fun hlt => hnot (Or.inl hlt))
    have h2 : x / s ≤ (qmax : ℝ) - z :=
      (div_le_iff₀ hs).mpr (not_lt.mp fun hgt => hnot (Or.inr hgt))
    exact ⟨by linarith, by linarith⟩
  · intro ⟨h1, h2⟩ hbad
    have hlo : ((qmin : ℝ) - z) * s ≤ x := (le_div_iff₀ hs).mp (by linarith)
    have hhi : x ≤ ((qmax : ℝ) - z) * s := (div_le_iff₀ hs).mp (by linarith)
    rcases hbad with hlt | hgt <;> linarith

example :
    trainFqClamped (4 / 255) 64 0 255 (-1 / 2) 1 = 1 ↔
      ((0 : ℤ) : ℝ) ≤ (-1 / 2 : ℝ) / (4 / 255) + (64 : ℤ) ∧
        (-1 / 2 : ℝ) / (4 / 255) + (64 : ℤ) ≤ (255 : ℤ) :=
  trainFq_clamped_passes_iff (4 / 255) (-1 / 2) 1 64 0 255 (by norm_num) (by norm_num)

/-- For nonzero zero point and `qmin ≤ qmax`, the old unshifted interval differs from the
shifted one. -/
theorem trainFq_oldLimits_differ (s : ℝ) (z qmin qmax : ℤ)
    (hs : 0 < s) (hz : z ≠ 0) (hq : qmin ≤ qmax) :
    Set.Icc ((qmin : ℝ) * s) ((qmax : ℝ) * s) ≠
      Set.Icc (((qmin : ℝ) - z) * s) (((qmax : ℝ) - z) * s) := by
  intro heq
  have hqr : (qmin : ℝ) ≤ (qmax : ℝ) := Int.cast_le.mpr hq
  have h1 : (qmin : ℝ) * s ∈ Set.Icc ((qmin : ℝ) * s) ((qmax : ℝ) * s) :=
    ⟨le_rfl, mul_le_mul_of_nonneg_right hqr hs.le⟩
  rw [heq] at h1
  have h2 : ((qmin : ℝ) - z) * s ∈ Set.Icc (((qmin : ℝ) - z) * s) (((qmax : ℝ) - z) * s) :=
    ⟨le_rfl, mul_le_mul_of_nonneg_right (by linarith) hs.le⟩
  rw [← heq] at h2
  have hzs : (z : ℝ) * s = 0 := by
    have hsub : ((qmin : ℝ) - z) * s = (qmin : ℝ) * s - (z : ℝ) * s := sub_mul _ _ _
    linarith [h1.1, h2.1]
  rcases mul_eq_zero.mp hzs with hz0 | hs0
  · exact hz (Int.cast_eq_zero.mp hz0)
  · linarith

example :
    Set.Icc (((0 : ℤ) : ℝ) * (4 / 255)) (((255 : ℤ) : ℝ) * (4 / 255)) ≠
      Set.Icc ((((0 : ℤ) : ℝ) - (64 : ℤ)) * (4 / 255))
        ((((255 : ℤ) : ℝ) - (64 : ℤ)) * (4 / 255)) :=
  trainFq_oldLimits_differ (4 / 255) 64 0 255 (by norm_num) (by norm_num) (by norm_num)

/-- At `s = 4 / 255`, `z = 64`, `x = -1 / 2`, shifted clamped STE passes gradient `1` while the
old interval `[0, 4]` excludes `x`. -/
theorem trainFq_oldLimits_wrong_example :
    let s : ℝ := 4 / 255; let x : ℝ := -1 / 2
    trainFqClamped s 64 0 255 x 1 = 1 ∧ x ∉ Set.Icc ((0 : ℝ) * s) (255 * s) := by
  intro s x
  constructor
  · unfold trainFqClamped; rw [if_neg]; intro h; rcases h with h | h <;> norm_num [s, x] at h
  · intro h; have hlo : (0 : ℝ) * s ≤ x := h.1; norm_num [s, x] at hlo

end ProvableContracts.Autograd
