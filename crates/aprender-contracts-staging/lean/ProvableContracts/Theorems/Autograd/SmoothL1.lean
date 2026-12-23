import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Data.Real.Sign
/-! # Smooth L1 (Huber) Loss Autograd -/
namespace ProvableContracts.Autograd
/-- A backward step at `x` is unique. -/
private lemma rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    {F : (ι → ℝ) → κ → ℝ} {b1 b2 : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h1 : RightBackward F b1 x) (h2 : RightBackward F b2 x) (g : κ → ℝ) (i : ι) :
    b1 g i = b2 g i := by
  simpa [asMap, Pi.single_apply] using congrArg (· (Pi.single i 1)) ((h1 g).unique (h2 g))
/-- Composing elementwise `RightBackward` with a scaled sum reduction (`1` sum, `N⁻¹` mean). -/
private lemma rightBackward_scaledSum {α ι : Type*} [Fintype α] [Fintype ι]
    {F : (α → ℝ) → ι → ℝ} {bwd : (ι → ℝ) → α → ℝ} {x : α → ℝ} (c : ℝ)
    (h : RightBackward F bwd x) : RightBackward (fun y (_ : Unit) => (∑ i, F y i) * c)
      (fun g => bwd (fun _ => g () * c)) x := by
  intro g; convert h (fun _ => g () * c) using 1; ext y
  rw [Fintype.sum_unique, show g () * ((∑ i, F y i) * c) = (g () * c) * ∑ i, F y i by ring,
    Finset.mul_sum]
/-- Per-element Smooth L1 (Huber) loss for residual `d = pred - target`. -/
noncomputable def smoothL1Elem (beta d : ℝ) : ℝ :=
  if |d| < beta then 0.5 * d * d / beta else |d| - 0.5 * beta
/-- Per-element `SmoothL1Backward` gradient on residual `d = pred - target`. -/
noncomputable def smoothL1Bwd (beta d g : ℝ) : ℝ :=
  if |d| < beta then g * d / beta else if d = 0 then 0 else g * Real.sign d
/-- Elementwise (`Reduction::None`) Smooth L1 forward pass on `(pred, target)`. -/
noncomputable def smoothL1None {ι : Type*} (beta : ℝ) (x : ι ⊕ ι → ℝ) (i : ι) : ℝ :=
  smoothL1Elem beta (x (Sum.inl i) - x (Sum.inr i))
/-- Elementwise (`Reduction::None`) Smooth L1 backward pass on `(pred, target)`. -/
noncomputable def smoothL1NoneBwd {ι : Type*} (beta : ℝ) (x : ι ⊕ ι → ℝ) (g : ι → ℝ) : ι ⊕ ι → ℝ
  | Sum.inl i => smoothL1Bwd beta (x (Sum.inl i) - x (Sum.inr i)) (g i)
  | Sum.inr i => -smoothL1Bwd beta (x (Sum.inl i) - x (Sum.inr i)) (g i)
/-- For `beta > 0`, Smooth L1 is differentiable everywhere (including `|d| = beta` and `d = 0`). -/
theorem smoothL1_hasDerivAt_pos {beta : ℝ} (hbeta : 0 < beta) (d : ℝ) :
    HasDerivAt (smoothL1Elem beta) (if |d| < beta then d / beta else Real.sign d) d := by
  suffices hnn : ∀ x : ℝ, 0 ≤ x →
      HasDerivAt (smoothL1Elem beta) (if |x| < beta then x / beta else Real.sign x) x by
    rcases le_or_gt 0 d with hd | hd
    · exact hnn d hd
    · have hc := (hnn (-d) (by linarith)).comp d (hasDerivAt_id' d).neg
      rwa [show (smoothL1Elem beta ∘ fun t => -t) = smoothL1Elem beta from
          funext fun t => by simp [smoothL1Elem],
        show (if |-d| < beta then -d / beta else Real.sign (-d)) * -1 =
          if |d| < beta then d / beta else Real.sign d by
          rw [abs_neg, Real.sign_of_pos (by linarith), Real.sign_of_neg hd]; split_ifs <;> ring]
        at hc
  have hq : ∀ y ∈ Set.Icc (-beta) beta,
      HasDerivWithinAt (smoothL1Elem beta) (y / beta) (Set.Icc (-beta) beta) y := fun y hy => by
    have heq : ∀ t ∈ Set.Icc (-beta) beta, smoothL1Elem beta t = 0.5 * t * t / beta := fun t ht =>
      if h : |t| < beta then if_pos h else by
        have ha : |t| = beta := le_antisymm (abs_le.mpr ht) (not_lt.mp h)
        rw [smoothL1Elem, if_neg h, ha, mul_assoc, ← abs_mul_abs_self t, ha, mul_div_assoc,
          mul_div_cancel_right₀ beta hbeta.ne']; ring
    have h1 := (((hasDerivAt_id' y).const_mul 0.5).mul (hasDerivAt_id' y)).div_const beta
    convert h1.hasDerivWithinAt.congr heq (heq y hy) using 1; ring
  have hpe : ∀ t ∈ Set.Ici beta, smoothL1Elem beta t = t - 0.5 * beta := fun t ht => by
    rw [smoothL1Elem, abs_of_pos (lt_of_lt_of_le hbeta ht), if_neg (not_lt.mpr ht)]
  have hp : ∀ y ∈ Set.Ici beta, HasDerivWithinAt (smoothL1Elem beta) 1 (Set.Ici beta) y :=
    fun y hy => ((hasDerivAt_id' y).sub_const (0.5 * beta)).hasDerivWithinAt.congr hpe (hpe y hy)
  intro x hx; rcases lt_trichotomy beta x with hgt | rfl | hlt
  · rw [if_neg (by rw [abs_of_pos (by linarith)]; linarith), Real.sign_of_pos (by linarith)]
    exact (hp x hgt.le).hasDerivAt (Ici_mem_nhds hgt)
  · rw [if_neg (by rw [abs_of_pos hbeta]; linarith), Real.sign_of_pos hbeta]
    exact HasDerivWithinAt.hasDerivAt (HasFDerivWithinAt.union
        (by simpa [div_self hbeta.ne'] using hq beta ⟨by linarith, le_rfl⟩)
        (hp beta Set.self_mem_Ici))
      (Filter.mem_of_superset (Ioi_mem_nhds (by linarith : -beta < beta)) fun t ht =>
        (le_total t beta).imp
        (fun h => (show t ∈ Set.Icc (-beta) beta from ⟨le_of_lt ht, h⟩)) id)
  · rw [if_pos (abs_lt.mpr ⟨by linarith, hlt⟩)]
    exact (hq x ⟨by linarith, hlt.le⟩).hasDerivAt (Icc_mem_nhds (by linarith) hlt)
example : HasDerivAt (smoothL1Elem 1) (if |(1 : ℝ)| < 1 then 1 / 1 else Real.sign 1) 1 :=
  smoothL1_hasDerivAt_pos one_pos 1
/-- For `beta ≤ 0`, the Smooth L1 element loss reduces to `|d| - 0.5 * beta`. -/
theorem smoothL1_nonpos {beta : ℝ} (hbeta : beta ≤ 0) (d : ℝ) :
    smoothL1Elem beta d = |d| - 0.5 * beta := if_neg (not_lt.mpr (hbeta.trans (abs_nonneg d)))
example : smoothL1Elem 0 2 = |(2 : ℝ)| - 0.5 * 0 := smoothL1_nonpos le_rfl 2
/-- For `beta ≤ 0` and `d ≠ 0`, `smoothL1Elem beta` has derivative `Real.sign d`. -/
theorem smoothL1_deriv_nonpos {beta d : ℝ} (hbeta : beta ≤ 0) (hd : d ≠ 0) :
    HasDerivAt (smoothL1Elem beta) (Real.sign d) d := by
  rcases lt_or_gt_of_ne hd with h | h
  · rw [Real.sign_of_neg h]; refine HasDerivAt.congr_of_eventuallyEq
      ((hasDerivAt_id' d).neg.sub_const (0.5 * beta)) (Filter.mem_of_superset (Iio_mem_nhds h)
        fun t ht => by simp [smoothL1_nonpos hbeta]; exact le_of_lt ht)
  · rw [Real.sign_of_pos h]; refine HasDerivAt.congr_of_eventuallyEq
      ((hasDerivAt_id' d).sub_const (0.5 * beta)) (Filter.mem_of_superset (Ioi_mem_nhds h)
        fun t ht => by simp [smoothL1_nonpos hbeta]; exact le_of_lt ht)
example : HasDerivAt (smoothL1Elem 0) (Real.sign 2) 2 := smoothL1_deriv_nonpos le_rfl two_ne_zero
/-- For `beta ≤ 0`, `smoothL1Elem beta` is not differentiable at `0`. -/
theorem smoothL1_not_diff_zero {beta : ℝ} (hbeta : beta ≤ 0) :
    ¬ DifferentiableAt ℝ (smoothL1Elem beta) 0 := by
  intro hd; obtain ⟨δ, hδ, hb⟩ := Metric.eventually_nhds_iff.mp
    ((hasDerivAt_iff_isLittleO.mp hd.hasDerivAt).bound (by norm_num : (0 : ℝ) < 1 / 2))
  have h2 := half_pos hδ
  have hp := hb (y := δ / 2) (by rw [Real.dist_eq, sub_zero, abs_of_pos h2]; linarith)
  have hn := hb (y := -(δ / 2)) (by rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos h2]; linarith)
  simp only [smoothL1_nonpos hbeta, abs_zero, sub_zero, smul_eq_mul, neg_mul,
    Real.norm_eq_abs, abs_neg, abs_of_pos h2] at hp hn
  linarith [(abs_le.mp hp).2, (abs_le.mp hn).2]
example : ¬ DifferentiableAt ℝ (smoothL1Elem 0) 0 := smoothL1_not_diff_zero le_rfl
/-- `RightBackward` for elementwise (`Reduction::None`) Smooth L1 loss. -/
theorem smoothL1None_bwd {ι : Type*} [Fintype ι] (beta : ℝ) (x : ι ⊕ ι → ℝ)
    (h : ∀ i, 0 < beta ∨ x (Sum.inl i) - x (Sum.inr i) ≠ 0) :
    RightBackward (smoothL1None beta) (smoothL1NoneBwd beta x) x := by
  intro g; let p : ι ⊕ ι → (ι ⊕ ι → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj
  suffices HasFDerivAt (fun y => ∑ i, g i * smoothL1None beta y i)
      (∑ i, (smoothL1NoneBwd beta x g (Sum.inl i) • p (Sum.inl i) +
        smoothL1NoneBwd beta x g (Sum.inr i) • p (Sum.inr i))) x by
    convert this using 1; unfold asMap; rw [Fintype.sum_sum_type, Finset.sum_add_distrib]
  refine HasFDerivAt.fun_sum fun i _ => ?_
  set d := x (Sum.inl i) - x (Sum.inr i) with hd_def
  set c := if |d| < beta then d / beta else Real.sign d
  have hd : HasDerivAt (smoothL1Elem beta) c d :=
    if hb : 0 < beta then smoothL1_hasDerivAt_pos hb d else by
      rw [show c = Real.sign d from if_neg (not_lt.mpr ((le_of_not_gt hb).trans (abs_nonneg d)))]
      exact smoothL1_deriv_nonpos (le_of_not_gt hb) ((h i).resolve_left hb)
  have hbe : smoothL1Bwd beta d (g i) = g i * c := by
    unfold smoothL1Bwd; dsimp only [c]; split_ifs with _ h0
    exacts [by ring, by rw [h0, Real.sign_zero, mul_zero], rfl]
  convert (hd.comp_hasFDerivAt x
    ((p (Sum.inl i)).hasFDerivAt.sub (p (Sum.inr i)).hasFDerivAt)).const_smul (g i) using 1
  ext v; simp [p, smoothL1NoneBwd, ← hd_def, hbe]; ring
example : RightBackward (smoothL1None (ι := Unit) 1) (smoothL1NoneBwd 1 0) 0 :=
  smoothL1None_bwd 1 0 fun _ => Or.inl one_pos
/-- `RightBackward` for `Reduction::Sum` Smooth L1 loss. -/
theorem smoothL1Sum_bwd {ι : Type*} [Fintype ι] (beta : ℝ) (x : ι ⊕ ι → ℝ)
    (h : ∀ i, 0 < beta ∨ x (Sum.inl i) - x (Sum.inr i) ≠ 0) :
    RightBackward (fun y (_ : Unit) => ∑ i, smoothL1None beta y i)
      (fun g => smoothL1NoneBwd beta x (fun _ => g ())) x := by
  simpa only [mul_one] using rightBackward_scaledSum 1 (smoothL1None_bwd beta x h)
example : RightBackward (fun y (_ : Unit) => ∑ i : Unit, smoothL1None 1 y i)
    (fun g => smoothL1NoneBwd 1 0 fun _ => g ()) 0 := smoothL1Sum_bwd 1 0 fun _ => Or.inl one_pos
/-- `RightBackward` for `Reduction::Mean` Smooth L1 loss (`Nonempty ι` excludes empty inputs,
where Rust's `Tensor::mean` computes `0.0 / 0.0 = NaN`). -/
theorem smoothL1Mean_bwd {ι : Type*} [Fintype ι] [Nonempty ι] (beta : ℝ) (x : ι ⊕ ι → ℝ)
    (h : ∀ i, 0 < beta ∨ x (Sum.inl i) - x (Sum.inr i) ≠ 0) :
    RightBackward (fun y (_ : Unit) => (∑ i, smoothL1None beta y i) / Fintype.card ι)
      (fun g => smoothL1NoneBwd beta x (fun _ => g () / Fintype.card ι)) x := by
  simpa only [← div_eq_mul_inv] using
    rightBackward_scaledSum (Fintype.card ι : ℝ)⁻¹ (smoothL1None_bwd beta x h)
example : RightBackward (fun y (_ : Unit) => (∑ i : Unit, smoothL1None 1 y i) / Fintype.card Unit)
    (fun g => smoothL1NoneBwd 1 0 fun _ => g () / Fintype.card Unit) 0 :=
  smoothL1Mean_bwd 1 0 fun _ => Or.inl one_pos
/-- `RightBackward` for Smooth L1 loss under `Reduction::None`, `Sum`, and `Mean` (`Nonempty ι`
excludes empty inputs, where `Reduction::Mean` computes `0.0 / 0.0 = NaN` in Rust). -/
theorem smoothL1_bwd {ι : Type*} [Fintype ι] [Nonempty ι] (beta : ℝ) (x : ι ⊕ ι → ℝ)
    (h : ∀ i, 0 < beta ∨ x (Sum.inl i) - x (Sum.inr i) ≠ 0) :
    RightBackward (smoothL1None beta) (smoothL1NoneBwd beta x) x ∧
    RightBackward (fun y (_ : Unit) => ∑ i, smoothL1None beta y i)
      (fun g => smoothL1NoneBwd beta x (fun _ => g ())) x ∧
    RightBackward (fun y (_ : Unit) => (∑ i, smoothL1None beta y i) / Fintype.card ι)
      (fun g => smoothL1NoneBwd beta x (fun _ => g () / Fintype.card ι)) x :=
  ⟨smoothL1None_bwd beta x h, smoothL1Sum_bwd beta x h, smoothL1Mean_bwd beta x h⟩
/-- Recording no backward step (zero backward) fails `RightBackward` for Smooth L1. -/
theorem smoothL1_zero_bwd_wrong : ¬ RightBackward (smoothL1None (ι := Unit) 1) (fun _ _ => 0)
    (Sum.elim (fun _ => (1 / 2 : ℝ)) (fun _ => 0)) := by
  intro h0; have h := rightBackward_unique
    (smoothL1None_bwd (ι := Unit) 1 _ fun _ => Or.inl one_pos) h0 (fun _ => 1) (Sum.inl ())
  simp only [smoothL1NoneBwd, smoothL1Bwd, Sum.elim_inl, Sum.elim_inr] at h; norm_num at h
end ProvableContracts.Autograd
