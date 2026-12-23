import ProvableContracts.Theorems.Autograd.Softmax

/-!
# Cross-Entropy Backward Step

Proves that `autograd/grad_fn.rs` `CrossEntropyBackward` with `nn/loss.rs` `minus_smoothing` is
the right backward step for `nn/loss.rs` `CrossEntropyLoss::forward` under `Reduction::None`,
`Reduction::Sum`, and `Reduction::Mean` whenever `0 ≤ ε`. Also checks a concrete gradient step
value and shows that recording no backward step for `ε > 0` is wrong.
-/

namespace ProvableContracts.Autograd

section
open scoped Classical

/-- Smoothed target weights in `nn/loss.rs` `CrossEntropyLoss::forward`. -/
noncomputable def smoothedTarget {κ : Type*} [Fintype κ] (ε : ℝ) (t c : κ) : ℝ :=
  if c = t then 1 - ε + ε / (Fintype.card κ : ℝ) else ε / (Fintype.card κ : ℝ)

/-- Smoothed target weights in `nn/loss.rs` `CrossEntropyLoss::forward` sum to `1`. -/
theorem sum_smoothedTarget {κ : Type*} [Fintype κ] [Nonempty κ] (ε : ℝ) (t : κ) :
    ∑ c : κ, smoothedTarget ε t c = 1 := by
  have hrew (c : κ) : smoothedTarget ε t c =
      ε / (Fintype.card κ : ℝ) + (if c = t then 1 - ε else 0) := by
    unfold smoothedTarget
    by_cases h : c = t
    · rw [if_pos h, if_pos h]; ring
    · rw [if_neg h, if_neg h]; ring
  simp_rw [hrew, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [Finset.sum_eq_single t (fun c _ hc => if_neg hc)
      (fun ht => absurd (Finset.mem_univ t) ht), if_pos rfl,
    mul_comm, div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)]
  ring

/-- Per-row loss in `nn/loss.rs` `CrossEntropyLoss::forward`, branching on `0 < ε`. -/
noncomputable def ceRow {κ : Type*} [Fintype κ] [Nonempty κ] (ε : ℝ) (t : κ) (v : κ → ℝ) : ℝ :=
  if 0 < ε then -∑ c, smoothedTarget ε t c * logSoftmaxRow v c else -logSoftmaxRow v t

/-- Both branches of `nn/loss.rs` `CrossEntropyLoss::forward` agree when `0 ≤ ε`. -/
theorem ceRow_eq_smoothed {κ : Type*} [Fintype κ] [Nonempty κ]
    {ε : ℝ} (hε : 0 ≤ ε) (t : κ) (v : κ → ℝ) :
    ceRow ε t v = -∑ c, smoothedTarget ε t c * logSoftmaxRow v c := by
  unfold ceRow
  by_cases hpos : 0 < ε
  · rw [if_pos hpos]
  · rw [if_neg hpos, le_antisymm (not_lt.mp hpos) hε]
    congr 1
    rw [Finset.sum_eq_single t]
    · unfold smoothedTarget; rw [if_pos rfl]; ring
    · intro c _ hc; unfold smoothedTarget; rw [if_neg hc]; ring
    · intro ht; exact absurd (Finset.mem_univ t) ht

/-- Per-row losses across `r : ρ` (`nn/loss.rs` `CrossEntropyLoss::forward`, `Reduction::None`). -/
noncomputable def ceRows {ρ κ : Type*} [Fintype κ] [Nonempty κ]
    (ε : ℝ) (t : ρ → κ) (x : ρ × κ → ℝ) (r : ρ) : ℝ := ceRow ε (t r) (fun c => x (r, c))

/-- Smoothing adjustment in `nn/loss.rs` `minus_smoothing` applied to `softmax_output`. -/
noncomputable def minusSmoothing {ρ κ : Type*} [Fintype κ]
    (ε : ℝ) (t : ρ → κ) (s : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  s p - ε / (Fintype.card κ : ℝ) + (if p.2 = t p.1 then ε else 0)

/-- Base gradient step in `autograd/grad_fn.rs` `CrossEntropyBackward` before scaling. -/
noncomputable def ceStep {ρ κ : Type*} [Fintype κ] [Nonempty κ]
    (ε : ℝ) (t : ρ → κ) (x : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  minusSmoothing ε t (softmaxRows x) p - (if p.2 = t p.1 then 1 else 0)

/-- `CrossEntropyBackward` base step equals `softmax - smoothedTarget`. -/
theorem ceStep_eq_sub_smoothedTarget {ρ κ : Type*} [Fintype κ] [Nonempty κ]
    (ε : ℝ) (t : ρ → κ) (x : ρ × κ → ℝ) (p : ρ × κ) :
    ceStep ε t x p = softmaxRows x p - smoothedTarget ε (t p.1) p.2 := by
  unfold ceStep minusSmoothing smoothedTarget
  by_cases h : p.2 = t p.1
  · rw [if_pos h, if_pos h, if_pos h]; ring
  · rw [if_neg h, if_neg h, if_neg h]; ring

/-- `CrossEntropyBackward` is right for `CrossEntropyLoss::forward` with `Reduction::None`. -/
theorem ceNone_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    {ε : ℝ} (hε : 0 ≤ ε) (t : ρ → κ) (x : ρ × κ → ℝ) :
    RightBackward (ceRows ε t) (fun g p => ceStep ε t x p * g p.1) x := by
  intro g
  let g' : ρ × κ → ℝ := fun p => -(g p.1 * smoothedTarget ε (t p.1) p.2)
  have hfun : (fun y => ∑ r, g r * ceRows ε t y r) =
      fun y => ∑ p : ρ × κ, g' p * logSoftmaxRows y p := by
    funext y; rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp only [ceRows, logSoftmaxRows, g']
    rw [ceRow_eq_smoothed hε, mul_neg, Finset.mul_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  have hbwd : (fun p => ceStep ε t x p * g p.1) = logSoftmaxRowsBwd (logSoftmaxRows x) g' := by
    funext p; dsimp only [logSoftmaxRowsBwd, logSoftmaxRowBwd, logSoftmaxRows, g']
    rw [← softmaxRow_eq_exp_logSoftmaxRow, ceStep_eq_sub_smoothedTarget]
    have hsum : (∑ k : κ, -(g p.1 * smoothedTarget ε (t p.1) k)) = -g p.1 := by
      rw [Finset.sum_neg_distrib, ← Finset.mul_sum, sum_smoothedTarget, mul_one]
    rw [hsum]; dsimp only [softmaxRows]; ring
  rw [hfun]
  show HasFDerivAt _ (asMap fun p => ceStep ε t x p * g p.1) x
  rw [hbwd]; exact logSoftmaxRows_rightBackward x g'

/-- `CrossEntropyBackward` is right for `CrossEntropyLoss::forward` with `Reduction::Sum`. -/
theorem ceSum_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    {ε : ℝ} (hε : 0 ≤ ε) (t : ρ → κ) (x : ρ × κ → ℝ) :
    RightBackward (fun y (_ : Unit) => ∑ r, ceRows ε t y r)
      (fun g p => ceStep ε t x p * g ()) x := by
  intro g
  have hfun : (fun y => ∑ u : Unit, g u * ∑ r, ceRows ε t y r) =
      fun y => ∑ r, g () * ceRows ε t y r := by
    funext y; rw [Fintype.sum_unique, Finset.mul_sum]
  rw [hfun]; exact ceNone_rightBackward hε t x (fun _ => g ())

/-- `CrossEntropyBackward` is right for `CrossEntropyLoss::forward` with `Reduction::Mean`. -/
theorem ceMean_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    {ε : ℝ} (hε : 0 ≤ ε) (t : ρ → κ) (x : ρ × κ → ℝ) :
    RightBackward (fun y (_ : Unit) => (∑ r, ceRows ε t y r) / (Fintype.card ρ : ℝ))
      (fun g p => ceStep ε t x p * (g () / Fintype.card ρ)) x := by
  intro g
  have hfun : (fun y => ∑ u : Unit, g u * ((∑ r, ceRows ε t y r) / (Fintype.card ρ : ℝ))) =
      fun y => ∑ r, (g () / (Fintype.card ρ : ℝ)) * ceRows ε t y r := by
    funext y; rw [Fintype.sum_unique, ← Finset.mul_sum]; ring
  rw [hfun]; exact ceNone_rightBackward hε t x (fun _ => g () / Fintype.card ρ)

end

/-- Value of `CrossEntropyBackward` `ceStep` at target `0` for `1 × 2` zero logits, `ε = 1/10`. -/
theorem ceStep_example :
    ceStep (1 / 10 : ℝ) (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 0) (0, 0) = -(9 / 20 : ℝ) := by
  rw [ceStep_eq_sub_smoothedTarget]; dsimp only [softmaxRows, smoothedTarget]
  simp_rw [softmaxRow_eq_plain, Fin.sum_univ_two]
  simp; norm_num

/-- Recording no backward step (zero) for `CrossEntropyLoss::forward` with `ε = 1/10` is wrong. -/
theorem ceMean_zero_wrong :
    ¬ RightBackward
      (fun (y : Fin 1 × Fin 2 → ℝ) (_ : Unit) =>
        (∑ r : Fin 1, ceRows (1 / 10 : ℝ) (fun _ => (0 : Fin 2)) y r) / (Fintype.card (Fin 1) : ℝ))
      (fun _ _ => 0) (fun _ => 0) := by
  intro h0
  have heq : (0 : ℝ) = ceStep (1 / 10 : ℝ) (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 0) (0, 0) *
      (1 / (Fintype.card (Fin 1) : ℝ)) :=
    rightBackward_unique h0 (ceMean_rightBackward (by norm_num : (0 : ℝ) ≤ 1 / 10)
      (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 0)) (fun _ => 1) (0, 0)
  rw [ceStep_example, Fintype.card_fin] at heq; norm_num at heq

-- Applying `ceMean_rightBackward` to concrete numbers (`ε = 1 / 10`, two rows, three classes).
example :
    RightBackward
      (fun (y : Fin 2 × Fin 3 → ℝ) (_ : Unit) =>
        (∑ r : Fin 2, ceRows (1 / 10 : ℝ) (fun i => if i = 0 then (1 : Fin 3) else 2) y r) /
          (Fintype.card (Fin 2) : ℝ))
      (fun g p => ceStep (1 / 10 : ℝ) (fun i => if i = 0 then (1 : Fin 3) else 2)
        (fun q => (q.1.val : ℝ) + (q.2.val : ℝ)) p * (g () / Fintype.card (Fin 2)))
      (fun q => (q.1.val : ℝ) + (q.2.val : ℝ)) :=
  ceMean_rightBackward (by norm_num : (0 : ℝ) ≤ 1 / 10) _ _

end ProvableContracts.Autograd
