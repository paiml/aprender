import ProvableContracts.Theorems.Autograd.LogSoftmax

/-!
# Softmax Backward Step

Proves that `autograd/grad_fn.rs` `SoftmaxLastDimBackward` is the right backward step for
`nn/functional.rs` `softmax` over the reals, for one row and for a batch of rows indexed by
`ρ × κ`. Also shows that recording no backward step (the zero map) is wrong.
-/

namespace ProvableContracts.Autograd

/-- One row of `nn/functional.rs` `softmax`: `exp(v c - max) * (1 / ∑ exp(v k - max))`. -/
noncomputable def softmaxRow {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) : ℝ :=
  Real.exp (v c - rowMax v) * (1 / ∑ k, Real.exp (v k - rowMax v))

/-- One row of `autograd/grad_fn.rs` `SoftmaxLastDimBackward`: `y c * (g c - ∑ g k * y k)`. -/
noncomputable def softmaxRowBwd {κ : Type*} [Fintype κ] (y g : κ → ℝ) (c : κ) : ℝ :=
  y c * (g c - ∑ k, g k * y k)

/-- Subtracting `rowMax` in `nn/functional.rs` `softmax` leaves the result unchanged. -/
theorem softmaxRow_eq_plain {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) :
    softmaxRow v c = Real.exp (v c) / ∑ k, Real.exp (v k) := by
  unfold softmaxRow
  have hsum : (∑ k, Real.exp (v k - rowMax v)) = (∑ k, Real.exp (v k)) / Real.exp (rowMax v) := by
    simp_rw [Real.exp_sub]
    rw [← Finset.sum_div]
  rw [hsum, Real.exp_sub, one_div_div, div_mul_div_comm, mul_comm (Real.exp (rowMax v)),
    mul_div_mul_right _ _ (ne_of_gt (Real.exp_pos (rowMax v)))]

/-- One row of `nn/functional.rs` `softmax` equals `exp` of `nn/functional.rs` `log_softmax`. -/
theorem softmaxRow_eq_exp_logSoftmaxRow {κ : Type*} [Fintype κ] [Nonempty κ]
    (v : κ → ℝ) (c : κ) :
    softmaxRow v c = Real.exp (logSoftmaxRow v c) := by
  rw [softmaxRow_eq_plain, exp_logSoftmaxRow]

/-- `autograd/grad_fn.rs` `SoftmaxLastDimBackward` is right for one row of `softmax`. -/
theorem softmaxRow_rightBackward {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) :
    RightBackward softmaxRow (softmaxRowBwd (softmaxRow v)) v := by
  intro g
  have hsum := HasFDerivAt.sum fun c (_ : c ∈ (Finset.univ : Finset κ)) =>
    (hasFDerivAt_const (g c) v).mul (hasFDerivAt_logSoftmaxRow v c).exp
  convert hsum using 1
  · funext y; simp only [Finset.sum_apply, Pi.mul_apply, softmaxRow_eq_exp_logSoftmaxRow]
  · apply ContinuousLinearMap.ext
    intro h
    simp [asMap, softmaxRowBwd]
    simp_rw [← softmaxRow_eq_exp_logSoftmaxRow, mul_sub, sub_mul, Finset.sum_sub_distrib]
    congr 1
    · exact Finset.sum_congr rfl fun c _ => by ring
    · calc ∑ c, softmaxRow v c * (∑ k, g k * softmaxRow v k) * h c
          = ∑ c, (∑ k, g k * softmaxRow v k) * (softmaxRow v c * h c) :=
            Finset.sum_congr rfl fun c _ => by ring
        _ = (∑ k, g k * softmaxRow v k) * ∑ c, softmaxRow v c * h c := by rw [← Finset.mul_sum]
        _ = ∑ c, g c * (softmaxRow v c * ∑ k, softmaxRow v k * h k) := by
            rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun c _ => by ring

/-- `nn/functional.rs` `softmax` applied independently to each row `r : ρ`. -/
noncomputable def softmaxRows {ρ κ : Type*} [Fintype κ] [Nonempty κ]
    (x : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  softmaxRow (fun c => x (p.1, c)) p.2

/-- `autograd/grad_fn.rs` `SoftmaxLastDimBackward` applied independently to each row `r : ρ`. -/
noncomputable def softmaxRowsBwd {ρ κ : Type*} [Fintype κ]
    (y g : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  softmaxRowBwd (fun c => y (p.1, c)) (fun c => g (p.1, c)) p.2

/-- `autograd/grad_fn.rs` `SoftmaxLastDimBackward` is right for all rows of `softmax`. -/
theorem softmaxRows_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (x : ρ × κ → ℝ) :
    RightBackward softmaxRows (softmaxRowsBwd (softmaxRows x)) x :=
  rightBackward_rows fun r => softmaxRow_rightBackward (fun c => x (r, c))

/-- Recording no backward step (zero) for `nn/functional.rs` `softmax` is wrong. -/
theorem softmaxRows_zero_wrong :
    ¬ RightBackward (softmaxRows (ρ := Fin 1) (κ := Fin 2)) (fun _ _ => 0) (fun _ => 0) := by
  intro h0
  have heq := rightBackward_unique h0 (softmaxRows_rightBackward (fun _ => 0))
    (fun p => if p.2 = 0 then 1 else 0) (0, 0)
  dsimp only [softmaxRowsBwd, softmaxRowBwd, softmaxRows] at heq
  simp_rw [softmaxRow_eq_plain, Fin.sum_univ_two] at heq
  simp at heq
  norm_num at heq

end ProvableContracts.Autograd
