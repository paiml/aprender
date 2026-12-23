import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Field

/-!
# Log-Softmax Backward Step

Proves that `nn/functional_backward.rs` `LogSoftmaxBackward` is the right backward step for
`nn/functional.rs` `log_softmax` over the reals, for one row and for a batch of rows indexed by
`ρ × κ`. Also shows that recording no backward step (the zero map) is wrong.
-/

namespace ProvableContracts.Autograd

/-- Row maximum used for shift-stabilization in `nn/functional.rs` `log_softmax` and `softmax`. -/
noncomputable def rowMax {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty v

/-- One row of `nn/functional.rs` `log_softmax`: `v c - max - log(∑ exp(v k - max))`. -/
noncomputable def logSoftmaxRow {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) : ℝ :=
  v c - rowMax v - Real.log (∑ k, Real.exp (v k - rowMax v))

/-- One row of `nn/functional_backward.rs` `LogSoftmaxBackward`: `g c - exp(y c) * ∑ g`. -/
noncomputable def logSoftmaxRowBwd {κ : Type*} [Fintype κ] (y g : κ → ℝ) (c : κ) : ℝ :=
  g c - Real.exp (y c) * ∑ k, g k

/-- The sum of exponentials over a nonempty finite index type is strictly positive. -/
theorem sum_exp_pos {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) :
    0 < ∑ k : κ, Real.exp (v k) :=
  Finset.sum_pos (fun k _ => Real.exp_pos (v k)) Finset.univ_nonempty

/-- Subtracting `rowMax` in `nn/functional.rs` `log_softmax` leaves the result unchanged. -/
theorem logSoftmaxRow_eq_plain {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) :
    logSoftmaxRow v c = v c - Real.log (∑ k, Real.exp (v k)) := by
  unfold logSoftmaxRow
  have hsum : (∑ k, Real.exp (v k - rowMax v)) = (∑ k, Real.exp (v k)) / Real.exp (rowMax v) := by
    simp_rw [Real.exp_sub]; rw [← Finset.sum_div]
  rw [hsum, Real.log_div (ne_of_gt (sum_exp_pos v)) (ne_of_gt (Real.exp_pos (rowMax v))),
    Real.log_exp]
  ring

/-- Exponential of `nn/functional.rs` `log_softmax` on one row equals `exp(v c) / ∑ exp(v k)`. -/
theorem exp_logSoftmaxRow {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) :
    Real.exp (logSoftmaxRow v c) = Real.exp (v c) / ∑ k, Real.exp (v k) := by
  rw [logSoftmaxRow_eq_plain, Real.exp_sub, Real.exp_log (sum_exp_pos v)]

/-- Fréchet derivative of one coordinate of `nn/functional.rs` `log_softmax` on a row. -/
theorem hasFDerivAt_logSoftmaxRow {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) (c : κ) :
    HasFDerivAt (fun y => logSoftmaxRow y c)
      (ContinuousLinearMap.proj c - asMap (fun k => Real.exp (logSoftmaxRow v k))) v := by
  have hcoord (k : κ) :
      HasFDerivAt (fun y : κ → ℝ => y k) (ContinuousLinearMap.proj k : (κ → ℝ) →L[ℝ] ℝ) v :=
    hasFDerivAt_apply k v
  have hsum : HasFDerivAt (fun y : κ → ℝ => ∑ k, Real.exp (y k))
      (∑ k, Real.exp (v k) • (ContinuousLinearMap.proj k : (κ → ℝ) →L[ℝ] ℝ)) v := by
    convert HasFDerivAt.sum fun k (_ : k ∈ (Finset.univ : Finset κ)) => (hcoord k).exp using 1
    funext y; rw [Finset.sum_apply]
  have hplain := (hcoord c).sub (hsum.log (ne_of_gt (sum_exp_pos v)))
  convert hplain using 1
  · funext y; exact logSoftmaxRow_eq_plain y c
  · apply ContinuousLinearMap.ext; intro h
    simp [asMap]
    simp_rw [exp_logSoftmaxRow, div_mul_eq_mul_div]
    rw [← Finset.sum_div]
    ring

/-- `nn/functional_backward.rs` `LogSoftmaxBackward` is right for one row of `log_softmax`. -/
theorem logSoftmaxRow_rightBackward {κ : Type*} [Fintype κ] [Nonempty κ] (v : κ → ℝ) :
    RightBackward logSoftmaxRow (logSoftmaxRowBwd (logSoftmaxRow v)) v := by
  intro g
  have hsum := HasFDerivAt.sum fun c (_ : c ∈ (Finset.univ : Finset κ)) =>
    (hasFDerivAt_const (g c) v).mul (hasFDerivAt_logSoftmaxRow v c)
  convert hsum using 1
  · funext y; simp only [Finset.sum_apply, Pi.mul_apply]
  · apply ContinuousLinearMap.ext; intro h
    simp [asMap, logSoftmaxRowBwd]
    simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib]
    congr 1
    calc ∑ c, Real.exp (logSoftmaxRow v c) * (∑ k, g k) * h c
        = ∑ c, (∑ k, g k) * (Real.exp (logSoftmaxRow v c) * h c) :=
          Finset.sum_congr rfl fun c _ => by ring
      _ = (∑ k, g k) * ∑ c, Real.exp (logSoftmaxRow v c) * h c := by rw [← Finset.mul_sum]
      _ = ∑ c, g c * ∑ k, Real.exp (logSoftmaxRow v k) * h k := by rw [Finset.sum_mul]

/-- Lifts a row-wise `RightBackward` proof to all rows indexed by `ρ × κ`. -/
theorem rightBackward_rows {ρ κ : Type*} [Fintype ρ] [Fintype κ]
    {f : (κ → ℝ) → κ → ℝ} {b : ρ → (κ → ℝ) → κ → ℝ} {x : ρ × κ → ℝ}
    (h : ∀ r : ρ, RightBackward f (b r) (fun c => x (r, c))) :
    RightBackward (fun y (p : ρ × κ) => f (fun c => y (p.1, c)) p.2)
      (fun g (p : ρ × κ) => b p.1 (fun c => g (p.1, c)) p.2) x := by
  intro g
  have hrow (r : ρ) : HasFDerivAt (fun y : ρ × κ → ℝ => fun c => y (r, c))
      (ContinuousLinearMap.pi fun c => ContinuousLinearMap.proj (r, c) :
        (ρ × κ → ℝ) →L[ℝ] (κ → ℝ)) x :=
    hasFDerivAt_pi.mpr fun c => hasFDerivAt_apply (r, c) x
  have hsum := HasFDerivAt.sum fun r (_ : r ∈ (Finset.univ : Finset ρ)) =>
    (h r (fun c => g (r, c))).comp x (hrow r)
  convert hsum using 1
  · funext y; simp only [Finset.sum_apply, Fintype.sum_prod_type, Function.comp]
  · apply ContinuousLinearMap.ext; intro v
    simp [asMap]
    exact Fintype.sum_prod_type _

/-- Two right backward steps for the same operation agree at every coordinate. -/
theorem rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {b₁ b₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h₁ : RightBackward F b₁ x) (h₂ : RightBackward F b₂ x) (g : κ → ℝ) (i : ι) :
    b₁ g i = b₂ g i := by
  classical
  have heval (u : ι → ℝ) : asMap u (fun j => if j = i then (1 : ℝ) else 0) = u i := by
    have h : asMap u (fun j => if j = i then (1 : ℝ) else 0) =
        ∑ j, u j * (if j = i then (1 : ℝ) else 0) := by simp [asMap]
    rw [h, Finset.sum_eq_single i (fun j _ hj => by rw [if_neg hj, mul_zero])
      (fun hi => absurd (Finset.mem_univ i) hi), if_pos rfl, mul_one]
  rw [← heval (b₁ g), ← heval (b₂ g), (h₁ g).unique (h₂ g)]

/-- `nn/functional.rs` `log_softmax` applied independently to each row `r : ρ`. -/
noncomputable def logSoftmaxRows {ρ κ : Type*} [Fintype κ] [Nonempty κ]
    (x : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  logSoftmaxRow (fun c => x (p.1, c)) p.2

/-- `nn/functional_backward.rs` `LogSoftmaxBackward` applied independently to each row `r : ρ`. -/
noncomputable def logSoftmaxRowsBwd {ρ κ : Type*} [Fintype κ]
    (y g : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  logSoftmaxRowBwd (fun c => y (p.1, c)) (fun c => g (p.1, c)) p.2

/-- `nn/functional_backward.rs` `LogSoftmaxBackward` is right for all rows of `log_softmax`. -/
theorem logSoftmaxRows_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (x : ρ × κ → ℝ) :
    RightBackward logSoftmaxRows (logSoftmaxRowsBwd (logSoftmaxRows x)) x :=
  rightBackward_rows fun r => logSoftmaxRow_rightBackward (fun c => x (r, c))

/-- Recording no backward step (zero) for `nn/functional.rs` `log_softmax` is wrong. -/
theorem logSoftmaxRows_zero_wrong :
    ¬ RightBackward (logSoftmaxRows (ρ := Fin 1) (κ := Fin 2)) (fun _ _ => 0) (fun _ => 0) := by
  intro h0
  have heq := rightBackward_unique h0 (logSoftmaxRows_rightBackward (fun _ => 0))
    (fun p => if p.2 = 0 then 1 else 0) (0, 0)
  dsimp only [logSoftmaxRowsBwd, logSoftmaxRowBwd, logSoftmaxRows] at heq
  rw [exp_logSoftmaxRow] at heq
  simp_rw [Fin.sum_univ_two] at heq
  simp at heq
  norm_num at heq

end ProvableContracts.Autograd
