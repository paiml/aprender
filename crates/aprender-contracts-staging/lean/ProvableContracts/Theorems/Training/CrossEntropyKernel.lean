import ProvableContracts.Theorems.CrossEntropy.SoftmaxBackward
import Mathlib.Logic.Equiv.Fin.Basic

namespace ProvableContracts.Theorems.Training.CrossEntropyKernel
open Real Finset ProvableContracts.CrossEntropy

noncomputable def logSoftmaxShifted {n : ℕ} (z : RVec n) (m : ℝ) (i : Fin n) : ℝ :=
  (z i - m) - Real.log (∑ j : Fin n, Real.exp (z j - m))
/-- `OBLIG-LOG-SOFTMAX-DECOMPOSITION` & `equations.log_softmax`. -/
theorem log_softmax_decomposition {n : ℕ} (z : RVec (n + 1)) (m : ℝ) (i : Fin (n + 1)) :
    Real.log (softmax z i) = z i - Real.log (∑ j : Fin (n + 1), Real.exp (z j)) ∧
    logSoftmaxShifted z m i = log_softmax z i := by
  have hZ : 0 < ∑ j : Fin (n + 1), Real.exp (z j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty
  refine ⟨by unfold softmax; rw [Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt hZ), Real.log_exp], ?_⟩
  unfold logSoftmaxShifted log_softmax
  have hsum : (∑ j : Fin (n + 1), Real.exp (z j - m)) = (∑ j : Fin (n + 1), Real.exp (z j)) * Real.exp (-m) := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by rw [sub_eq_add_neg, Real.exp_add]
  rw [hsum, Real.log_mul (ne_of_gt hZ) (ne_of_gt (Real.exp_pos (-m))), Real.log_exp]; ring

/-- `CE-BND-004`: Bounded finite logits `|z i| ≤ M` give `0 ≤ CE ≤ 2*M + log C`. -/
theorem ce_finite_bounded {C : ℕ} (hC : 0 < C) (t z : RVec C) (M : ℝ)
    (hz : ∀ i, |z i| ≤ M) (ht : ∀ i, 0 ≤ t i) (hsum : ∑ i : Fin C, t i = 1) :
    0 ≤ cross_entropy t z ∧ cross_entropy t z ≤ 2 * M + Real.log C := by
  haveI : Nonempty (Fin C) := ⟨⟨0, hC⟩⟩
  have hZ : 0 < ∑ j : Fin C, Real.exp (z j) := Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty
  have hCpos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  refine ⟨?_, ?_⟩
  · unfold cross_entropy; rw [neg_nonneg]
    refine Finset.sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (ht i) ?_
    unfold log_softmax; rw [sub_nonpos, ← Real.log_exp (z i)]
    exact Real.log_le_log (Real.exp_pos _) (Finset.single_le_sum (fun j _ => le_of_lt (Real.exp_pos _)) (Finset.mem_univ i))
  · have hZle : ∑ j : Fin C, Real.exp (z j) ≤ (C : ℝ) * Real.exp M := by
      calc ∑ j : Fin C, Real.exp (z j) ≤ ∑ _ : Fin C, Real.exp M :=
            Finset.sum_le_sum fun j _ => Real.exp_le_exp.mpr (le_of_abs_le (hz j))
        _ = (C : ℝ) * Real.exp M := by simp
    have hlogZ : Real.log (∑ j : Fin C, Real.exp (z j)) ≤ Real.log C + M := by
      have h := Real.log_le_log hZ hZle
      rwa [Real.log_mul (ne_of_gt hCpos) (ne_of_gt (Real.exp_pos M)), Real.log_exp] at h
    unfold cross_entropy
    calc -(∑ i : Fin C, t i * log_softmax z i) = ∑ i : Fin C, t i * (-log_softmax z i) := by
          rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      _ ≤ ∑ i : Fin C, t i * (2 * M + Real.log C) := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (by have hlo : -M ≤ z i := neg_le_of_abs_le (hz i); unfold log_softmax; linarith) (ht i)
      _ = 2 * M + Real.log C := by rw [← Finset.sum_mul, hsum, one_mul]

def chunkedSum8 {k : ℕ} (f : Fin (k * 8) → ℝ) : ℝ := ∑ c : Fin k, ∑ l : Fin 8, f (finProdFinEquiv (c, l))
noncomputable def lseSimd8 {k : ℕ} (z : RVec (k * 8)) : ℝ := Real.log (chunkedSum8 fun i => Real.exp (z i))
noncomputable def ceSimd8 {k : ℕ} (t z : RVec (k * 8)) : ℝ := -(chunkedSum8 fun i => t i * (z i - lseSimd8 z))
noncomputable def cePerturbed {n : ℕ} (t z δ : RVec n) : ℝ := -(∑ i : Fin n, t i * (log_softmax z i + δ i))
/-- `CE-EQ-005`: 8-lane SIMD LSE/CE equals scalar and per-class rounding is bounded. -/
theorem ce_simd_equiv_and_rounding {k : ℕ} (t z δ : RVec (k * 8)) (ε : ℝ)
    (ht : ∀ i, 0 ≤ t i) (hδ : ∀ i, |δ i| ≤ ε) :
    lseSimd8 z = Real.log (∑ i : Fin (k * 8), Real.exp (z i)) ∧
    ceSimd8 t z = cross_entropy t z ∧
    |cePerturbed t z δ - cross_entropy t z| ≤ (∑ i : Fin (k * 8), t i) * ε := by
  have hchunk : ∀ f : Fin (k * 8) → ℝ, chunkedSum8 f = ∑ i : Fin (k * 8), f i := fun f => by
    unfold chunkedSum8; rw [← Fintype.sum_prod_type', Equiv.sum_comp finProdFinEquiv f]
  have hlse : lseSimd8 z = Real.log (∑ i : Fin (k * 8), Real.exp (z i)) := by unfold lseSimd8; rw [hchunk]
  refine ⟨hlse, by unfold ceSimd8 cross_entropy log_softmax; rw [hchunk, hlse], ?_⟩
  have hdiff : cePerturbed t z δ - cross_entropy t z = -(∑ i : Fin (k * 8), t i * δ i) := by
    unfold cePerturbed cross_entropy; simp_rw [mul_add, Finset.sum_add_distrib]; ring
  rw [hdiff, abs_neg]
  calc |∑ i : Fin (k * 8), t i * δ i| ≤ ∑ i : Fin (k * 8), |t i * δ i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin (k * 8), t i * ε := Finset.sum_le_sum fun i _ => by
        rw [abs_mul, abs_of_nonneg (ht i)]; exact mul_le_mul_of_nonneg_left (hδ i) (ht i)
    _ = (∑ i : Fin (k * 8), t i) * ε := (Finset.sum_mul _ _ _).symm

inductive Reduction | mean | sum | none
noncomputable def reductionScale (r : Reduction) (batch : ℕ) (upstream : ℝ) : ℝ :=
  match r with | .mean => 1 / (batch : ℝ) | .sum => 1 | .none => upstream
/-- `F-AUTOGRAD-CE-REDUCTION-001`: Reduced one-hot CE gradient (`Sum` scales by `1`). -/
theorem ce_reduction_backward {n : ℕ} (r : Reduction) (batch : ℕ) (upstream : ℝ)
    (z : RVec (n + 1)) (k i : Fin (n + 1)) :
    HasDerivAt (fun x => reductionScale r batch upstream * cross_entropy (onehotVec k) (Function.update z i x))
      ((softmax z i - onehot k i) * reductionScale r batch upstream) (z i) ∧
    reductionScale Reduction.sum batch upstream = 1 :=
  ⟨by simpa [mul_comm] using (cross_entropy_onehot_backward z k i).const_mul (reductionScale r batch upstream), rfl⟩

noncomputable def smoothedTarget {C : ℕ} (ε : ℝ) (k : Fin C) : RVec C :=
  fun i => (if i = k then 1 - ε else 0) + ε / (C : ℝ)
/-- `OBLIG-CE-LABEL-SMOOTHING-UNIFORM-MASS` & `equations.cross_entropy`. -/
theorem ce_label_smoothing {n : ℕ} (ε : ℝ) (z : RVec (n + 1)) (k i : Fin (n + 1)) :
    (∑ j : Fin (n + 1), smoothedTarget ε k j = 1) ∧
    (0 ≤ ε → ε ≤ 1 → ∀ j : Fin (n + 1), 0 ≤ smoothedTarget ε k j) ∧
    (cross_entropy (smoothedTarget ε k) z =
      -(1 - ε) * log_softmax z k - (ε / ((n + 1 : ℕ) : ℝ)) * ∑ j : Fin (n + 1), log_softmax z j) ∧
    (cross_entropy (smoothedTarget 0 k) z = cross_entropy (onehotVec k) z) ∧
    HasDerivAt (fun x => cross_entropy (smoothedTarget ε k) (Function.update z i x))
      (softmax z i - smoothedTarget ε k i) (z i) := by
  classical
  have hsum : ∑ j : Fin (n + 1), smoothedTarget ε k j = 1 := by
    unfold smoothedTarget; rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ k (fun _ => 1 - ε)]
    have hCne : ((n : ℝ) + 1) ≠ 0 := by positivity
    simp; field_simp; ring
  have hnonneg : 0 ≤ ε → ε ≤ 1 → ∀ j : Fin (n + 1), 0 ≤ smoothedTarget ε k j := fun h0 h1 j => by
    unfold smoothedTarget; have hdiv : 0 ≤ ε / ((n : ℝ) + 1) := div_nonneg h0 (by positivity)
    by_cases hj : j = k <;> simp [hj] <;> linarith
  have htorch : cross_entropy (smoothedTarget ε k) z =
      -(1 - ε) * log_softmax z k - (ε / ((n + 1 : ℕ) : ℝ)) * ∑ j : Fin (n + 1), log_softmax z j := by
    unfold cross_entropy smoothedTarget; simp_rw [add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [show (∑ j : Fin (n + 1), (if j = k then 1 - ε else 0) * log_softmax z j) =
        ∑ j : Fin (n + 1), if j = k then (1 - ε) * log_softmax z j else 0 from
      Finset.sum_congr rfl fun j _ => by by_cases h : j = k <;> simp [h]]
    simp [Finset.sum_ite_eq']; ring
  have heps0 : cross_entropy (smoothedTarget 0 k) z = cross_entropy (onehotVec k) z := by
    unfold cross_entropy smoothedTarget onehotVec
    congr 1; exact Finset.sum_congr rfl fun j _ => by by_cases h : j = k <;> simp [h]
  refine ⟨hsum, hnonneg, htorch, heps0, ?_⟩
  set rest : ℝ := ∑ x ∈ univ \ {i}, Real.exp (z x)
  have hrest : 0 ≤ rest := Finset.sum_nonneg fun j _ => le_of_lt (Real.exp_pos (z j))
  have hkey : ∀ x : ℝ, (∑ j : Fin (n + 1), Real.exp ((Function.update z i x) j)) = Real.exp x + rest := fun x => by
    have happ : (fun j : Fin (n + 1) => Real.exp ((Function.update z i x) j)) =
        Function.update (fun j => Real.exp (z j)) i (Real.exp x) := by
      funext j; by_cases hj : j = i; · subst hj; simp
      · simp [Function.update, hj]
    rw [happ, Finset.sum_update_of_mem (Finset.mem_univ i)]
  have hZ : ∑ j : Fin (n + 1), Real.exp (z j) = Real.exp (z i) + rest := by
    have h := hkey (z i); rwa [Function.update_eq_self] at h
  have hsm : softmax z i = Real.exp (z i) / (Real.exp (z i) + rest) := by unfold softmax; rw [hZ]
  set q : RVec (n + 1) := smoothedTarget ε k
  set restQ : ℝ := ∑ x ∈ univ \ {i}, q x * z x
  have hfun : (fun x => cross_entropy q (Function.update z i x)) = fun x => Real.log (Real.exp x + rest) - (q i * x + restQ) := by
    funext x; unfold cross_entropy log_softmax
    simp_rw [hkey x, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul]
    have happ : (fun j : Fin (n + 1) => q j * (Function.update z i x) j) = Function.update (fun j => q j * z j) i (q i * x) := by
      funext j; by_cases hj : j = i; · subst hj; simp
      · simp [Function.update, hj]
    rw [happ, Finset.sum_update_of_mem (Finset.mem_univ i)]; ring
  rw [hfun]; have hlog := hasDerivAt_log_exp_add_const rest (z i) hrest; rw [← hsm] at hlog
  exact hlog.sub (by simpa [mul_one] using ((hasDerivAt_id (z i)).const_mul (q i)).add_const restQ)

end ProvableContracts.Theorems.Training.CrossEntropyKernel
