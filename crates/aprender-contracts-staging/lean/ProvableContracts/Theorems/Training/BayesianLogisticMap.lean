import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow

/-! # Bayesian Logistic Regression MAP Gradient, Hessian, and Step Scaling (PMAT-864) -/
namespace ProvableContracts.Theorems.Training.BayesianLogisticMap
open Finset Real

noncomputable def sigmoid (z : ℝ) : ℝ := 1 / (1 + exp (-z))
def linPred {n d : ℕ} (X : Fin n → Fin d → ℝ) (β : Fin d → ℝ) (i : Fin n) : ℝ := ∑ j : Fin d, X i j * β j
noncomputable def logPost {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (β : Fin d → ℝ) : ℝ :=
  (∑ i : Fin n, (y i * log (sigmoid (linPred X β i)) + (1 - y i) * log (1 - sigmoid (linPred X β i)))) -
    (lam / 2) * ∑ j : Fin d, β j ^ 2
noncomputable def logPostGrad {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (β : Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) - lam * β j
noncomputable def negHessQuad {n d : ℕ} (X : Fin n → Fin d → ℝ) (lam : ℝ) (β v : Fin d → ℝ) : ℝ :=
  (∑ i : Fin n, sigmoid (linPred X β i) * (1 - sigmoid (linPred X β i)) * (∑ j : Fin d, X i j * v j) ^ 2) +
    lam * ∑ j : Fin d, v j ^ 2
noncomputable def buggyGrad (n : ℕ) {d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (β : Fin d → ℝ) (j : Fin d) : ℝ :=
  (1 / (n : ℝ)) * (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) - lam * β j

lemma one_sub_sigmoid (z : ℝ) : 1 - sigmoid z = exp (-z) / (1 + exp (-z)) := by
  unfold sigmoid; have h : (1 + exp (-z)) ≠ 0 := by positivity
  field_simp; ring
lemma blm_sigmoid_bounds (z : ℝ) : 0 < sigmoid z ∧ sigmoid z < 1 :=
  ⟨by unfold sigmoid; positivity, by have h : 0 < 1 - sigmoid z := (by rw [one_sub_sigmoid]; positivity); linarith⟩

lemma hasDerivAt_sigmoid (z : ℝ) : HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  have h1 : HasDerivAt (fun t => 1 + exp (-t)) (-(exp (-z))) z := by
    simpa using ((hasDerivAt_id z).neg.exp.const_add (1 : ℝ))
  have h2 : HasDerivAt (fun t => (1 + exp (-t))⁻¹) (-(-(exp (-z))) / (1 + exp (-z)) ^ 2) z := h1.inv (by positivity)
  have hfun : (fun t => (1 + exp (-t))⁻¹) = sigmoid := funext fun t => by simp [sigmoid, one_div]
  rw [hfun] at h2; convert h2 using 1
  have hpos : (1 + exp (-z)) ≠ 0 := by positivity
  rw [one_sub_sigmoid]; unfold sigmoid; field_simp

lemma hasDerivAt_logLikElem (y z : ℝ) :
    HasDerivAt (fun t => y * log (sigmoid t) + (1 - y) * log (1 - sigmoid t)) (y - sigmoid z) z := by
  have hfun : (fun t => y * log (sigmoid t) + (1 - y) * log (1 - sigmoid t)) =
      (fun t => -(1 - y) * t - log (1 + exp (-t))) := funext fun t => by
    have h1 : log (sigmoid t) = -log (1 + exp (-t)) := by unfold sigmoid; rw [one_div, log_inv]
    have h2 : log (1 - sigmoid t) = -t - log (1 + exp (-t)) := by
      rw [one_sub_sigmoid, log_div (exp_pos _).ne' (by positivity), log_exp]
    rw [h1, h2]; ring
  rw [hfun]
  have hb : HasDerivAt (fun t => log (1 + exp (-t))) (-(exp (-z)) / (1 + exp (-z))) z := by
    simpa using (((hasDerivAt_id z).neg.exp.const_add (1 : ℝ)).log (by positivity))
  convert ((hasDerivAt_id z).const_mul (-(1 - y))).sub hb using 1
  have hpos : (1 + exp (-z)) ≠ 0 := by positivity
  unfold sigmoid; field_simp; ring

/-- `equations.C-LOGPOST-GRADIENT`: exact coordinate derivative of un-normalized log-posterior. -/
theorem blm_logpost_gradient {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ) (lam : ℝ) (β : Fin d → ℝ) (k : Fin d) :
    HasDerivAt (fun t => logPost X y lam (Function.update β k t)) (logPostGrad X y lam β k) (β k) := by
  have hlin : ∀ i : Fin n, HasDerivAt (fun t => linPred X (Function.update β k t) i) (X i k) (β k) := fun i => by
    have hs : HasDerivAt (fun t => ∑ j : Fin d, X i j * Function.update β k t j)
        (∑ j : Fin d, if j = k then X i k else 0) (β k) := HasDerivAt.fun_sum fun j _ => by
      by_cases hjk : j = k
      · subst hjk; simpa [Function.update_self] using (hasDerivAt_id (β j)).const_mul (X i j)
      · simpa [Function.update_of_ne hjk, hjk] using hasDerivAt_const (β k) (X i j * β j)
    simpa [linPred] using hs
  have hdata : HasDerivAt (fun t => ∑ i : Fin n, (y i * log (sigmoid (linPred X (Function.update β k t) i)) +
      (1 - y i) * log (1 - sigmoid (linPred X (Function.update β k t) i))))
      (∑ i : Fin n, X i k * (y i - sigmoid (linPred X β i))) (β k) := by
    have hs := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (hasDerivAt_logLikElem (y i) _).comp (β k) (hlin i)
    convert hs using 1; exact Finset.sum_congr rfl fun i _ => by simp [Function.update_eq_self]; ring
  have hprior : HasDerivAt (fun t => (lam / 2) * ∑ j : Fin d, (Function.update β k t j) ^ 2) (lam * β k) (β k) := by
    have hsq : HasDerivAt (fun t => ∑ j : Fin d, (Function.update β k t j) ^ 2)
        (∑ j : Fin d, if j = k then 2 * β k else 0) (β k) := HasDerivAt.fun_sum fun j _ => by
      by_cases hjk : j = k
      · subst hjk; simpa [Function.update_self] using hasDerivAt_pow 2 (β j)
      · simpa [Function.update_of_ne hjk, hjk] using hasDerivAt_const (β k) (β j ^ 2)
    convert hsq.const_mul (lam / 2) using 1; simp; ring
  exact hdata.sub hprior

/-- `equations.C-HESSIAN-SAME-POSTERIOR`, `BLM-INV-001`: negative directional Hessian is `vᵀ(XᵀWX + λI)v` and SPD. -/
theorem blm_hessian_same_posterior {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (β v : Fin d → ℝ) (hlam : 0 < lam) :
    HasDerivAt (fun t => -(∑ j : Fin d, v j * logPostGrad X y lam (fun r => β r + t * v r) j))
      (negHessQuad X lam β v) 0 ∧
    lam * ∑ j : Fin d, v j ^ 2 ≤ negHessQuad X lam β v ∧
    ((∃ j : Fin d, v j ≠ 0) → 0 < negHessQuad X lam β v) := by
  let w : Fin n → ℝ := fun i => sigmoid (linPred X β i) * (1 - sigmoid (linPred X β i))
  let u : Fin n → ℝ := fun i => ∑ r : Fin d, X i r * v r
  have hlin : ∀ i : Fin n, HasDerivAt (fun t => linPred X (fun r => β r + t * v r) i) (u i) 0 := fun i =>
    HasDerivAt.fun_sum fun r _ => by
      simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (v r)).const_add (β r)).const_mul (X i r)
  have hgrad : ∀ j : Fin d, HasDerivAt (fun t => logPostGrad X y lam (fun r => β r + t * v r) j)
      ((∑ i : Fin n, X i j * -(w i * u i)) - lam * v j) 0 := fun j => by
    have hd := HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
      ((((hasDerivAt_sigmoid _).comp 0 (hlin i)).const_sub (y i)).const_mul (X i j))
    have hp : HasDerivAt (fun t => lam * (β j + t * v j)) (lam * v j) 0 := by
      simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (v j)).const_add (β j)).const_mul lam
    convert hd.sub hp using 1; simp [w, u, linPred]
  have hderiv : HasDerivAt (fun t => -(∑ j : Fin d, v j * logPostGrad X y lam (fun r => β r + t * v r) j))
      (negHessQuad X lam β v) 0 := by
    have hs := (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hgrad j).const_mul (v j)).neg
    convert hs using 1
    have hsplit : -(∑ j : Fin d, v j * ((∑ i : Fin n, X i j * -(w i * u i)) - lam * v j)) =
        (∑ j : Fin d, v j * (lam * v j)) - ∑ j : Fin d, ∑ i : Fin n, v j * (X i j * -(w i * u i)) := by
      simp only [mul_sub, Finset.sum_sub_distrib, neg_sub, Finset.mul_sum]
    have hswap : ∑ j : Fin d, ∑ i : Fin n, v j * (X i j * -(w i * u i)) = -(∑ i : Fin n, w i * u i ^ 2) := by
      rw [Finset.sum_comm, ← Finset.sum_neg_distrib]; refine Finset.sum_congr rfl fun i _ => ?_
      have hf : ∀ j : Fin d, v j * (X i j * -(w i * u i)) = (X i j * v j) * -(w i * u i) := fun j => by ring
      simp_rw [hf, ← Finset.sum_mul]; change u i * -(w i * u i) = -(w i * u i ^ 2); ring
    have hp : ∑ j : Fin d, v j * (lam * v j) = lam * ∑ j : Fin d, v j ^ 2 := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, hswap, hp]; change (∑ i, w i * u i ^ 2) + lam * ∑ j, v j ^ 2 = _; ring
  have hnn : 0 ≤ ∑ i : Fin n, w i * u i ^ 2 := Finset.sum_nonneg fun i _ => by
    have hb := blm_sigmoid_bounds (linPred X β i)
    exact mul_nonneg (mul_nonneg hb.1.le (by linarith [hb.2])) (sq_nonneg _)
  refine ⟨hderiv, by change _ ≤ (∑ i, w i * u i ^ 2) + lam * ∑ j, v j ^ 2; linarith, fun ⟨j, hj⟩ => ?_⟩
  have hsq : 0 < ∑ r : Fin d, v r ^ 2 := lt_of_lt_of_le (sq_pos_of_ne_zero hj)
    (Finset.single_le_sum (fun r _ => sq_nonneg (v r)) (Finset.mem_univ j))
  have hlv := mul_pos hlam hsq; change 0 < (∑ i, w i * u i ^ 2) + lam * ∑ r, v r ^ 2; linarith

/-- `equations.C-MAP-PRECISION`, `BLM-CLS-002`: MAP targets `λ`, never `n·λ` (PMAT-864). -/
theorem blm_map_precision {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (β : Fin d → ℝ) (hn : 2 ≤ n) (hlam : 0 < lam) :
    (logPostGrad X y lam β = 0 ↔ ∀ j : Fin d, (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) = lam * β j) ∧
    (buggyGrad n X y lam β = 0 ↔ ∀ j : Fin d, (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) = ((n : ℝ) * lam) * β j) ∧
    ((∃ j : Fin d, β j ≠ 0) → ¬ (logPostGrad X y lam β = 0 ∧ buggyGrad n X y lam β = 0)) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
  have h1 : logPostGrad X y lam β = 0 ↔ ∀ j : Fin d, (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) = lam * β j := by
    simp [funext_iff, logPostGrad, sub_eq_zero]
  have h2 : buggyGrad n X y lam β = 0 ↔ ∀ j : Fin d, (∑ i : Fin n, X i j * (y i - sigmoid (linPred X β i))) = ((n : ℝ) * lam) * β j := by
    simp only [funext_iff, Pi.zero_apply, buggyGrad, sub_eq_zero, one_div]
    refine forall_congr' fun j => ⟨fun h => ?_, fun h => ?_⟩
    · have := congrArg ((n : ℝ) * ·) h; field_simp [hn_pos.ne'] at this ⊢; linarith
    · field_simp [hn_pos.ne']; linarith
  refine ⟨h1, h2, fun ⟨j, hj⟩ ⟨hg, hb⟩ => ?_⟩
  have heq : lam * β j = ((n : ℝ) * lam) * β j := (h1.mp hg j).symm.trans (h2.mp hb j)
  have hn1 : (n : ℝ) - 1 ≠ 0 := by have h2n : (2 : ℝ) ≤ (n : ℝ) := (by exact_mod_cast hn); linarith
  exact mul_ne_zero (mul_ne_zero hn1 hlam.ne') hj (by linarith)

/-- `BLM-INV-003`: uniform positive step scaling `η / n` preserves the exact fixed point. -/
theorem blm_step_scaling_fixed_point {n d : ℕ} (X : Fin n → Fin d → ℝ) (y : Fin n → ℝ)
    (lam η : ℝ) (β : Fin d → ℝ) (hη : 0 < η) (hn : 0 < n) :
    (fun j => β j + (η / (n : ℝ)) * logPostGrad X y lam β j) = β ↔ logPostGrad X y lam β = 0 := by
  have hpos : η / (n : ℝ) ≠ 0 := div_ne_zero hη.ne' (Nat.cast_ne_zero.mpr hn.ne')
  simp [funext_iff, hpos]

end ProvableContracts.Theorems.Training.BayesianLogisticMap
