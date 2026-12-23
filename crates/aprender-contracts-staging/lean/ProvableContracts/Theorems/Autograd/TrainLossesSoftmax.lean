import ProvableContracts.Theorems.Autograd.TrainLosses
import ProvableContracts.Theorems.CrossEntropy.SoftmaxBackward
import Mathlib.Algebra.BigOperators.Field

/-! # Training Loss Gradients (Cross-Entropy and Causal LM)
Proves over ℝ how `CrossEntropyLoss::forward` (`cross_entropy.rs`) and `CausalLMLoss::forward`
(`causal_lm.rs`) relate to true Fréchet derivatives, reusing `SoftmaxBackward.lean`. -/

namespace ProvableContracts.Autograd

open scoped Topology
open ContinuousLinearMap (proj sum_apply smul_apply comp_apply zero_apply pi_apply)
open CrossEntropy (softmax onehot onehotVec ce_onehot cross_entropy log_softmax
  cross_entropy_onehot_eq cross_entropy_onehot_backward)

/-- Differentiability plus coordinate-slice derivatives gives `HasFDerivAt F (asMap g) z`
    (bridges `SoftmaxBackward.lean` to Fréchet derivatives). -/
theorem hasFDerivAt_of_slices {ι : Type*} [Fintype ι] [DecidableEq ι] {F : (ι → ℝ) → ℝ}
    {g z : ι → ℝ} (hdiff : DifferentiableAt ℝ F z)
    (hslice : ∀ i, HasDerivAt (fun s => F (Function.update z i s)) (g i) (z i)) :
    HasFDerivAt F (asMap g) z := by
  have hF := hdiff.hasFDerivAt
  have hcol (i : ι) : fderiv ℝ F z (Pi.single i (1 : ℝ)) = g i := by
    have hu : HasDerivAt (Function.update z i) (Pi.single i (1 : ℝ) : ι → ℝ) (z i) := by
      convert (hasFDerivAt_update z (z i)).hasDerivAt using 1
      ext j
      by_cases hji : j = i
      · subst hji
        simp only [pi_apply, Pi.single_eq_same, ContinuousLinearMap.id_apply]
      · simp only [pi_apply, Pi.single_eq_of_ne hji, zero_apply]
    have hF' : HasFDerivAt F (fderiv ℝ F z) (Function.update z i (z i)) := by
      rwa [Function.update_eq_self]
    exact (hF'.comp_hasDerivAt (z i) hu).unique (hslice i)
  have hmap : fderiv ℝ F z = asMap g := by
    ext v
    rw [← ContinuousLinearMap.sum_comp_single ℝ (fun _ : ι => ℝ) (fderiv ℝ F z) v, asMap_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hs : ContinuousLinearMap.single ℝ (fun _ : ι => ℝ) i (v i) =
        v i • (Pi.single i (1 : ℝ) : ι → ℝ) := by
      have h1 := map_smul (ContinuousLinearMap.single ℝ (fun _ : ι => ℝ) i) (v i) (1 : ℝ)
      rw [smul_eq_mul, mul_one] at h1
      exact h1
    rw [comp_apply, hs, map_smul, smul_eq_mul, hcol i, mul_comm]
  rwa [hmap] at hF

example : HasFDerivAt (fun w : Fin 1 → ℝ => w 0) (asMap (fun _ => (1 : ℝ))) (fun _ => 2) :=
  hasFDerivAt_of_slices (proj 0 : (Fin 1 → ℝ) →L[ℝ] ℝ).differentiableAt (fun i => by
    rw [Fin.eq_zero i]
    simpa only [Function.update_self] using hasDerivAt_id' (2 : ℝ))

/-- Subtracting any shift `m` leaves softmax unchanged (`cross_entropy.rs`, `causal_lm.rs`). -/
theorem softmax_shift {n : ℕ} (z : RVec n) (m : ℝ) (i : Fin n) :
    Real.exp (z i - m) / ∑ j : Fin n, Real.exp (z j - m) = softmax z i := by
  unfold softmax
  simp only [sub_eq_add_neg, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos (-m)).ne'

/-- Softmax probability equals `exp(-cross_entropy (onehotVec k) z)` (`SoftmaxBackward.lean`). -/
theorem exp_neg_ce_onehot {n : ℕ} (k : Fin n) (z : RVec n) :
    Real.exp (-cross_entropy (onehotVec k) z) = softmax z k := by
  have hZ : 0 < ∑ j : Fin n, Real.exp (z j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩
  rw [cross_entropy_onehot_eq, ce_onehot, neg_sub, Real.exp_sub, Real.exp_log hZ, softmax]

/-- Entries of `onehotVec k` sum to `1` (`SoftmaxBackward.lean`, `onehotVec`). -/
theorem sum_onehotVec {n : ℕ} (k : Fin n) : ∑ j, onehotVec k j = 1 := by
  unfold onehotVec
  rw [Fintype.sum_eq_single k]
  · exact if_pos rfl
  · intro _ hjk
    exact if_neg hjk

/-- Uniform `Fin 2` logits `(0, 0)` give softmax probability `1 / 2` (`SoftmaxBackward.lean`). -/
theorem softmax_zero_two : softmax (0 : RVec 2) 0 = 1 / 2 := by
  simp [softmax]

/-- Exact gradient of `cross_entropy t` is `(∑ t) * softmax z - t` (`CrossEntropyLoss::forward`,
    `cross_entropy.rs`, reusing `cross_entropy_onehot_backward`). -/
theorem ce_hasFDerivAt {n : ℕ} (t z : RVec n) :
    HasFDerivAt (cross_entropy t) (asMap (fun i => (∑ j, t j) * softmax z i - t i)) z := by
  cases n with
  | zero =>
    rw [show cross_entropy t = fun _ => 0 from funext fun _ => by simp [cross_entropy],
        show asMap (fun i : Fin 0 => (∑ j, t j) * softmax z i - t i) = 0 from by
          ext _
          simp [asMap]]
    exact hasFDerivAt_const 0 z
  | succ m =>
    have hone (k : Fin (m + 1)) :
        HasFDerivAt (cross_entropy (onehotVec k)) (asMap (fun i => softmax z i - onehot k i)) z :=
      hasFDerivAt_of_slices (by
        rw [show cross_entropy (onehotVec k) = fun w => Real.log (∑ j, Real.exp (w j)) - w k from
          funext fun w => cross_entropy_onehot_eq w k]
        have hZ : 0 < ∑ j : Fin (m + 1), Real.exp (z j) :=
          Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
        exact ((hasFDerivAt_sum_coord fun j =>
          Real.hasDerivAt_exp (z j)).differentiableAt.log hZ.ne').fun_sub
          (proj k : RVec (m + 1) →L[ℝ] ℝ).differentiableAt)
        (fun i => cross_entropy_onehot_backward z k i)
    have hdec : cross_entropy t = fun w => ∑ k, t k * cross_entropy (onehotVec k) w := by
      funext w
      simp_rw [cross_entropy_onehot_eq]
      simp only [ce_onehot, cross_entropy, log_softmax, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    have hmap : (∑ k, t k • asMap (fun i => softmax z i - onehot k i)) =
        asMap (fun i => (∑ j, t j) * softmax z i - t i) := by
      ext v
      simp only [sum_apply, smul_apply, smul_eq_mul, asMap_apply, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [← mul_assoc, ← Finset.sum_mul]
      congr 1
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
      congr 1
      rw [Fintype.sum_eq_single i]
      · unfold onehot
        rw [if_pos rfl, mul_one]
      · intro k hki
        unfold onehot
        rw [if_neg (Ne.symm hki), mul_zero]
    rw [hdec, ← hmap]
    exact HasFDerivAt.fun_sum fun k _ => (hasDerivAt_const_mul (t k)).comp_hasFDerivAt z (hone k)

/-- When `∑ t = 1`, `CrossEntropyLoss::forward` (`cross_entropy.rs`) has gradient `softmax - t`. -/
theorem ce_backward {n : ℕ} (t z : RVec n) (ht : ∑ j, t j = 1) :
    HasFDerivAt (cross_entropy t) (asMap (fun i => softmax z i - t i)) z := by
  simpa only [ht, one_mul] using ce_hasFDerivAt t z

example : HasFDerivAt (cross_entropy (onehotVec (0 : Fin 2)))
    (asMap (fun i => softmax (0 : RVec 2) i - onehotVec 0 i)) 0 :=
  ce_backward (onehotVec (0 : Fin 2)) 0 (sum_onehotVec 0)

/-- Multi-hot `(1, 1)` on `Fin 2` at `z = 0` falsifies `softmax - t` (`cross_entropy.rs`). -/
theorem ce_needs_probability_targets :
    ¬ HasFDerivAt (cross_entropy (fun _ : Fin 2 => (1 : ℝ)))
      (asMap (fun i => softmax (0 : RVec 2) i - 1)) (0 : RVec 2) := by
  intro h
  have heq := congrFun (asMap_inj (h.unique (ce_hasFDerivAt _ _))) 0
  simp only [Fin.sum_univ_two] at heq
  linarith [softmax_zero_two]

/-- Cross-entropy with `+ ε` inside `log` (`cross_entropy.rs`, `CrossEntropyLoss::forward`). -/
noncomputable def ceEpsValue {n : ℕ} (ε : ℝ) (t z : RVec n) : ℝ :=
  ∑ j, -t j * Real.log (softmax z j + ε)

/-- True one-hot gradient of `ceEpsValue ε` is scaled by `p_k/(p_k+ε)` (`cross_entropy.rs`). -/
theorem ce_eps_onehot_gradient {n : ℕ} {ε : ℝ} (hε : 0 < ε) (k : Fin n) (z : RVec n) :
    HasFDerivAt (ceEpsValue ε (onehotVec k))
      (asMap (fun i => softmax z k / (softmax z k + ε) * (softmax z i - onehotVec k i))) z := by
  have hfeq : ceEpsValue ε (onehotVec k) =
      (fun u => -Real.log (Real.exp (-u) + ε)) ∘ cross_entropy (onehotVec k) := by
    funext w
    rw [Function.comp_apply, exp_neg_ce_onehot]
    unfold ceEpsValue onehotVec
    rw [Fintype.sum_eq_single k]
    · rw [if_pos rfl, neg_mul, one_mul]
    · intro j hjk
      rw [if_neg hjk, neg_zero, zero_mul]
  set u0 := cross_entropy (onehotVec k) z
  have hexp : HasDerivAt (fun u => Real.exp (-u) + ε) (-Real.exp (-u0)) u0 := by
    have h1 := ((Real.hasDerivAt_exp (-u0)).comp u0 (hasDerivAt_neg' u0)).add_const ε
    simpa only [Function.comp_apply, mul_neg_one] using h1
  have hφ : HasDerivAt (fun u => -Real.log (Real.exp (-u) + ε))
      (softmax z k / (softmax z k + ε)) u0 := by
    have hsu : Real.exp (-u0) = softmax z k := exp_neg_ce_onehot k z
    have h2 := (hexp.log (add_pos (Real.exp_pos _) hε).ne').fun_neg
    rw [hsu] at h2
    exact h2.congr_deriv (by ring)
  rw [hfeq, ← smul_asMap]
  exact hφ.comp_hasFDerivAt z (ce_backward _ z (sum_onehotVec k))

example : HasFDerivAt (ceEpsValue (1e-10 : ℝ) (onehotVec (0 : Fin 2)))
    (asMap (fun i => softmax (0 : RVec 2) 0 / (softmax (0 : RVec 2) 0 + 1e-10) *
      (softmax (0 : RVec 2) i - onehotVec 0 i))) 0 :=
  ce_eps_onehot_gradient (by norm_num) 0 0

/-- For `ε > 0`, `CrossEntropyLoss::forward` is inexact for `ceEpsValue` (`cross_entropy.rs`). -/
theorem ce_eps_code_grad_not_exact {ε : ℝ} (hε : 0 < ε) :
    ¬ HasFDerivAt (ceEpsValue ε (onehotVec (0 : Fin 2)))
      (asMap (fun i => softmax (0 : RVec 2) i - onehotVec 0 i)) (0 : RVec 2) := by
  intro h
  have heq := congrFun (asMap_inj (h.unique (ce_eps_onehot_gradient hε 0 0))) 0
  rw [softmax_zero_two, show onehotVec (0 : Fin 2) 0 = 1 from if_pos rfl] at heq
  have h1 : (1 : ℝ) = (1 / 2) / (1 / 2 + ε) :=
    mul_right_cancel₀ (by norm_num : (1 / 2 - 1 : ℝ) ≠ 0) (by rwa [one_mul])
  rw [eq_div_iff (by linarith : (0 : ℝ) < 1 / 2 + ε).ne'] at h1
  linarith

example : ¬ HasFDerivAt (ceEpsValue (1e-10 : ℝ) (onehotVec (0 : Fin 2)))
    (asMap (fun i => softmax (0 : RVec 2) i - onehotVec 0 i)) (0 : RVec 2) :=
  ce_eps_code_grad_not_exact (by norm_num)

/-- Position `pos`'s logit row from flattened `Fin S × Fin V` predictions (`causal_lm.rs`). -/
def row {S V : ℕ} (z : Fin S × Fin V → ℝ) (pos : Fin S) : RVec V := fun i => z (pos, i)

/-- Continuity of one row-softmax entry (`causal_lm.rs`, `CausalLMLoss::softmax`). -/
theorem continuous_row_softmax {S V : ℕ} (pos : Fin S) (k : Fin V) :
    Continuous (fun w : Fin S × Fin V → ℝ => softmax (row w pos) k) :=
  (Real.continuous_exp.comp (continuous_apply (pos, k))).div
    (continuous_finset_sum _ fun j _ => Real.continuous_exp.comp (continuous_apply (pos, j)))
    fun _ => (Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩).ne'

/-- Causal LM mean over all `S` positions (also skipped `tgt ≥ V`), clamped at `1e-10`
    (`causal_lm.rs`, `CausalLMLoss::forward`; `S = 0` gives `NaN` in Rust, `0` in Lean). -/
noncomputable def causalLmValue {S V : ℕ} (tgt : Fin S → ℕ) (z : Fin S × Fin V → ℝ) : ℝ :=
  (∑ pos : Fin S, if h : tgt pos < V then
    -Real.log (max (softmax (row z pos) ⟨tgt pos, h⟩) (1e-10 : ℝ)) else 0) / S

/-- Causal LM gradient `(softmax - onehot) / S` (`0` if skipped; `causal_lm.rs`). -/
noncomputable def causalLmGrad {S V : ℕ} (tgt : Fin S → ℕ) (z : Fin S × Fin V → ℝ)
    (p : Fin S × Fin V) : ℝ :=
  (if tgt p.1 < V then
    softmax (row z p.1) p.2 - if p.2.val = tgt p.1 then 1 else 0 else 0) / S

/-- `CausalLMLoss::forward` (`causal_lm.rs`) is exact when every valid target prob > `1e-10`. -/
theorem causal_lm_backward {S V : ℕ} (tgt : Fin S → ℕ) (z : Fin S × Fin V → ℝ)
    (hprob : ∀ pos, ∀ h : tgt pos < V, (1e-10 : ℝ) < softmax (row z pos) ⟨tgt pos, h⟩) :
    HasFDerivAt (causalLmValue tgt) (asMap (causalLmGrad tgt z)) z := by
  let rCLM (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] RVec V :=
    ContinuousLinearMap.pi fun i => proj (pos, i)
  let term (pos : Fin S) (w : Fin S × Fin V → ℝ) : ℝ := (if h : tgt pos < V then
    -Real.log (max (softmax (row w pos) ⟨tgt pos, h⟩) (1e-10 : ℝ)) else 0) / S
  let Lpos (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] ℝ := if h : tgt pos < V then (S : ℝ)⁻¹ •
    ((asMap (fun i => softmax (row z pos) i - onehotVec ⟨tgt pos, h⟩ i)).comp (rCLM pos)) else 0
  have hterm (pos : Fin S) : HasFDerivAt (term pos) (Lpos pos) z := by
    by_cases h : tgt pos < V
    · let k : Fin V := ⟨tgt pos, h⟩
      have hev : term pos =ᶠ[𝓝 z] fun w => (S : ℝ)⁻¹ * cross_entropy (onehotVec k) (row w pos) :=
        Filter.Eventually.mono
          ((isOpen_lt continuous_const (continuous_row_softmax pos k)).mem_nhds (hprob pos h))
          fun w hw => by
            simp only [term, dif_pos h]
            rw [max_eq_left (le_of_lt hw), ← exp_neg_ce_onehot k (row w pos), Real.log_exp,
              neg_neg, div_eq_inv_mul]
      have hc := (hasDerivAt_const_mul (S : ℝ)⁻¹).comp_hasFDerivAt z (HasFDerivAt.comp z
        (ce_backward (onehotVec k) (row z pos) (sum_onehotVec k)) (rCLM pos).hasFDerivAt)
      simpa only [Lpos, dif_pos h] using hc.congr_of_eventuallyEq hev
    · have h0 : term pos = fun _ => 0 :=
        funext fun _ => by simp only [term, dif_neg h, zero_div]
      simp only [h0, Lpos, dif_neg h]
      exact hasFDerivAt_const 0 z
  have hmap : ∑ pos : Fin S, Lpos pos = asMap (causalLmGrad tgt z) := by
    ext v
    rw [sum_apply, asMap_apply, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun pos _ => ?_
    by_cases h : tgt pos < V
    · simp only [Lpos, dif_pos h, causalLmGrad, if_pos h, smul_apply, comp_apply, smul_eq_mul,
        asMap_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [show rCLM pos v i = v (pos, i) from rfl,
        show onehotVec ⟨tgt pos, h⟩ i = if i.val = tgt pos then 1 else 0 by
          simp only [onehotVec, Fin.ext_iff], div_eq_inv_mul]
      ring
    · simp only [Lpos, dif_neg h, zero_apply, causalLmGrad, if_neg h, zero_div, zero_mul,
        Finset.sum_const_zero]
  rw [show causalLmValue tgt = fun w => ∑ pos, term pos w from
    funext fun _ => Finset.sum_div _ _ _, ← hmap]
  exact HasFDerivAt.fun_sum fun pos _ => hterm pos

example : HasFDerivAt (causalLmValue (S := 1) (V := 2) (fun _ => 0))
    (asMap (causalLmGrad (fun _ => 0) (fun _ => 0))) (fun _ => 0) :=
  causal_lm_backward (fun _ : Fin 1 => 0) (fun _ : Fin 1 × Fin 2 => (0 : ℝ)) (fun pos h => by
    rw [show softmax (row (fun _ : Fin 1 × Fin 2 => (0 : ℝ)) pos) ⟨0, h⟩ = 1 / 2 from
      softmax_zero_two]
    norm_num)

/-- Below `1e-10` clamp (`S=1, V=2`), `CausalLMLoss::forward` (`causal_lm.rs`) is locally const. -/
theorem causal_lm_clamp_wrong :
    let z : Fin 1 × Fin 2 → ℝ := fun p => if p.2 = 0 then 0 else Real.log ((10 : ℝ) ^ 11)
    let tgt : Fin 1 → ℕ := fun _ => 0
    ¬ HasFDerivAt (causalLmValue tgt) (asMap (causalLmGrad tgt z)) z := by
  intro z tgt h
  have hsm : softmax (row z 0) 0 = 1 / (1 + (10 : ℝ) ^ 11) := by
    unfold softmax row
    rw [Fin.sum_univ_two]
    dsimp only [z]
    rw [if_pos rfl, if_neg (by decide : (1 : Fin 2) ≠ 0), Real.exp_zero,
      Real.exp_log (by positivity : (0 : ℝ) < (10 : ℝ) ^ 11)]
  have hlt : softmax (row z 0) 0 < (1e-10 : ℝ) := by
    rw [hsm]
    norm_num
  have hev : causalLmValue tgt =ᶠ[𝓝 z] fun _ => -Real.log (1e-10 : ℝ) / 1 :=
    Filter.Eventually.mono
      ((isOpen_lt (continuous_row_softmax 0 0) continuous_const).mem_nhds hlt)
      fun w hw => by
        simp only [causalLmValue, Fin.sum_univ_one, tgt, Nat.cast_one]
        rw [dif_pos (by norm_num : (0 : ℕ) < 2), Fin.zero_eta, max_eq_right (le_of_lt hw)]
  have h0 : HasFDerivAt (causalLmValue tgt) (asMap (fun _ => 0)) z := by
    rw [show asMap (fun _ : Fin 1 × Fin 2 => (0 : ℝ)) = 0 from by ext _; simp [asMap]]
    exact (hasFDerivAt_const (-Real.log (1e-10 : ℝ) / 1) z).congr_of_eventuallyEq hev
  have heq := congrFun (asMap_inj (h.unique h0)) (0, 0)
  simp only [causalLmGrad, tgt, Nat.cast_one, div_one] at heq
  rw [if_pos (by norm_num : (0 : ℕ) < 2), if_pos (by rfl : ((0 : Fin 2) : ℕ) = 0)] at heq
  linarith [show (1e-10 : ℝ) < 1 by norm_num]

end ProvableContracts.Autograd
