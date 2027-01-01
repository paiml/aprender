import ProvableContracts.Defs.Softmax
import ProvableContracts.Theorems.Softmax.NonNegativity
import ProvableContracts.Theorems.Softmax.PartitionOfUnity
import ProvableContracts.Theorems.Softmax.ShiftInvariance
import ProvableContracts.Defs.CrossEntropy
import ProvableContracts.Theorems.CrossEntropy.NonNegativity
import ProvableContracts.Theorems.CrossEntropy.SoftmaxBackward
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# Knowledge-Distillation Forward-KL Loss (`contracts/kd-loss-forward-kl-v1.yaml`)

Models `entrenar_distill::kd_step::{kd_loss, kd_logit_gradient}` over `ℝ`:
- `forward_kl p q = ∑ᵢ pᵢ · (log pᵢ − log qᵢ)` (forward KL with teacher `p` as outer measure)
- `temp_softmax z T = softmax (z / T)`
- `kd_loss targets s t T α = α · CE(targets, s) + (1 − α) · T² · KL(p_t ‖ p_s)`

Proves 5 proof obligations (`KD-PRE-001`..`KD-INV-005`) plus `kd_forward_kl_soft_target_spec`
and `kd_loss_alpha1_and_shift_invariance`.

## Not Proved
- `KD-FRM-006` Rust shared-slice immutability (`modifies(∅)` / `preserves(s, t, label, T, alpha)`):
  enforced at compile time by Rust's `&[f32]` borrow checker and `test_witnessed`
  (`pmat_868_kd_loss_soft_term_is_forward_kl`); the pure functional Lean model has no mutable heap state.
- IEEE-754 `f32` rounding, probability floor clamping (`1e-9`), temperature clamping (`1e-6`),
  and batch-level Rust loop orchestration (`test_witnessed`).
-/

namespace ProvableContracts.Theorems.Training.KdLossForwardKl

open Real Finset

/-- Forward KL divergence `KL(p ‖ q) = ∑ᵢ pᵢ · (log pᵢ − log qᵢ)`. -/
noncomputable def forward_kl {n : ℕ} (p q : RVec n) : ℝ :=
  ∑ i : Fin n, p i * (Real.log (p i) - Real.log (q i))

/-- Temperature-scaled softmax `softmax(z / T)`. -/
noncomputable def temp_softmax {n : ℕ} (z : RVec n) (T : ℝ) : RVec n :=
  fun i => Softmax.softmax (fun j => z j / T) i

/-- Combined KD loss `α · CE(targets, s) + (1 − α) · T² · KL(p_t ‖ p_s)`.
    Note: `CrossEntropy.cross_entropy targets s` (`ProvableContracts/Defs/CrossEntropy.lean:29`)
    takes raw student logits `s` and applies `log_softmax` internally, matching `CE(softmax(s), label)`. -/
noncomputable def kd_loss {n : ℕ} (targets s t_logits : RVec n) (T α : ℝ) : ℝ :=
  α * CrossEntropy.cross_entropy targets s +
    (1 - α) * T ^ 2 * forward_kl (temp_softmax t_logits T) (temp_softmax s T)

/-! ## Helper lemmas -/

private lemma temp_softmax_shift {n : ℕ} (x : RVec (n + 1)) (T c : ℝ) :
    temp_softmax (fun i => x i + c) T = temp_softmax x T := by
  funext i
  unfold temp_softmax
  have hsh : (fun j => (x j + c) / T) = Softmax.shift (fun j => x j / T) (c / T) := by
    funext j
    simp [Softmax.shift, add_div]
  rw [hsh, Softmax.shift_invariance]

/-! ## Contract-bound theorems (`KD-PRE-001` .. `KD-FRM-006`) -/

/-- `KD-PRE-001`: Under `T > 0` and non-empty matching vocab (`n + 1`), `T² > 0` and both
    temperature-scaled softmax distributions are strictly positive and sum to `1`. -/
theorem kd_precondition_well_defined {n : ℕ} (s t : RVec (n + 1)) (T : ℝ) (hT : 0 < T) :
    0 < T ^ 2 ∧
      (∀ i : Fin (n + 1), 0 < temp_softmax s T i ∧ 0 < temp_softmax t T i) ∧
      (∑ i : Fin (n + 1), temp_softmax s T i = 1) ∧
      (∑ i : Fin (n + 1), temp_softmax t T i = 1) :=
  ⟨sq_pos_of_pos hT,
   fun i => ⟨Softmax.softmax_pos _ i, Softmax.softmax_pos _ i⟩,
   Softmax.partition_of_unity _,
   Softmax.partition_of_unity _⟩

/-- `KD-BND-003` & `forward_kl_soft_target`: Gibbs' inequality — forward KL divergence
    `KL(p ‖ q) ≥ 0` for all strictly positive distributions summing to `1`. -/
theorem kd_forward_kl_gibbs_nonneg {n : ℕ} (p q : RVec n)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hsum_p : ∑ i : Fin n, p i = 1) (hsum_q : ∑ i : Fin n, q i = 1) :
    0 ≤ forward_kl p q := by
  have hterm : ∀ i : Fin n, p i - q i ≤ p i * (Real.log (p i) - Real.log (q i)) := fun i => by
    have hlog := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
    rw [Real.log_div (hq i).ne' (hp i).ne'] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog (hp i).le
    have hsimp : p i * (q i / p i - 1) = q i - p i := by field_simp [(hp i).ne']
    linarith
  have hsum : ∑ i : Fin n, (p i - q i) ≤ forward_kl p q := Finset.sum_le_sum (fun i _ => hterm i)
  rw [Finset.sum_sub_distrib, hsum_p, hsum_q, sub_self] at hsum
  exact hsum

/-- `KD-POST-002` & `kd_loss_total`: Soft-target forward KL, its `T²`-scaled term, and the
    combined KD loss are all non-negative for `α ∈ [0, 1]`, with exact `α = 1` (pure CE)
    and `α = 0` (`T² · KL`) boundary identities. -/
theorem kd_postcondition_forward_kl_nonneg {n : ℕ} (targets s t_logits : RVec (n + 1)) (T α : ℝ)
    (ht : ∀ i, 0 ≤ targets i) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    0 ≤ forward_kl (temp_softmax t_logits T) (temp_softmax s T) ∧
      0 ≤ T ^ 2 * forward_kl (temp_softmax t_logits T) (temp_softmax s T) ∧
      0 ≤ kd_loss targets s t_logits T α ∧
      kd_loss targets s t_logits T 1 = CrossEntropy.cross_entropy targets s ∧
      kd_loss targets s t_logits T 0 =
        T ^ 2 * forward_kl (temp_softmax t_logits T) (temp_softmax s T) := by
  have hkl : 0 ≤ forward_kl (temp_softmax t_logits T) (temp_softmax s T) :=
    kd_forward_kl_gibbs_nonneg _ _
      (fun i => Softmax.softmax_pos _ i) (fun i => Softmax.softmax_pos _ i)
      (Softmax.partition_of_unity _) (Softmax.partition_of_unity _)
  have ht2kl : 0 ≤ T ^ 2 * forward_kl (temp_softmax t_logits T) (temp_softmax s T) :=
    mul_nonneg (sq_nonneg T) hkl
  refine ⟨hkl, ht2kl, ?_, ?_, ?_⟩
  · unfold kd_loss
    rw [mul_assoc]
    exact add_nonneg (mul_nonneg hα0 (CrossEntropy.cross_entropy_nonneg targets s ht))
      (mul_nonneg (sub_nonneg.mpr hα1) ht2kl)
  · simp [kd_loss]
  · simp [kd_loss]

/-- `KD-INV-004`: Forward KL vanishes if and only if the two positive probability distributions
    are identical. -/
theorem kd_forward_kl_zero_iff {n : ℕ} (p q : RVec n)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hsum_p : ∑ i : Fin n, p i = 1) (hsum_q : ∑ i : Fin n, q i = 1) :
    forward_kl p q = 0 ↔ p = q := by
  constructor
  · intro hzero
    have hterm_nonneg : ∀ i : Fin n,
        0 ≤ p i * (Real.log (p i) - Real.log (q i)) - (p i - q i) := fun i => by
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
      rw [Real.log_div (hq i).ne' (hp i).ne'] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (hp i).le
      have hsimp : p i * (q i / p i - 1) = q i - p i := by field_simp [(hp i).ne']
      linarith
    have hsum_zero :
        ∑ i : Fin n, (p i * (Real.log (p i) - Real.log (q i)) - (p i - q i)) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]
      change forward_kl p q - ((∑ i : Fin n, p i) - ∑ i : Fin n, q i) = 0
      rw [hzero, hsum_p, hsum_q]
      ring
    have hall_zero := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hterm_nonneg i)).mp hsum_zero
    funext i
    by_contra hne
    have hdiv_ne : q i / p i ≠ 1 := by
      intro h1
      have hqp : q i = p i := (div_eq_one_iff_eq (hp i).ne').mp h1
      exact hne hqp.symm
    have hstrict := Real.log_lt_sub_one_of_pos (div_pos (hq i) (hp i)) hdiv_ne
    rw [Real.log_div (hq i).ne' (hp i).ne'] at hstrict
    have hmul := mul_lt_mul_of_pos_left hstrict (hp i)
    have hsimp : p i * (q i / p i - 1) = q i - p i := by field_simp [(hp i).ne']
    have hi0 := hall_zero i (Finset.mem_univ i)
    linarith
  · rintro rfl
    simp [forward_kl]

/-- `forward_kl_soft_target`: Combined forward-KL soft-target specification — non-negativity
    (Gibbs' inequality) and zero-iff-equality (`KL(p ‖ q) = 0 ↔ p = q`). -/
theorem kd_forward_kl_soft_target_spec {n : ℕ} (p q : RVec n)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hsum_p : ∑ i : Fin n, p i = 1) (hsum_q : ∑ i : Fin n, q i = 1) :
    0 ≤ forward_kl p q ∧ (forward_kl p q = 0 ↔ p = q) :=
  ⟨kd_forward_kl_gibbs_nonneg p q hp hq hsum_p hsum_q,
   kd_forward_kl_zero_iff p q hp hq hsum_p hsum_q⟩

/-- `KD-INV-005` & `loss_gradient_consistency`: The `T²`-scaled forward KL is the exact
    antiderivative of `kd_logit_gradient`'s KD term `T · (p_s − p_t)` with respect to every
    student logit coordinate `s_j`. -/
theorem kd_loss_gradient_consistency {n : ℕ} (t s : RVec (n + 1)) (T : ℝ)
    (hT : 0 < T) (j : Fin (n + 1)) :
    HasDerivAt (fun u => T ^ 2 * forward_kl (temp_softmax t T)
        (temp_softmax (Function.update s j u) T))
      (T * (temp_softmax s T j - temp_softmax t T j)) (s j) := by
  classical
  set p_t := temp_softmax t T
  have hsum_pt : ∑ i : Fin (n + 1), p_t i = 1 := Softmax.partition_of_unity _
  set rest_exp := ∑ k ∈ univ.erase j, Real.exp (s k / T)
  set rest_lin := ∑ i ∈ univ.erase j, p_t i * s i
  set C := T ^ 2 * ∑ i : Fin (n + 1), p_t i * Real.log (p_t i)
  have hrest_exp : 0 ≤ rest_exp := Finset.sum_nonneg (fun k _ => (Real.exp_pos _).le)
  have hfn : (fun u => T ^ 2 * forward_kl p_t (temp_softmax (Function.update s j u) T)) =
      fun u => C + T ^ 2 * Real.log (Real.exp (u / T) + rest_exp) - T * (p_t j * u + rest_lin) := by
    funext u
    have hZ : ∑ k : Fin (n + 1), Real.exp (Function.update s j u k / T) =
        Real.exp (u / T) + rest_exp := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), Function.update_self]
      exact congrArg _ (Finset.sum_congr rfl fun k hk => by
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hk)])
    have hlin : ∑ i : Fin (n + 1), p_t i * Function.update s j u i = p_t j * u + rest_lin := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), Function.update_self]
      exact congrArg _ (Finset.sum_congr rfl fun i hi => by
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)])
    have hZpos : 0 < Real.exp (u / T) + rest_exp :=
      add_pos_of_pos_of_nonneg (Real.exp_pos _) hrest_exp
    have hkl : forward_kl p_t (temp_softmax (Function.update s j u) T) =
        (∑ i : Fin (n + 1), p_t i * Real.log (p_t i)) - (p_t j * u + rest_lin) / T +
          Real.log (Real.exp (u / T) + rest_exp) := by
      unfold forward_kl temp_softmax Softmax.softmax
      simp_rw [hZ, Real.log_div (Real.exp_pos _).ne' hZpos.ne', Real.log_exp,
        show ∀ a b c d : ℝ, a * (b - (c / T - d)) = a * b - a * c / T + a * d from
          fun _ _ _ _ => by ring,
        Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_mul,
        hsum_pt, one_mul, hlin]
    rw [hkl]
    field_simp [hT.ne']
    ring
  rw [hfn]
  have hlog_d := (CrossEntropy.hasDerivAt_log_exp_add_const rest_exp (s j / T) hrest_exp).comp
    (s j) ((hasDerivAt_id (s j)).div_const T)
  have hlin_d := ((hasDerivAt_id (s j)).const_mul (p_t j)).add_const rest_lin
  convert ((hlog_d.const_mul (T ^ 2)).const_add C).sub (hlin_d.const_mul T) using 1
  unfold temp_softmax Softmax.softmax
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  dsimp only [rest_exp]
  field_simp [hT.ne']

/-- Algebraic invariance (`F-KD-FORWARD-KL-005` + logit shift invariance): `kd_loss` at `α = 1`
    is independent of teacher logits, and temperature-scaled forward KL is invariant under
    independent constant shifts of student and teacher logits. -/
theorem kd_loss_alpha1_and_shift_invariance {n : ℕ} (targets s t₁ t₂ : RVec (n + 1)) (T c₁ c₂ : ℝ) :
    kd_loss targets s t₁ T 1 = kd_loss targets s t₂ T 1 ∧
      forward_kl (temp_softmax (fun i => t₁ i + c₁) T) (temp_softmax (fun i => s i + c₂) T) =
        forward_kl (temp_softmax t₁ T) (temp_softmax s T) := by
  refine ⟨?_, ?_⟩
  · simp [kd_loss]
  · rw [temp_softmax_shift t₁ T c₁, temp_softmax_shift s T c₂]

end ProvableContracts.Theorems.Training.KdLossForwardKl
