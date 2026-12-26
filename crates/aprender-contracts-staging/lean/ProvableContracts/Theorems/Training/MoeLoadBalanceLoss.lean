import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
# Mixture-of-Experts Switch Transformer Load-Balance Auxiliary Loss

Models `MixtureOfExperts::compute_load_balance_loss` (`crates/aprender-core/src/ensemble/moe.rs`):
`loss = alpha * N * ∑_i f_i * P_i`, with hard top-k dispatch fraction `f_i` and mean full-softmax
probability `P_i` over all tokens and all `N` experts.
-/

namespace ProvableContracts.Theorems.Training.MoeLoadBalanceLoss

open Finset
noncomputable section

def validHyperparams (T N top_k : ℕ) (alpha : ℝ) : Prop :=
  1 ≤ T ∧ 1 ≤ N ∧ 1 ≤ top_k ∧ top_k ≤ N ∧ 0 ≤ alpha
def dispatchCount {T N : ℕ} (topK : Fin T → Finset (Fin N)) (i : Fin N) : ℕ :=
  (Finset.univ.filter fun t : Fin T => i ∈ topK t).card
def dispatchFrac {T N : ℕ} (topK : Fin T → Finset (Fin N)) (top_k : ℕ) (i : Fin N) : ℝ :=
  (dispatchCount topK i : ℝ) / ((T * top_k : ℕ) : ℝ)
def fullMeanProb {T N : ℕ} (prob : Fin T → Fin N → ℝ) (i : Fin N) : ℝ :=
  (∑ t : Fin T, prob t i) / (T : ℝ)
def topKOnlyMeanProb {T N : ℕ} (prob : Fin T → Fin N → ℝ)
    (topK : Fin T → Finset (Fin N)) (i : Fin N) : ℝ :=
  (∑ t : Fin T, if i ∈ topK t then prob t i else 0) / (T : ℝ)
def switchAuxLoss {N : ℕ} (alpha : ℝ) (f P : Fin N → ℝ) : ℝ :=
  alpha * (N : ℝ) * ∑ i : Fin N, f i * P i

/-- `MLBL-PRE-001`: Valid hyperparameters yield positive denominators and non-negative loss. -/
theorem valid_hyperparams_well_defined {T N top_k : ℕ} {alpha : ℝ} {f P : Fin N → ℝ}
    (h : validHyperparams T N top_k alpha) (hf : ∀ i, 0 ≤ f i) (hP : ∀ i, 0 ≤ P i) :
    (0 : ℝ) < (T : ℝ) ∧ (0 : ℝ) < ((T * top_k : ℕ) : ℝ) ∧ (0 : ℝ) < (N : ℝ) ∧
    0 ≤ switchAuxLoss alpha f P := by
  rcases h with ⟨hT, hN, hk, _, halpha⟩
  refine ⟨by positivity, Nat.cast_pos.mpr (Nat.mul_pos (by omega) (by omega)), by positivity, ?_⟩
  exact mul_nonneg (mul_nonneg halpha (Nat.cast_nonneg N))
    (Finset.sum_nonneg fun i _ => mul_nonneg (hf i) (hP i))

/-- `MLBL-INV-002`: Mean full router softmax over all tokens lies on the probability simplex. -/
theorem full_mean_prob_simplex {T N : ℕ} {prob : Fin T → Fin N → ℝ}
    (hT : 1 ≤ T) (hnonneg : ∀ t i, 0 ≤ prob t i) (hsum : ∀ t, ∑ i : Fin N, prob t i = 1) :
    (∀ i, 0 ≤ fullMeanProb prob i) ∧ ∑ i : Fin N, fullMeanProb prob i = 1 := by
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr (by omega)
  refine ⟨fun i => div_nonneg (Finset.sum_nonneg fun t _ => hnonneg t i) hTpos.le, ?_⟩
  simp only [fullMeanProb, ← Finset.sum_div]
  rw [Finset.sum_comm]
  simp [hsum, div_self hTpos.ne']

/-- `MLBL-POST-003`: Dispatch fractions sum to 1 and Switch aux loss lies in `[0, alpha * N]`. -/
theorem switch_aux_loss_bounds {T N top_k : ℕ} {alpha : ℝ}
    {prob : Fin T → Fin N → ℝ} {topK : Fin T → Finset (Fin N)}
    (h : validHyperparams T N top_k alpha) (hcard : ∀ t, (topK t).card = top_k)
    (hnonneg : ∀ t i, 0 ≤ prob t i) (hsum : ∀ t, ∑ i : Fin N, prob t i = 1) :
    ∑ i : Fin N, dispatchFrac topK top_k i = 1 ∧
    0 ≤ switchAuxLoss alpha (dispatchFrac topK top_k) (fullMeanProb prob) ∧
    switchAuxLoss alpha (dispatchFrac topK top_k) (fullMeanProb prob) ≤ alpha * (N : ℝ) := by
  rcases h with ⟨hT, hN, hk, hkN, halpha⟩
  have hTkpos : (0 : ℝ) < ((T * top_k : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.mul_pos (by omega) (by omega))
  have hf_nonneg : ∀ i, 0 ≤ dispatchFrac topK top_k i := fun i => div_nonneg (Nat.cast_nonneg _) hTkpos.le
  have hP := full_mean_prob_simplex hT hnonneg hsum
  have hf_sum : ∑ i : Fin N, dispatchFrac topK top_k i = 1 := by
    simp only [dispatchFrac, ← Finset.sum_div, dispatchCount, Finset.card_filter, Nat.cast_sum]
    rw [Finset.sum_comm]
    have hTkne : (T : ℝ) * (top_k : ℝ) ≠ 0 := by simpa [Nat.cast_mul] using hTkpos.ne'
    simp [hcard, Nat.cast_mul, div_self hTkne]
  refine ⟨hf_sum, (valid_hyperparams_well_defined ⟨hT, hN, hk, hkN, halpha⟩ hf_nonneg hP.1).2.2.2, ?_⟩
  have hdot : ∑ i : Fin N, dispatchFrac topK top_k i * fullMeanProb prob i ≤ 1 := by
    calc ∑ i : Fin N, dispatchFrac topK top_k i * fullMeanProb prob i
        ≤ ∑ i : Fin N, dispatchFrac topK top_k i * 1 := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left
            (hP.2 ▸ Finset.single_le_sum (fun j _ => hP.1 j) (Finset.mem_univ i)) (hf_nonneg i)
      _ = 1 := by simpa using hf_sum
  calc switchAuxLoss alpha (dispatchFrac topK top_k) (fullMeanProb prob)
      ≤ alpha * (N : ℝ) * 1 := mul_le_mul_of_nonneg_left hdot (mul_nonneg halpha (Nat.cast_nonneg N))
    _ = alpha * (N : ℝ) := mul_one _

/-- `MLBL-BND-004`: Uniform routing gives `loss = alpha`, the global minimum when `f = P`. -/
theorem uniform_routing_minimizes_loss {N : ℕ} {alpha : ℝ} {P : Fin N → ℝ}
    (hN : 1 ≤ N) (halpha : 0 ≤ alpha) (hsum : ∑ i : Fin N, P i = 1) :
    switchAuxLoss alpha (fun _ : Fin N => 1 / (N : ℝ)) (fun _ : Fin N => 1 / (N : ℝ)) = alpha ∧
    alpha ≤ switchAuxLoss alpha P P ∧
    (0 < alpha → (switchAuxLoss alpha P P = alpha ↔ ∀ i : Fin N, P i = 1 / (N : ℝ))) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hunif : switchAuxLoss alpha (fun _ : Fin N => 1 / (N : ℝ)) (fun _ : Fin N => 1 / (N : ℝ)) = alpha := by
    unfold switchAuxLoss; simp; field_simp
  have hvar : switchAuxLoss alpha P P - alpha = alpha * (N : ℝ) * ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 := by
    unfold switchAuxLoss
    have hsq : ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 = (∑ i : Fin N, P i * P i) - 1 / (N : ℝ) := by
      have hexp : ∀ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 = P i * P i - (2 / (N : ℝ)) * P i + (1 / (N : ℝ)) ^ 2 :=
        fun i => by ring
      simp only [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp; ring
    rw [hsq]; field_simp
  have hss : 0 ≤ ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  refine ⟨hunif, by linarith [mul_nonneg (mul_nonneg halpha hNpos.le) hss], fun hpos => ⟨fun heq => ?_, fun hall => ?_⟩⟩
  · have hsum0 : ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 = 0 :=
      (mul_eq_zero.mp (by linarith : alpha * (N : ℝ) * ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 = 0)).resolve_left
        (mul_pos hpos hNpos).ne'
    intro i
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hsum0 i (Finset.mem_univ i)))
  · have hsum0 : ∑ i : Fin N, (P i - 1 / (N : ℝ)) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => by simp [hall i]
    rw [hsum0, mul_zero] at hvar; linarith

/-- `MLBL-EQ-005`: Top-k-only `P_i` under-counts full softmax `P_i`, strictly with off-top-k mass. -/
theorem topk_only_undercounts_loss {T N : ℕ} {alpha : ℝ}
    {prob : Fin T → Fin N → ℝ} {topK : Fin T → Finset (Fin N)} {f : Fin N → ℝ}
    (hT : 1 ≤ T) (hN : 1 ≤ N) (halpha : 0 ≤ alpha)
    (hf : ∀ i, 0 ≤ f i) (hnonneg : ∀ t i, 0 ≤ prob t i) :
    (∀ i, topKOnlyMeanProb prob topK i ≤ fullMeanProb prob i) ∧
    switchAuxLoss alpha f (topKOnlyMeanProb prob topK) ≤ switchAuxLoss alpha f (fullMeanProb prob) ∧
    (0 < alpha → (∃ i t, 0 < f i ∧ i ∉ topK t ∧ 0 < prob t i) →
      switchAuxLoss alpha f (topKOnlyMeanProb prob topK) < switchAuxLoss alpha f (fullMeanProb prob)) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr (by omega)
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hpt : ∀ i, topKOnlyMeanProb prob topK i ≤ fullMeanProb prob i := fun i =>
    div_le_div_of_nonneg_right (Finset.sum_le_sum fun t _ => by split_ifs <;> [exact le_rfl; exact hnonneg t i]) hTpos.le
  refine ⟨hpt, mul_le_mul_of_nonneg_left
      (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hpt i) (hf i))
      (mul_nonneg halpha hNpos.le), fun hpos ⟨i₀, t₀, hfi₀, hnot, hprob⟩ => ?_⟩
  have hpt_lt : topKOnlyMeanProb prob topK i₀ < fullMeanProb prob i₀ :=
    div_lt_div_of_pos_right
      (Finset.sum_lt_sum (fun t _ => by split_ifs <;> [exact le_rfl; exact hnonneg t i₀])
        ⟨t₀, Finset.mem_univ t₀, by simp [hnot, hprob]⟩) hTpos
  exact mul_lt_mul_of_pos_left
    (Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (hpt i) (hf i))
      ⟨i₀, Finset.mem_univ i₀, mul_lt_mul_of_pos_left hpt_lt hfi₀⟩)
    (mul_pos hpos hNpos)

end
end ProvableContracts.Theorems.Training.MoeLoadBalanceLoss
