/-
  Ranking Metrics (contracts/metrics-ranking-v1.yaml)
  Models: crates/aprender-core/src/metrics/ranking.rs
          (`hit_at_k`, `reciprocal_rank`, `mrr`, `dcg_at_k`, `ndcg_at_k`).
  Proves all 4 ranking metric obligations (RANK-BND-001..RANK-INV-004).

  ## Not Proved
  - IEEE-754 `f32` rounding, NaN/Inf handling in `partial_cmp`, or slice-length mismatch guards.
  - Rust `Vec::sort_by` implementation details beyond returning a descending permutation.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace ProvableContracts.Theorems.Metrics.Ranking

open Finset

/-- Hit@K: `1` if `target` appears in the first `k` elements of `preds`, `0` otherwise. -/
noncomputable def hitAtK {α : Type*} [DecidableEq α] (preds : List α) (target : α) (k : ℕ) : ℝ :=
  if target ∈ preds.take k then 1 else 0

/-- 0-based index of the first occurrence of `target` in `preds`, if present. -/
def firstHitIdx {α : Type*} [DecidableEq α] : List α → α → Option ℕ
  | [], _ => none
  | x :: xs, target =>
      if x = target then some 0 else (firstHitIdx xs target).map (· + 1)

/-- Reciprocal Rank: `1 / (i + 1)` where `i` is the 0-based index of the first hit, or `0`. -/
noncomputable def reciprocalRank {α : Type*} [DecidableEq α] (preds : List α) (target : α) : ℝ :=
  match firstHitIdx preds target with
  | none => 0
  | some i => 1 / ((i : ℝ) + 1)

/-- Mean Reciprocal Rank over `q` queries (`0` when `q = 0`). -/
noncomputable def mrr {α : Type*} [DecidableEq α] {q : ℕ}
    (preds : Fin q → List α) (targets : Fin q → α) : ℝ :=
  (∑ i : Fin q, reciprocalRank (preds i) (targets i)) / (q : ℝ)

/-- Logarithmic discount factor `1 / log₂(i + 2) = log(2) / log(i + 2)` for 0-based rank `i`. -/
noncomputable def discount (i : ℕ) : ℝ :=
  Real.log 2 / Real.log ((i : ℝ) + 2)

/-- Top-`k` truncated discount factor: `discount i` if `i < k`, else `0`. -/
noncomputable def truncDiscount (k i : ℕ) : ℝ :=
  if i < k then discount i else 0

/-- Discounted Cumulative Gain at `k`: `∑_{i < min(k, n)} rel_i / log₂(i + 2)`. -/
noncomputable def dcgAtK {n : ℕ} (rel : Fin n → ℝ) (k : ℕ) : ℝ :=
  ∑ i : Fin n, rel i * truncDiscount k i.val

/-- Ideal DCG at `k` given a descending-sort permutation `σ` of `rel`. -/
noncomputable def idcgAtK {n : ℕ} (rel : Fin n → ℝ) (σ : Equiv.Perm (Fin n)) (k : ℕ) : ℝ :=
  dcgAtK (rel ∘ σ) k

/-- Normalized Discounted Cumulative Gain at `k`: `DCG@k / IDCG@k` (`0` when `IDCG@k = 0`). -/
noncomputable def ndcgAtK {n : ℕ} (rel : Fin n → ℝ) (σ : Equiv.Perm (Fin n)) (k : ℕ) : ℝ :=
  dcgAtK rel k / idcgAtK rel σ k

/-! ## Helper lemmas -/

private lemma firstHitIdx_eq_none_iff {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) :
    firstHitIdx preds target = none ↔ target ∉ preds := by
  induction preds with
  | nil => simp [firstHitIdx]
  | cons x xs ih =>
    simp only [firstHitIdx, List.mem_cons, not_or]
    by_cases hx : x = target
    · subst hx
      simp
    · simp only [hx, ↓reduceIte, Option.map_eq_none_iff, ih, Ne.symm hx, not_false_eq_true,
        true_and]

private lemma firstHitIdx_eq_some_zero_iff {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) :
    firstHitIdx preds target = some 0 ↔ ∃ rest, preds = target :: rest := by
  cases preds with
  | nil => simp [firstHitIdx]
  | cons x xs =>
    simp only [firstHitIdx]
    by_cases hx : x = target
    · subst hx
      simp
    · simp only [hx, ↓reduceIte, Option.map_eq_some_iff]
      constructor
      · rintro ⟨a, _, ha⟩
        omega
      · rintro ⟨rest, h⟩
        injection h with h1 _
        exact (hx h1).elim

private lemma reciprocalRank_bounds {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) :
    0 ≤ reciprocalRank preds target ∧ reciprocalRank preds target ≤ 1 := by
  unfold reciprocalRank
  cases h : firstHitIdx preds target with
  | none => norm_num
  | some i =>
    have hpos : (0 : ℝ) < (i : ℝ) + 1 := by positivity
    have hge1 : (1 : ℝ) ≤ (i : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) i]
    exact ⟨div_nonneg zero_le_one hpos.le, (div_le_one hpos).mpr hge1⟩

private lemma reciprocalRank_eq_one_iff {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) :
    reciprocalRank preds target = 1 ↔ ∃ rest, preds = target :: rest := by
  rw [← firstHitIdx_eq_some_zero_iff]
  unfold reciprocalRank
  cases h : firstHitIdx preds target with
  | none => simp
  | some i =>
    have hpos : (0 : ℝ) < (i : ℝ) + 1 := by positivity
    simp only [Option.some.injEq]
    constructor
    · intro h1
      rw [div_eq_iff hpos.ne', one_mul] at h1
      have hi : (i : ℝ) = 0 := by linarith
      exact_mod_cast hi
    · intro hi
      subst hi
      norm_num

private lemma reciprocalRank_eq_zero_iff {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) :
    reciprocalRank preds target = 0 ↔ target ∉ preds := by
  rw [← firstHitIdx_eq_none_iff]
  unfold reciprocalRank
  cases h : firstHitIdx preds target with
  | none => simp
  | some i =>
    have hpos : (0 : ℝ) < (i : ℝ) + 1 := by positivity
    simp [hpos.ne']

private lemma discount_pos (i : ℕ) : 0 < discount i := by
  unfold discount
  have h2 : (1 : ℝ) < 2 := by norm_num
  have hi : (1 : ℝ) < (i : ℝ) + 2 := by linarith [Nat.cast_nonneg (α := ℝ) i]
  exact div_pos (Real.log_pos h2) (Real.log_pos hi)

private lemma discount_antitone : Antitone discount := by
  intro i j hij
  unfold discount
  have h2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  have hi : (0 : ℝ) < (i : ℝ) + 2 := by positivity
  have hi1 : (1 : ℝ) < (i : ℝ) + 2 := by linarith [Nat.cast_nonneg (α := ℝ) i]
  have hlogi : 0 < Real.log ((i : ℝ) + 2) := Real.log_pos hi1
  have hle : (i : ℝ) + 2 ≤ (j : ℝ) + 2 := by
    have : (i : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hij
    linarith
  have hlogle : Real.log ((i : ℝ) + 2) ≤ Real.log ((j : ℝ) + 2) :=
    Real.log_le_log hi hle
  exact div_le_div_of_nonneg_left h2.le hlogi hlogle

private lemma truncDiscount_nonneg (k i : ℕ) : 0 ≤ truncDiscount k i := by
  unfold truncDiscount
  split_ifs
  · exact (discount_pos i).le
  · exact le_rfl

private lemma truncDiscount_antitone (k : ℕ) : Antitone (truncDiscount k) := by
  intro i j hij
  unfold truncDiscount
  split_ifs with hj hi
  · exact discount_antitone hij
  · omega
  · exact (discount_pos i).le
  · exact le_rfl

private lemma antitone_monovary {n : ℕ} {f g : Fin n → ℝ}
    (hf : Antitone f) (hg : Antitone g) : Monovary f g := by
  intro a b hgab
  have hba : b ≤ a := by
    by_contra h
    push_neg at h
    exact not_le_of_gt hgab (hg h.le)
  exact hf hba

private lemma dcgAtK_nonneg {n : ℕ} (rel : Fin n → ℝ) (k : ℕ)
    (hrel : ∀ i, 0 ≤ rel i) : 0 ≤ dcgAtK rel k :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hrel i) (truncDiscount_nonneg k i.val)

private lemma dcgAtK_le_idcgAtK {n : ℕ} (rel : Fin n → ℝ)
    (σ : Equiv.Perm (Fin n)) (k : ℕ) (hσ : Antitone (rel ∘ σ)) :
    dcgAtK rel k ≤ idcgAtK rel σ k := by
  unfold idcgAtK dcgAtK
  let w : Fin n → ℝ := fun i => truncDiscount k i.val
  have hw : Antitone w := fun i j hij => truncDiscount_antitone k hij
  have hmono : Monovary (rel ∘ σ) w := antitone_monovary hσ hw
  have hrearr := hmono.sum_comp_perm_smul_le_sum_smul (σ := σ.symm)
  simpa [w, smul_eq_mul, Function.comp] using hrearr

private lemma ndcgAtK_bounds {n : ℕ} (rel : Fin n → ℝ)
    (σ : Equiv.Perm (Fin n)) (k : ℕ)
    (hrel : ∀ i, 0 ≤ rel i) (hσ : Antitone (rel ∘ σ)) :
    0 ≤ ndcgAtK rel σ k ∧ ndcgAtK rel σ k ≤ 1 := by
  unfold ndcgAtK
  have hdcg : 0 ≤ dcgAtK rel k := dcgAtK_nonneg rel k hrel
  have hidcg : 0 ≤ idcgAtK rel σ k := dcgAtK_nonneg (rel ∘ σ) k (fun i => hrel (σ i))
  have hle : dcgAtK rel k ≤ idcgAtK rel σ k := dcgAtK_le_idcgAtK rel σ k hσ
  refine ⟨div_nonneg hdcg hidcg, ?_⟩
  by_cases h0 : idcgAtK rel σ k = 0
  · simp [h0]
  · exact (div_le_one (lt_of_le_of_ne hidcg (Ne.symm h0))).mpr hle

/-! ## Contract-bound theorems (RANK-BND-001 .. RANK-INV-004) -/

/-- RANK-INV-003 & `hit_at_k`: `hit@k` is binary (`0` or `1`), bounded in `[0, 1]`,
    and monotone non-decreasing in `k`. -/
theorem rank_hit_at_k_binary {α : Type*} [DecidableEq α]
    (preds : List α) (target : α) (k : ℕ) :
    (hitAtK preds target k = 0 ∨ hitAtK preds target k = 1) ∧
      (0 ≤ hitAtK preds target k ∧ hitAtK preds target k ≤ 1) ∧
      (∀ k', k ≤ k' → hitAtK preds target k ≤ hitAtK preds target k') := by
  refine ⟨?_, ?_, ?_⟩
  · unfold hitAtK
    split_ifs <;> simp
  · unfold hitAtK
    split_ifs <;> norm_num
  · intro k' hkk'
    unfold hitAtK
    split_ifs with h1 h2
    · exact le_rfl
    · exfalso
      apply h2
      have hsub : preds.take k = (preds.take k').take k := by
        rw [List.take_take, Nat.min_eq_left hkk']
      rw [hsub] at h1
      exact List.mem_of_mem_take h1
    · norm_num
    · exact le_rfl

/-- RANK-INV-004 & `mrr`: MRR is bounded in `[0, 1]`, and for `q > 0` equals `1`
    if and only if every query has its target at rank 1. -/
theorem rank_mrr_bounded {α : Type*} [DecidableEq α] {q : ℕ}
    (preds : Fin q → List α) (targets : Fin q → α) :
    (0 ≤ mrr preds targets ∧ mrr preds targets ≤ 1) ∧
      (0 < q → (mrr preds targets = 1 ↔
        ∀ i : Fin q, ∃ rest, preds i = targets i :: rest)) := by
  have hrr : ∀ i : Fin q, 0 ≤ reciprocalRank (preds i) (targets i) ∧
      reciprocalRank (preds i) (targets i) ≤ 1 :=
    fun i => reciprocalRank_bounds (preds i) (targets i)
  have hsum_nonneg : 0 ≤ ∑ i : Fin q, reciprocalRank (preds i) (targets i) :=
    Finset.sum_nonneg fun i _ => (hrr i).1
  have hsum_le : (∑ i : Fin q, reciprocalRank (preds i) (targets i)) ≤ (q : ℝ) := by
    calc
      ∑ i : Fin q, reciprocalRank (preds i) (targets i)
          ≤ ∑ _i : Fin q, (1 : ℝ) := Finset.sum_le_sum fun i _ => (hrr i).2
      _ = (q : ℝ) := by simp
  refine ⟨⟨div_nonneg hsum_nonneg (Nat.cast_nonneg q), ?_⟩, ?_⟩
  · by_cases hq : q = 0
    · simp [mrr, hq]
    · have hqpos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hq)
      exact (div_le_one hqpos).mpr hsum_le
  · intro hq
    have hqpos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr hq
    unfold mrr
    rw [div_eq_iff hqpos.ne', one_mul]
    constructor
    · intro heq i
      rw [← reciprocalRank_eq_one_iff]
      by_contra hne
      have hlt : reciprocalRank (preds i) (targets i) < 1 :=
        lt_of_le_of_ne (hrr i).2 hne
      have hstrict :
          (∑ j : Fin q, reciprocalRank (preds j) (targets j)) < ∑ _j : Fin q, (1 : ℝ) :=
        Finset.sum_lt_sum (fun j _ => (hrr j).2) ⟨i, Finset.mem_univ i, hlt⟩
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one] at hstrict
      linarith
    · intro hall
      have h1 : ∀ i : Fin q, reciprocalRank (preds i) (targets i) = 1 :=
        fun i => (reciprocalRank_eq_one_iff (preds i) (targets i)).mpr (hall i)
      simp [h1]

/-- RANK-INV-002 & `ndcg_at_k`: NDCG@k is bounded in `[0, 1]`, equals `1` for any
    perfectly sorted descending ranking with positive IDCG@k, and equals `0` when
    all relevance scores are zero. -/
theorem rank_ndcg_perfect_ranking {n : ℕ} (rel : Fin n → ℝ)
    (σ : Equiv.Perm (Fin n)) (k : ℕ)
    (hrel : ∀ i, 0 ≤ rel i) (hσ : Antitone (rel ∘ σ)) :
    (0 ≤ ndcgAtK rel σ k ∧ ndcgAtK rel σ k ≤ 1) ∧
      (Antitone rel → 0 < idcgAtK rel σ k → ndcgAtK rel σ k = 1) ∧
      ((∀ i, rel i = 0) → ndcgAtK rel σ k = 0) := by
  refine ⟨ndcgAtK_bounds rel σ k hrel hσ, ?_, ?_⟩
  · intro hanti hidcg
    have hle1 : dcgAtK rel k ≤ idcgAtK rel σ k := dcgAtK_le_idcgAtK rel σ k hσ
    have hle2 : idcgAtK rel σ k ≤ dcgAtK rel k := by
      unfold idcgAtK dcgAtK
      let w : Fin n → ℝ := fun i => truncDiscount k i.val
      have hw : Antitone w := fun i j hij => truncDiscount_antitone k hij
      have hmono : Monovary rel w := antitone_monovary hanti hw
      have hrearr := hmono.sum_comp_perm_smul_le_sum_smul (σ := σ)
      simpa [w, smul_eq_mul, Function.comp] using hrearr
    have heq : dcgAtK rel k = idcgAtK rel σ k := le_antisymm hle1 hle2
    unfold ndcgAtK
    rw [heq, div_self hidcg.ne']
  · intro hzero
    unfold ndcgAtK dcgAtK
    simp [hzero]

/-- RANK-BND-001 & `reciprocal_rank`: All four ranking metrics (`hit@k`, `RR`, `MRR`,
    `NDCG@k`) are bounded in `[0, 1]`, with exact `RR = 1` and `RR = 0` characterizations. -/
theorem rank_all_metrics_bounded {α : Type*} [DecidableEq α] {q n : ℕ}
    (preds : List α) (target : α) (k : ℕ)
    (qpreds : Fin q → List α) (qtargets : Fin q → α)
    (rel : Fin n → ℝ) (σ : Equiv.Perm (Fin n))
    (hrel : ∀ i, 0 ≤ rel i) (hσ : Antitone (rel ∘ σ)) :
    (hitAtK preds target k = 0 ∨ hitAtK preds target k = 1) ∧
      (0 ≤ reciprocalRank preds target ∧ reciprocalRank preds target ≤ 1) ∧
      (reciprocalRank preds target = 1 ↔ ∃ rest, preds = target :: rest) ∧
      (reciprocalRank preds target = 0 ↔ target ∉ preds) ∧
      (0 ≤ mrr qpreds qtargets ∧ mrr qpreds qtargets ≤ 1) ∧
      (0 ≤ ndcgAtK rel σ k ∧ ndcgAtK rel σ k ≤ 1) :=
  ⟨(rank_hit_at_k_binary preds target k).1,
   reciprocalRank_bounds preds target,
   reciprocalRank_eq_one_iff preds target,
   reciprocalRank_eq_zero_iff preds target,
   (rank_mrr_bounded qpreds qtargets).1,
   ndcgAtK_bounds rel σ k hrel hσ⟩

end ProvableContracts.Theorems.Metrics.Ranking
