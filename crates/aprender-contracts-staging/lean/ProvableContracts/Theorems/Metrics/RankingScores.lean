import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Hit@K, reciprocal rank, MRR and NDCG@K

Models `hit_at_k`, `reciprocal_rank`, `mrr`, `dcg_at_k` and `ndcg_at_k`
(`crates/aprender-core/src/metrics/ranking.rs`), with their early returns of 0.

A query is the ranked list and its one target. For NDCG, `r i` is the relevance of the item at place `i`,
counted from 0, and the ideal order is a stable sort by decreasing relevance. Relevances are real numbers;
the rounding of `f32` is not covered.
-/

namespace ProvableContracts.Metrics.RankingScores

open Finset

variable {α : Type*} [DecidableEq α] {n : ℕ}

/-- `hit_at_k` -/
def hitAt (ranked : List α) (target : α) (k : ℕ) : ℝ := if target ∈ ranked.take k then 1 else 0

/-- The loop of `reciprocal_rank`, at place `i`. -/
noncomputable def recipFrom (target : α) : ℕ → List α → ℝ
  | _, [] => 0
  | i, x :: rest => if x = target then 1 / ((i + 1 : ℕ) : ℝ) else recipFrom target (i + 1) rest

/-- `reciprocal_rank` -/
noncomputable def recipRank (ranked : List α) (target : α) : ℝ := recipFrom target 0 ranked

/-- `mrr` -/
noncomputable def meanRecip (ranked : List (List α)) (targets : List α) : ℝ :=
  if ranked = [] ∨ ranked.length ≠ targets.length then 0
  else ((ranked.zip targets).map fun q => recipRank q.1 q.2).sum / (ranked.length : ℝ)

/-- What place `i` counts in `dcg_at_k`: `1 / log2(i + 2)`, and nothing from place `k` on -/
noncomputable def placeWeight (k i : ℕ) : ℝ := if i < k then 1 / Real.logb 2 ((i : ℝ) + 2) else 0

/-- `dcg_at_k` -/
noncomputable def dcgAt (r : Fin n → ℝ) (k : ℕ) : ℝ := ∑ i, r i * placeWeight k i

/-- The stable sort by decreasing relevance. -/
noncomputable def idealOrder (r : Fin n → ℝ) : Fin n → ℝ := r ∘ Tuple.sort (OrderDual.toDual ∘ r)

/-- `ndcg_at_k` -/
noncomputable def ndcgAt (r : Fin n → ℝ) (k : ℕ) : ℝ :=
  if dcgAt (idealOrder r) k = 0 then 0 else dcgAt r k / dcgAt (idealOrder r) k

/-! ## Hits and ranks -/

-- Status: proved
/-- **Hit@K is 0 or 1**, for every ranked list, target and `k`. -/
theorem hit_is_zero_or_one (ranked : List α) (target : α) (k : ℕ) :
    hitAt ranked target k = 0 ∨ hitAt ranked target k = 1 := by
  unfold hitAt
  split_ifs <;> simp

theorem recipFrom_mem (target : α) (l : List α) (i : ℕ) :
    0 ≤ recipFrom target i l ∧ recipFrom target i l ≤ 1 := by
  induction l generalizing i with
  | nil => simp [recipFrom]
  | cons x rest ih =>
    unfold recipFrom
    split_ifs
    · refine ⟨by positivity, ?_⟩
      rw [div_le_one (by positivity)]
      exact_mod_cast Nat.le_add_left 1 i
    · exact ih (i + 1)

-- Status: proved
/-- **MRR lies in `[0, 1]`** for every set of queries. -/
theorem mean_recip_in_unit (ranked : List (List α)) (targets : List α) :
    0 ≤ meanRecip ranked targets ∧ meanRecip ranked targets ≤ 1 := by
  unfold meanRecip
  split_ifs with h
  · simp
  · have hlen : ranked.length = targets.length := by
      by_contra hne; exact h (Or.inr hne)
    have hsum : ∀ qs : List (List α × α),
        0 ≤ (qs.map fun q => recipRank q.1 q.2).sum ∧
          (qs.map fun q => recipRank q.1 q.2).sum ≤ (qs.length : ℝ) := by
      intro qs
      induction qs with
      | nil => simp
      | cons q qs ih =>
        have hq := recipFrom_mem q.2 q.1 0
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, recipRank]
          at ih ⊢
        constructor <;> linarith [ih.1, ih.2, hq.1, hq.2]
    have hz := hsum (ranked.zip targets)
    rw [List.length_zip, ← hlen, min_self] at hz
    exact ⟨div_nonneg hz.1 (Nat.cast_nonneg _), div_le_one_of_le₀ hz.2 (Nat.cast_nonneg _)⟩

/-! ## NDCG -/

theorem one_le_logb (i : ℕ) : 1 ≤ Real.logb 2 ((i : ℝ) + 2) := by
  rw [Real.le_logb_iff_rpow_le one_lt_two (by positivity), Real.rpow_one]
  linarith [(Nat.cast_nonneg i : (0 : ℝ) ≤ i)]

theorem placeWeight_nonneg (k i : ℕ) : 0 ≤ placeWeight k i := by
  unfold placeWeight
  split_ifs
  · exact div_nonneg zero_le_one (zero_le_one.trans (one_le_logb i))
  · exact le_rfl

theorem placeWeight_anti (k : ℕ) : Antitone (placeWeight k) := by
  intro i j hij
  by_cases hj : j < k
  · have hij' : (i : ℝ) ≤ j := by exact_mod_cast hij
    have hi : 0 ≤ (i : ℝ) := Nat.cast_nonneg i
    simp only [placeWeight, if_pos hj, if_pos (lt_of_le_of_lt hij hj)]
    refine one_div_le_one_div_of_le (zero_lt_one.trans_le (one_le_logb i)) ?_
    exact Real.logb_le_logb_of_le one_lt_two (by linarith) (by linarith)
  · rw [show placeWeight k j = 0 from if_neg hj]
    exact placeWeight_nonneg k i

theorem idealOrder_anti (r : Fin n → ℝ) : Antitone (idealOrder r) :=
  fun _ _ h => Tuple.monotone_sort (OrderDual.toDual ∘ r) h

/-- No order of the items has a larger DCG than the one by decreasing relevance. -/
theorem dcg_le_ideal (r : Fin n → ℝ) (k : ℕ) : dcgAt r k ≤ dcgAt (idealOrder r) k := by
  have hmono : Monovary (idealOrder r) fun i : Fin n => placeWeight k i := by
    refine (idealOrder_anti r).monovary fun i j h => placeWeight_anti k h
  have h := hmono.sum_comp_perm_mul_le_sum_mul (σ := (Tuple.sort (OrderDual.toDual ∘ r))⁻¹)
  refine le_trans (le_of_eq (sum_congr rfl fun i _ => ?_)) h
  simp [idealOrder]

theorem dcg_nonneg {r : Fin n → ℝ} (hr : ∀ i, 0 ≤ r i) (k : ℕ) : 0 ≤ dcgAt r k :=
  sum_nonneg fun i _ => mul_nonneg (hr i) (placeWeight_nonneg k i)

-- Status: proved
/-- **All four metrics are bounded.** Hit@K is 0 or 1; the reciprocal rank and MRR lie in `[0, 1]`; NDCG@K
lies in `[0, 1]` when no relevance is negative. -/
theorem ranking_scores_in_unit :
    (∀ (ranked : List α) (target : α) (k : ℕ), hitAt ranked target k = 0 ∨ hitAt ranked target k = 1) ∧
      (∀ (ranked : List α) (target : α), 0 ≤ recipRank ranked target ∧ recipRank ranked target ≤ 1) ∧
      (∀ (ranked : List (List α)) (targets : List α),
        0 ≤ meanRecip ranked targets ∧ meanRecip ranked targets ≤ 1) ∧
      ∀ (n : ℕ) (r : Fin n → ℝ) (k : ℕ), (∀ i, 0 ≤ r i) → 0 ≤ ndcgAt r k ∧ ndcgAt r k ≤ 1 := by
  refine ⟨hit_is_zero_or_one, fun l t => recipFrom_mem t l 0, mean_recip_in_unit, fun n r k hr => ?_⟩
  unfold ndcgAt
  split_ifs with h
  · simp
  · have hi : 0 ≤ dcgAt (idealOrder r) k := dcg_nonneg (fun i => hr _) k
    exact ⟨div_nonneg (dcg_nonneg hr k) hi, div_le_one_of_le₀ (dcg_le_ideal r k) hi⟩

-- Status: proved
/-- **A perfect ranking scores 1**: items in order of decreasing relevance, none negative and one at least
positive, have NDCG@K = 1 for every `k ≥ 1`. If no item is relevant the code returns 0. -/
theorem ndcg_of_sorted_items {r : Fin n → ℝ} (hsorted : Antitone r) (hr : ∀ i, 0 ≤ r i)
    {k : ℕ} (hk : 1 ≤ k) : ((∃ i, 0 < r i) → ndcgAt r k = 1) ∧ ((∀ i, r i = 0) → ndcgAt r k = 0) := by
  have hid : idealOrder r = r := by
    have : Monotone (OrderDual.toDual ∘ r) := fun _ _ h => hsorted h
    unfold idealOrder
    rw [Tuple.sort_eq_refl_iff_monotone.2 this]
    rfl
  constructor
  · rintro ⟨i, hi⟩
    have hn : 0 < n := i.pos
    have h0 : 0 < r ⟨0, hn⟩ := hi.trans_le (hsorted (Nat.zero_le i.1))
    have hw : 0 < placeWeight k 0 := by
      unfold placeWeight
      rw [if_pos (by omega)]
      exact div_pos one_pos (zero_lt_one.trans_le (one_le_logb 0))
    have hpos : 0 < dcgAt r k := by
      refine (mul_pos h0 hw).trans_le ?_
      exact single_le_sum (f := fun i : Fin n => r i * placeWeight k i)
        (fun j _ => mul_nonneg (hr j) (placeWeight_nonneg k j)) (mem_univ (⟨0, hn⟩ : Fin n))
    unfold ndcgAt
    rw [hid, if_neg hpos.ne', div_self hpos.ne']
  · intro h
    unfold ndcgAt
    rw [hid, if_pos (by simp [dcgAt, h])]

/-! ## NDCG with the gain `2^rel - 1`

`ndcg_at_k` in `crates/aprender-train/src/eval/generative/retrieval.rs` sorts by relevance and then counts
`2^rel - 1` for an item instead of its relevance. -/

/-- The gain of an item in `dcg` of `aprender-train` -/
noncomputable def gainOf (r : Fin n → ℝ) (i : Fin n) : ℝ := (2 : ℝ) ^ r i - 1

/-- `ndcg_at_k` of `aprender-train` -/
noncomputable def ndcgExpAt (r : Fin n → ℝ) (k : ℕ) : ℝ :=
  if dcgAt (gainOf (idealOrder r)) k = 0 then 0
  else dcgAt (gainOf r) k / dcgAt (gainOf (idealOrder r)) k

-- Status: proved
/-- **NDCG@K with the gain `2^rel - 1` lies in `[0, 1]`** when no relevance is negative. It is the plain
NDCG@K of the gains: sorting by relevance and sorting by gain give the same ideal list. -/
theorem exponential_gain_in_unit (r : Fin n → ℝ) (k : ℕ) :
    ndcgExpAt r k = ndcgAt (gainOf r) k ∧
      ((∀ i, 0 ≤ r i) → 0 ≤ ndcgExpAt r k ∧ ndcgExpAt r k ≤ 1) := by
  have hmono : ∀ {a b : ℝ}, a ≤ b → (2 : ℝ) ^ a - 1 ≤ 2 ^ b - 1 := fun h =>
    sub_le_sub_right (Real.rpow_le_rpow_of_exponent_le one_le_two h) 1
  have hideal : gainOf (idealOrder r) = idealOrder (gainOf r) := by
    have h1 : Monotone ((OrderDual.toDual ∘ gainOf r) ∘ Tuple.sort (OrderDual.toDual ∘ r)) :=
      fun _ _ h => hmono (idealOrder_anti r h)
    exact Tuple.unique_monotone h1 (Tuple.monotone_sort (OrderDual.toDual ∘ gainOf r))
  have heq : ndcgExpAt r k = ndcgAt (gainOf r) k := by rw [ndcgExpAt, ndcgAt, hideal]
  refine ⟨heq, fun hr => ?_⟩
  rw [heq]
  refine (ranking_scores_in_unit (α := ℕ)).2.2.2 n (gainOf r) k fun i => ?_
  simpa [gainOf] using hmono (hr i)

end ProvableContracts.Metrics.RankingScores
