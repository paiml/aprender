import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Fold
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Active Learning Scores: Uncertainty, Entropy and Vote Entropy

Models `UncertaintySampling::score`, `EntropySampling::score` and
`QueryByCommittee::score_committee` (`crates/aprender-core/src/active_learning.rs`) for one
sample. A higher score is queried first. The code refuses an empty prediction, and a committee
whose members differ in samples or in classes.

All statements are about real numbers; `f32` rounding, NaN, and that the Rust code follows these
formulas, are tested, not proved. The code does not check that a prediction sums to 1.
-/

namespace ProvableContracts.Autograd

/-- `UncertaintySampling::score`: `1 - fold(0, max)` over the probabilities. -/
noncomputable def queryUncertainty {k : ℕ} (p : Fin k → ℝ) : ℝ :=
  1 - Finset.univ.fold max 0 p

/-- `EntropySampling::score`: `-∑ p ln p` over the probabilities above the cut `c`
(`1e-10` in the code; the vote entropy uses `0`). -/
noncomputable def queryEntropy {k : ℕ} (c : ℝ) (p : Fin k → ℝ) : ℝ :=
  ∑ i, if c < p i then -(p i * Real.log (p i)) else 0

/-- Share of the members whose top class is `j`: `votes[j] / n` in `score_committee`, where
`top m` is the top class of member `m`. All members must have the same `k` classes, or `votes`
has no place for a vote. -/
noncomputable def queryVoteShare {n k : ℕ} (top : Fin n → Fin k) (j : Fin k) : ℝ :=
  ((Finset.univ.filter fun m => top m = j).card : ℝ) / n

/-- The uncertainty of a prediction over `k` classes lies in `[0, 1 - 1/k]`.
- `h1`: probabilities at most 1 (else the score is negative).
- `hsum`: they sum to 1, so `k = 0` is impossible (see `queryUncertainty_empty`). -/
theorem queryUncertainty_mem_Icc {k : ℕ} (p : Fin k → ℝ) (h1 : ∀ i, p i ≤ 1)
    (hsum : ∑ i, p i = 1) : queryUncertainty p ∈ Set.Icc 0 (1 - 1 / (k : ℝ)) := by
  have hk : 0 < k := by
    rcases Nat.eq_zero_or_pos k with rfl | h
    · simp at hsum
    · exact h
  have hk' : (0 : ℝ) < k := Nat.cast_pos.mpr hk
  unfold queryUncertainty
  constructor
  · have : Finset.univ.fold max 0 p ≤ 1 :=
      (Finset.fold_max_le 1).mpr ⟨zero_le_one, fun i _ => h1 i⟩
    linarith
  · have hex : ∃ i ∈ Finset.univ, 1 / (k : ℝ) ≤ p i := by
      by_contra hno
      push_neg at hno
      haveI : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
      have hlt := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty hno
      rw [hsum] at hlt
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hlt
      rw [mul_one_div_cancel (ne_of_gt hk')] at hlt
      exact lt_irrefl _ hlt
    have : 1 / (k : ℝ) ≤ Finset.univ.fold max 0 p := Finset.le_fold_max _ |>.mpr (Or.inr hex)
    linarith
example : queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) ∈ Set.Icc 0 (1 - 1 / ((2 : ℕ) : ℝ)) :=
  queryUncertainty_mem_Icc _ (fun _ => by norm_num) (by simp)

/-- An empty prediction would score 1, more than any prediction over `k ≥ 1` classes can: it
would be queried first. This is why the code refuses it. -/
theorem queryUncertainty_empty (e : Fin 0 → ℝ) {k : ℕ} (p : Fin k → ℝ) (h1 : ∀ i, p i ≤ 1)
    (hsum : ∑ i, p i = 1) : queryUncertainty e = 1 ∧ queryUncertainty p < queryUncertainty e := by
  have he : queryUncertainty e = 1 := by simp [queryUncertainty]
  have hk : 0 < k := by
    rcases Nat.eq_zero_or_pos k with rfl | h
    · simp at hsum
    · exact h
  have hp := (queryUncertainty_mem_Icc p h1 hsum).2
  have hpos : (0 : ℝ) < 1 / (k : ℝ) := one_div_pos.mpr (Nat.cast_pos.mpr hk)
  exact ⟨he, by rw [he]; linarith⟩
example : queryUncertainty (fun _ : Fin 1 => (1 : ℝ)) < queryUncertainty (Fin.elim0 : Fin 0 → ℝ) :=
  (queryUncertainty_empty _ _ (fun _ => le_refl _) (by simp)).2

/-- The entropy score is not negative.
- `hc : 0 ≤ c`: the cut is `1e-10` or `0`; below 0 a negative entry would enter the logarithm.
- `h1`: probabilities at most 1 (else a term is negative). -/
theorem queryEntropy_nonneg {k : ℕ} (c : ℝ) (p : Fin k → ℝ) (hc : 0 ≤ c) (h1 : ∀ i, p i ≤ 1) :
    0 ≤ queryEntropy c p := by
  refine Finset.sum_nonneg fun i _ => ?_
  split_ifs with h
  · have hp : 0 ≤ p i := hc.trans h.le
    exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos hp (Real.log_nonpos hp (h1 i)))
  · exact le_refl _
example : 0 ≤ queryEntropy 0 (fun _ : Fin 2 => (1 / 2 : ℝ)) :=
  queryEntropy_nonneg 0 _ (le_refl _) fun _ => by norm_num

/-- An empty prediction would score 0, the score of a prediction that is certain: it would never
be queried. This is why the code refuses it. -/
theorem queryEntropy_empty (c : ℝ) (e : Fin 0 → ℝ) :
    queryEntropy c e = 0 ∧ queryEntropy c (fun _ : Fin 1 => (1 : ℝ)) = 0 := by
  constructor <;> simp [queryEntropy]

/-- A vote share lies in `[0, 1]`, for any committee. -/
theorem queryVoteShare_mem_Icc {n k : ℕ} (top : Fin n → Fin k) (j : Fin k) :
    queryVoteShare top j ∈ Set.Icc (0 : ℝ) 1 := by
  unfold queryVoteShare
  refine ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _),
    div_le_one_of_le₀ ?_ (Nat.cast_nonneg _)⟩
  have h := Finset.card_filter_le (Finset.univ : Finset (Fin n)) fun m => top m = j
  rw [Finset.card_univ, Fintype.card_fin] at h
  exact_mod_cast h

/-- The vote entropy of `score_committee` is 0 exactly when all members agree.
- Equal class counts are in the type of `top`; `score_committee` asserts them. -/
theorem queryVoteEntropy_eq_zero_iff {n k : ℕ} (top : Fin n → Fin k) :
    queryEntropy 0 (queryVoteShare top) = 0 ↔ ∀ m m', top m = top m' := by
  have hterm : ∀ j, 0 ≤ if 0 < queryVoteShare top j then
      -(queryVoteShare top j * Real.log (queryVoteShare top j)) else 0 := by
    intro j
    obtain ⟨h0, h1⟩ := queryVoteShare_mem_Icc top j
    split_ifs
    · exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos h0 (Real.log_nonpos h0 h1))
    · exact le_refl _
  unfold queryEntropy
  rw [Finset.sum_eq_zero_iff_of_nonneg fun j _ => hterm j]
  constructor
  · intro h m m'
    have hn : (0 : ℝ) < n := Nat.cast_pos.mpr m.pos
    have hmem : m ∈ Finset.univ.filter fun a => top a = top m := by simp
    have hpos : 0 < queryVoteShare top (top m) :=
      div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨m, hmem⟩)) hn
    have hz := h (top m) (Finset.mem_univ _)
    rw [if_pos hpos, neg_eq_zero, mul_eq_zero] at hz
    have hlog := hz.resolve_left (ne_of_gt hpos)
    have hone : queryVoteShare top (top m) = 1 :=
      Real.eq_one_of_pos_of_log_eq_zero hpos hlog
    unfold queryVoteShare at hone
    rw [div_eq_one_iff_eq (ne_of_gt hn)] at hone
    have hcard : (Finset.univ.filter fun a => top a = top m).card = Fintype.card (Fin n) := by
      rw [Fintype.card_fin]; exact_mod_cast hone
    have hall := Finset.eq_univ_of_card _ hcard
    have hm' : m' ∈ Finset.univ.filter fun a => top a = top m := by
      rw [hall]; exact Finset.mem_univ m'
    exact ((Finset.mem_filter.mp hm').2).symm
  · intro h j _
    split_ifs with hpos
    · obtain ⟨m, hm⟩ : ∃ m, top m = j := by
        by_contra hno
        push_neg at hno
        have : (Finset.univ.filter fun a => top a = j) = ∅ :=
          Finset.filter_eq_empty_iff.mpr fun a _ => hno a
        simp [queryVoteShare, this] at hpos
      have hn : (n : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr m.pos)
      have : (Finset.univ.filter fun a => top a = j) = Finset.univ :=
        Finset.filter_true_of_mem fun a _ => (h a m).trans hm
      simp [queryVoteShare, this, div_self hn]
    · rfl
example : queryEntropy 0 (queryVoteShare fun _ : Fin 3 => (1 : Fin 2)) = 0 :=
  (queryVoteEntropy_eq_zero_iff _).mpr fun _ _ => rfl

end ProvableContracts.Autograd
