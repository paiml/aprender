import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.List.FinRange
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Active Learning Query Scores
Models `UncertaintySampling::score`, `EntropySampling::score`, `QueryByCommittee::score_committee`,
and `check_non_empty_prediction` in `crates/aprender-core/src/active_learning.rs`
(`contracts/active-learning-v1.yaml`). All statements are over `ℝ`, not `f32`; rounding, `NaN`,
and that the Rust code follows these formulas are tested, not proved.
-/

namespace ProvableContracts.Autograd
open scoped Classical

/-- Uncertainty score `1 - foldl max 0 p`, matching `UncertaintySampling::score`. -/
noncomputable def queryUncertainty {k : ℕ} (p : Fin k → ℝ) : ℝ :=
  1 - (List.finRange k).foldl (fun a i => max a (p i)) 0
/-- Cut entropy `∑ i, if c < p i then -(p i * log (p i)) else 0` (`EntropySampling`, `QBC`). -/
noncomputable def queryEntropy {k : ℕ} (c : ℝ) (p : Fin k → ℝ) : ℝ :=
  ∑ i, if c < p i then -(p i * Real.log (p i)) else 0
/-- Vote share `v / n` for class `c`, matching `QueryByCommittee::score_committee`. -/
noncomputable def queryVoteShare {m k : ℕ} (vote : Fin m → Fin k) (c : Fin k) : ℝ :=
  ((Finset.univ.filter fun j => vote j = c).card : ℝ) / (m : ℝ)

private theorem foldl_max_le {ι : Type*} (f : ι → ℝ) :
    ∀ (l : List ι) (a b : ℝ), a ≤ b → (∀ i ∈ l, f i ≤ b) → l.foldl (fun x i => max x (f i)) a ≤ b
  | [], _, _, ha, _ => ha
  | i :: t, a, b, ha, hl => foldl_max_le f t (max a (f i)) b
      (max_le ha (hl i List.mem_cons_self)) fun j hj => hl j (List.mem_cons_of_mem i hj)
private theorem le_foldl_max {ι : Type*} (f : ι → ℝ) :
    ∀ (l : List ι) (a : ℝ), a ≤ l.foldl (fun x i => max x (f i)) a ∧
      ∀ i ∈ l, f i ≤ l.foldl (fun x j => max x (f j)) a
  | [], a => ⟨le_refl a, fun _ hi => nomatch hi⟩
  | j :: t, a => have ⟨h1, h2⟩ := le_foldl_max f t (max a (f j));
    ⟨le_trans (le_max_left _ _) h1, fun i hi => (List.mem_cons.mp hi).elim
      (fun h => by rw [h]; exact le_trans (le_max_right _ _) h1) (h2 i)⟩
private theorem inv_le_foldl_max {k : ℕ} (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    0 < k ∧ 1 / (k : ℝ) ≤ (List.finRange k).foldl (fun a i => max a (p i)) 0 := by
  have hk : 0 < k := Nat.pos_of_ne_zero fun hk0 => by subst hk0; simp at hs
  have hle : ∑ i : Fin k, p i ≤ ∑ _i : Fin k, (List.finRange k).foldl (fun a i => max a (p i)) 0 :=
    Finset.sum_le_sum fun i _ => (le_foldl_max p (List.finRange k) 0).2 i (List.mem_finRange i)
  rw [hs, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hle
  exact ⟨hk, (div_le_iff₀ (Nat.cast_pos.mpr hk)).mpr (by rw [mul_comm]; exact hle)⟩
private theorem entropyTerm_nonneg {c x : ℝ} (hc : 0 ≤ c) (hx : x ≤ 1) :
    0 ≤ if c < x then -(x * Real.log x) else 0 := by
  by_cases h : c < x
  · rw [if_pos h]; exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (lt_of_le_of_lt hc h).le
      (le_of_le_of_eq (Real.log_le_log (lt_of_le_of_lt hc h) hx) Real.log_one))
  · rw [if_neg h]

/-- Models `UncertaintySampling::score` in `crates/aprender-core/src/active_learning.rs`.
`h0`: entries `≥ 0` (unchecked; `> 1` with negatives can give `< 0`); `hs`: sum `1` (implies
`0 < k` and `≤ 1`; on `k = 0` `check_non_empty_prediction` panics, else sum is unchecked). -/
theorem queryUncertainty_mem_Icc {k : ℕ} (p : Fin k → ℝ) (h0 : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    queryUncertainty p ∈ Set.Icc (0 : ℝ) (1 - 1 / (k : ℝ)) := by
  have hM1 := foldl_max_le p (List.finRange k) 0 1 zero_le_one fun i _ =>
    (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ i)).trans_eq hs
  have hMlo := (inv_le_foldl_max p hs).2
  unfold queryUncertainty; exact ⟨by linarith, by linarith⟩
example : queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) ∈ Set.Icc (0 : ℝ) (1 - 1 / (2 : ℝ)) := by
  simpa only [Nat.cast_ofNat] using queryUncertainty_mem_Icc (fun _ : Fin 2 => (1 / 2 : ℝ))
    (fun _ => by norm_num) (by rw [Fin.sum_univ_two]; norm_num)

/-- Models why `UncertaintySampling::score` calls `check_non_empty_prediction`: empty would
score `1`, strictly above any normalized vector (`QueryStrategy::select` would pick it first);
code panics instead. `hs`: sum `1` (`0 < k` follows; unchecked, all `≤ 0` also scores `1`). -/
theorem queryUncertainty_empty {k : ℕ} (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    queryUncertainty (Fin.elim0 : Fin 0 → ℝ) = 1 ∧
      queryUncertainty p < queryUncertainty (Fin.elim0 : Fin 0 → ℝ) := by
  have he : queryUncertainty (Fin.elim0 : Fin 0 → ℝ) = 1 := by simp [queryUncertainty]
  obtain ⟨hk, hMlo⟩ := inv_le_foldl_max p hs
  have hinv : (0 : ℝ) < 1 / (k : ℝ) := one_div_pos.mpr (Nat.cast_pos.mpr hk)
  exact ⟨he, by rw [he]; unfold queryUncertainty; linarith⟩
example : queryUncertainty (Fin.elim0 : Fin 0 → ℝ) = 1 ∧
    queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) < queryUncertainty (Fin.elim0 : Fin 0 → ℝ) :=
  queryUncertainty_empty _ (by rw [Fin.sum_univ_two]; norm_num)

/-- Models `EntropySampling::score` (`c = 1e-10`) and `QueryByCommittee::score_committee`
(`c = 0`, on vote shares). `hc`: `0 ≤ c` (if `c < 0`, `0` passes and gives `NaN` in `f32`);
`hp`: `p i ≤ 1` (unchecked in `EntropySampling`, where `> 1` adds `< 0`; `0 ≤ p i` unneeded). -/
theorem queryEntropy_nonneg {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (p : Fin k → ℝ) (hp : ∀ i, p i ≤ 1) :
    0 ≤ queryEntropy c p := Finset.sum_nonneg fun i _ => entropyTerm_nonneg hc (hp i)
example : 0 ≤ queryEntropy (1 / 10 ^ 10) (fun _ : Fin 2 => (1 / 2 : ℝ)) :=
  queryEntropy_nonneg _ (by norm_num) _ fun _ => by norm_num

/-- Models why `EntropySampling::score` calls `check_non_empty_prediction`: empty would score `0`,
tying a certain one-hot prediction; the code panics instead. `hc`: `0 ≤ c` (skips `0`; if `c < 0`,
`0.0_f32.ln()` gives `NaN`); `j : Fin k` picks the certain class (implies `0 < k`). -/
theorem queryEntropy_empty {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (j : Fin k) :
    queryEntropy c (Fin.elim0 : Fin 0 → ℝ) = 0 ∧ queryEntropy c (Fin.elim0 : Fin 0 → ℝ) =
      queryEntropy c (fun i : Fin k => if i = j then (1 : ℝ) else 0) := by
  have h0 : queryEntropy c (Fin.elim0 : Fin 0 → ℝ) = 0 := by simp [queryEntropy]
  refine ⟨h0, ?_⟩; rw [h0, queryEntropy]; symm; refine Finset.sum_eq_zero fun i _ => ?_
  by_cases hij : i = j
  · rw [if_pos hij, Real.log_one, mul_zero, neg_zero, ite_self]
  · rw [if_neg hij, if_neg (not_lt.mpr hc)]
example : queryEntropy 0 (Fin.elim0 : Fin 0 → ℝ) = 0 ∧ queryEntropy 0 (Fin.elim0 : Fin 0 → ℝ) =
    queryEntropy 0 (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) :=
  queryEntropy_empty 0 (le_refl 0) (0 : Fin 2)

/-- Models vote shares `v / n` in `QueryByCommittee::score_committee`. `hm`: `0 < m`; on `m = 0`,
`score_committee` returns `vec![]` early rather than dividing by `0` (`NaN` in `f32`). -/
theorem queryVoteShare_mem_Icc {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) (c : Fin k) :
    queryVoteShare vote c ∈ Set.Icc (0 : ℝ) 1 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  exact ⟨div_nonneg (Nat.cast_nonneg _) hm'.le, (div_le_iff₀ hm').mpr (by
    rw [one_mul]; exact Nat.cast_le.mpr ((Finset.card_le_univ _).trans_eq (Fintype.card_fin m)))⟩
example : queryVoteShare (fun i : Fin 3 => if i = 0 then (0 : Fin 2) else 1) 1 ∈
    Set.Icc (0 : ℝ) 1 := queryVoteShare_mem_Icc (by norm_num) _ 1

/-- Models vote entropy in `QueryByCommittee::score_committee`: `0` iff all members vote alike.
`hm`: `0 < m`; on `m = 0`, `score_committee` returns `vec![]` early (and panics if member count
≠ `n_members`, sample counts differ, or any prediction is empty or has a mismatched length). -/
theorem queryVoteEntropy_eq_zero_iff {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) :
    queryEntropy 0 (queryVoteShare vote) = 0 ↔ ∀ i j, vote i = vote j := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm; constructor
  · intro hzero i j; by_contra hne
    set c := vote i; set S := Finset.univ.filter fun t : Fin m => vote t = c
    have hpos : 0 < S.card := Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨by simp, rfl⟩⟩
    have hlt : S.card < m := Nat.lt_of_le_of_ne ((Finset.card_le_univ S).trans_eq
      (Fintype.card_fin m)) fun heq => hne ((Finset.mem_filter.mp ((Finset.eq_univ_of_card S
        (heq.trans (Fintype.card_fin m).symm)).symm ▸ Finset.mem_univ j)).2).symm
    have hp0 : 0 < queryVoteShare vote c := div_pos (Nat.cast_pos.mpr hpos) hm'
    have hp1 : queryVoteShare vote c < 1 :=
      (div_lt_iff₀ hm').mpr (by rw [one_mul]; exact Nat.cast_lt.mpr hlt)
    have hterm := neg_pos.mpr (mul_neg_of_pos_of_neg hp0
      (lt_of_lt_of_eq (Real.log_lt_log hp0 hp1) Real.log_one))
    have hsum := Finset.single_le_sum (fun d _ =>
      entropyTerm_nonneg (le_refl 0) (queryVoteShare_mem_Icc hm vote d).2) (Finset.mem_univ c)
    rw [if_pos hp0] at hsum; change _ ≤ queryEntropy 0 (queryVoteShare vote) at hsum; linarith
  · intro hagree; refine Finset.sum_eq_zero fun c _ => ?_; by_cases hc : vote ⟨0, hm⟩ = c
    · have hf : (Finset.univ.filter fun t : Fin m => vote t = c) = Finset.univ :=
        Finset.filter_true_of_mem fun t _ => (hagree t ⟨0, hm⟩).trans hc
      rw [queryVoteShare, hf, Finset.card_univ, Fintype.card_fin, div_self hm'.ne']; simp
    · have hf : (Finset.univ.filter fun t : Fin m => vote t = c) = ∅ :=
        Finset.ext fun t => by simp [hagree t ⟨0, hm⟩, hc]
      rw [queryVoteShare, hf]; simp
example : let v : Fin 3 → Fin 2 := fun i => if i = 0 then 0 else 1;
    queryEntropy 0 (queryVoteShare v) = 0 ↔ ∀ i j, v i = v j :=
  queryVoteEntropy_eq_zero_iff (by norm_num) _

end ProvableContracts.Autograd
