import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.List.FinRange
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Active Learning Query Scores
Models `UncertaintySampling::score`, `EntropySampling::score`, `QueryByCommittee::score_committee`,
and `check_non_empty_prediction` in `crates/aprender-core/src/active_learning.rs`
(`contracts/active-learning-v1.yaml`). `EntropySampling::score` cuts at `1e-10` (dropping terms
`≤ 1e-10`), while the contract's `entropy_score` formula uses cut `0`; `score_committee` uses cut
`0` on vote shares. All statements are over `ℝ`, not `f32`; rounding, `NaN`, `argmax` tie-breaking
in QBC, and that the Rust code follows these formulas are tested, not proved.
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
private theorem entropyTerm_le_gibbs {c x r : ℝ} (hc : 0 ≤ c) (hr : 0 < r)
    (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    (if c < x then -(x * Real.log x) else 0) ≤ x * Real.log r + 1 / r - x := by
  rcases eq_or_lt_of_le hx0 with hx0' | hxpos
  · rw [← hx0', if_neg (not_lt.mpr hc)]; simp only [zero_mul, zero_add, sub_zero]
    exact div_nonneg zero_le_one hr.le
  · set a := Real.log r + Real.log x with ha
    have h1 : -a + 1 ≤ Real.exp (-a) := Real.add_one_le_exp (-a)
    have h2 : Real.exp (-a) * Real.exp a = 1 := by
      have harg : -a + a = 0 := by ring
      rw [← Real.exp_add, harg, Real.exp_zero]
    have h3 : Real.exp a = r * x := by
      rw [ha, Real.exp_add, Real.exp_log hr, Real.exp_log hxpos]
    have h4 : (-a + 1) * (r * x) ≤ 1 := by
      calc (-a + 1) * (r * x) = (-a + 1) * Real.exp a := by rw [h3]
        _ ≤ Real.exp (-a) * Real.exp a := mul_le_mul_of_nonneg_right h1 (Real.exp_pos a).le
        _ = 1 := h2
    have h5 : -(x * Real.log x) - x * Real.log r + x ≤ 1 / r :=
      (le_div_iff₀ hr).mpr (by
        have heq : (-(x * Real.log x) - x * Real.log r + x) * r = (-a + 1) * (r * x) := by
          rw [ha]; ring
        rw [heq]; exact h4)
    have hbound : -(x * Real.log x) ≤ x * Real.log r + 1 / r - x := by linarith
    by_cases hcx : c < x
    · rw [if_pos hcx]; exact hbound
    · rw [if_neg hcx]
      have hnn : 0 ≤ -(x * Real.log x) := neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos
        hxpos.le (le_of_le_of_eq (Real.log_le_log hxpos hx1) Real.log_one))
      exact hnn.trans hbound
private theorem eq_oneHot_of_eq_one {k : ℕ} (p : Fin k → ℝ) (h0 : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (j : Fin k) (hj : p j = 1) :
    p = fun i => if i = j then (1 : ℝ) else 0 := by
  funext i; by_cases hij : i = j
  · rw [if_pos hij, hij, hj]
  · rw [if_neg hij]
    have hle : ∑ t : Fin k, ((if t = j then p j else 0) + (if t = i then p i else 0)) ≤
        ∑ t : Fin k, p t := Finset.sum_le_sum fun t _ => by
      by_cases htj : t = j
      · have hti : t ≠ i := fun h => hij (h.symm.trans htj)
        rw [if_pos htj, if_neg hti, add_zero, htj]
      · by_cases hti : t = i
        · rw [if_neg htj, if_pos hti, zero_add, hti]
        · rw [if_neg htj, if_neg hti, add_zero]; exact h0 t
    have h1 : ∀ a : Fin k, (∑ t : Fin k, if t = a then p a else 0) = p a := fun a => by
      rw [Finset.sum_eq_single a]
      · exact if_pos rfl
      · intro t _ ht; exact if_neg ht
      · intro h; exact absurd (Finset.mem_univ a) h
    rw [Finset.sum_add_distrib, h1 j, h1 i, hs, hj] at hle
    linarith [h0 i]
private theorem queryVoteShare_sum {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) :
    ∑ c : Fin k, queryVoteShare vote c = 1 := by
  have hm' : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hcard : ∀ c : Fin k,
      ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ) =
        ∑ j : Fin m, if vote j = c then (1 : ℝ) else 0 := fun c => by
    calc ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ)
        = ∑ _j ∈ Finset.univ.filter (fun j : Fin m => vote j = c), (1 : ℝ) := by
            rw [Finset.sum_const, nsmul_eq_mul, mul_one]
      _ = ∑ j : Fin m, if vote j = c then (1 : ℝ) else 0 := by rw [Finset.sum_filter]
  have hinner : ∀ j : Fin m, (∑ c : Fin k, if vote j = c then (1 : ℝ) else 0) = 1 := fun j => by
    rw [Finset.sum_eq_single (vote j)]
    · exact if_pos rfl
    · intro c _ hc; exact if_neg (Ne.symm hc)
    · intro h; exact absurd (Finset.mem_univ (vote j)) h
  have hsum : ∑ c : Fin k, ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ) =
      (m : ℝ) := by
    calc ∑ c : Fin k, ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ)
        = ∑ c : Fin k, ∑ j : Fin m, if vote j = c then (1 : ℝ) else 0 :=
            Finset.sum_congr rfl fun c _ => hcard c
      _ = ∑ j : Fin m, ∑ c : Fin k, if vote j = c then (1 : ℝ) else 0 := Finset.sum_comm
      _ = ∑ _j : Fin m, (1 : ℝ) := Finset.sum_congr rfl fun j _ => hinner j
      _ = (m : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  calc ∑ c : Fin k, queryVoteShare vote c
      = ∑ c : Fin k,
          ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ) * (m : ℝ)⁻¹ :=
        Finset.sum_congr rfl fun c _ => by rw [queryVoteShare, div_eq_mul_inv]
    _ = (∑ c : Fin k,
          ((Finset.univ.filter fun j : Fin m => vote j = c).card : ℝ)) * (m : ℝ)⁻¹ := by
        rw [← Finset.sum_mul]
    _ = (m : ℝ) * (m : ℝ)⁻¹ := by rw [hsum]
    _ = 1 := by rw [← div_eq_mul_inv, div_self hm'.ne']

/-- Models `UncertaintySampling::score` in `crates/aprender-core/src/active_learning.rs`.
`h0`: entries `≥ 0` (unchecked; `> 1` with negatives can give `< 0`); `hs`: sum `1` (implies
`0 < k`, and with `h0` implies `p i ≤ 1`; on `k = 0`, `check_non_empty_prediction` panics,
else sum is unchecked). -/
theorem queryUncertainty_mem_Icc {k : ℕ} (p : Fin k → ℝ) (h0 : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    queryUncertainty p ∈ Set.Icc (0 : ℝ) (1 - 1 / (k : ℝ)) := by
  have hM1 := foldl_max_le p (List.finRange k) 0 1 zero_le_one fun i _ =>
    (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ i)).trans_eq hs
  have hMlo := (inv_le_foldl_max p hs).2
  unfold queryUncertainty; exact ⟨by linarith, by linarith⟩
example : queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) ∈ Set.Icc (0 : ℝ) (1 - 1 / (2 : ℝ)) := by
  simpa only [Nat.cast_ofNat] using queryUncertainty_mem_Icc (fun _ : Fin 2 => (1 / 2 : ℝ))
    (fun _ => by norm_num) (by rw [Fin.sum_univ_two]; norm_num)

/-- Models the perfectly confident case of `UncertaintySampling::score`: any vector bounded above
by `1` (`hp`, unchecked in code) with `p j = 1` (`hj`; `j : Fin k` implies `0 < k`) scores `0`. -/
theorem queryUncertainty_eq_zero_of_one {k : ℕ} (p : Fin k → ℝ) (hp : ∀ i, p i ≤ 1)
    (j : Fin k) (hj : p j = 1) : queryUncertainty p = 0 := by
  have hle := foldl_max_le p (List.finRange k) 0 1 zero_le_one fun i _ => hp i
  have hge := (le_foldl_max p (List.finRange k) 0).2 j (List.mem_finRange j)
  unfold queryUncertainty; linarith
example : queryUncertainty (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) = 0 :=
  queryUncertainty_eq_zero_of_one _
    (fun i => by
      by_cases h : i = 0
      · rw [if_pos h]
      · rw [if_neg h]; exact zero_le_one)
    (0 : Fin 2) (if_pos rfl)

/-- Models the one-hot case of `UncertaintySampling::score`: a one-hot vector at `j : Fin k`
(implies `0 < k`) has uncertainty `0`. -/
theorem queryUncertainty_oneHot {k : ℕ} (j : Fin k) :
    queryUncertainty (fun i : Fin k => if i = j then (1 : ℝ) else 0) = 0 :=
  queryUncertainty_eq_zero_of_one _
    (fun i => by
      by_cases h : i = j
      · rw [if_pos h]
      · rw [if_neg h]; exact zero_le_one)
    j (if_pos rfl)
example : queryUncertainty (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) = 0 :=
  queryUncertainty_oneHot (0 : Fin 2)

/-- Models the uniform case of `UncertaintySampling::score`: `1 / k` across `k` classes scores
`1 - 1 / k`. `hk`: `0 < k` (on `k = 0`, `check_non_empty_prediction` panics). -/
theorem queryUncertainty_uniform {k : ℕ} (hk : 0 < k) :
    queryUncertainty (fun _ : Fin k => 1 / (k : ℝ)) = 1 - 1 / (k : ℝ) := by
  have hle := foldl_max_le (fun _ : Fin k => 1 / (k : ℝ)) (List.finRange k) 0 (1 / (k : ℝ))
    (div_nonneg zero_le_one (Nat.cast_nonneg k)) fun _ _ => le_refl _
  have hge := (le_foldl_max (fun _ : Fin k => 1 / (k : ℝ)) (List.finRange k) 0).2
    ⟨0, hk⟩ (List.mem_finRange ⟨0, hk⟩)
  unfold queryUncertainty; linarith
example : queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) = 1 - 1 / (2 : ℝ) := by
  simpa only [Nat.cast_ofNat] using queryUncertainty_uniform (k := 2) (by norm_num)

/-- Models `AL-INV-005`: for `k ≥ 2`, the uniform distribution has strictly higher (hence `≥`)
uncertainty than any one-hot vector (`0 < 1 - 1 / k`). `hk`: `2 ≤ k` (at `k = 1`, both equal `0`;
on `k = 0`, `check_non_empty_prediction` panics). -/
theorem queryUncertainty_oneHot_lt_uniform {k : ℕ} (hk : 2 ≤ k) (j : Fin k) :
    queryUncertainty (fun i : Fin k => if i = j then (1 : ℝ) else 0) <
      queryUncertainty (fun _ : Fin k => 1 / (k : ℝ)) := by
  have hkpos : 0 < k := by omega
  rw [queryUncertainty_oneHot j, queryUncertainty_uniform hkpos]
  have hk0 : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hkpos
  have hk1 : (1 : ℝ) < (k : ℝ) := by
    have h : ((1 : ℕ) : ℝ) < (k : ℝ) := Nat.cast_lt.mpr (by omega)
    simpa using h
  have hlt : 1 / (k : ℝ) < 1 := (div_lt_iff₀ hk0).mpr (by rw [one_mul]; exact hk1)
  linarith
example : queryUncertainty (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) <
    queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) := by
  simpa only [Nat.cast_ofNat] using
    queryUncertainty_oneHot_lt_uniform (k := 2) (by omega) (0 : Fin 2)

/-- Bundles the `uncertainty_score` invariants (`contracts/active-learning-v1.yaml`) for `hk`:
`0 < k` (`check_non_empty_prediction` panics on `k = 0`): bounds `[0, 1 - 1 / k] ⊆ [0, 1]` on
valid probability vectors, `0` when some entry is `1` (with entries `≤ 1`), and `1 - 1 / k` on
the uniform vector. -/
theorem queryUncertainty_invariants {k : ℕ} (hk : 0 < k) :
    (∀ p : Fin k → ℝ, (∀ i, 0 ≤ p i) → (∑ i, p i = 1) →
      queryUncertainty p ∈ Set.Icc (0 : ℝ) (1 - 1 / (k : ℝ)) ∧
        queryUncertainty p ∈ Set.Icc (0 : ℝ) 1) ∧
    (∀ p : Fin k → ℝ, (∀ i, p i ≤ 1) → ∀ j : Fin k, p j = 1 → queryUncertainty p = 0) ∧
    queryUncertainty (fun _ : Fin k => 1 / (k : ℝ)) = 1 - 1 / (k : ℝ) := by
  refine ⟨fun p h0 hs => ?_, fun p hp j hj => queryUncertainty_eq_zero_of_one p hp j hj,
    queryUncertainty_uniform hk⟩
  have hmem := queryUncertainty_mem_Icc p h0 hs
  have hinv : (0 : ℝ) ≤ 1 / (k : ℝ) := div_nonneg zero_le_one (Nat.cast_nonneg k)
  exact ⟨hmem, ⟨hmem.1, by linarith [hmem.2]⟩⟩
example : queryUncertainty (fun _ : Fin 2 => (1 / 2 : ℝ)) = 1 - 1 / (2 : ℝ) := by
  simpa only [Nat.cast_ofNat] using (queryUncertainty_invariants (k := 2) (by omega)).2.2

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
(`c = 0`, on vote shares). `hc`: `0 ≤ c` (if `c < 0`, `0` passes and `0.0_f32 * 0.0_f32.ln()` is
`0.0 * -inf = NaN` in `f32`); `hp`: `p i ≤ 1` (unchecked in `EntropySampling`, where `> 1` adds
`< 0`; `0 ≤ p i` is unneeded). -/
theorem queryEntropy_nonneg {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (p : Fin k → ℝ) (hp : ∀ i, p i ≤ 1) :
    0 ≤ queryEntropy c p := Finset.sum_nonneg fun i _ => entropyTerm_nonneg hc (hp i)
example : 0 ≤ queryEntropy (1 / 10 ^ 10) (fun _ : Fin 2 => (1 / 2 : ℝ)) :=
  queryEntropy_nonneg _ (by norm_num) _ fun _ => by norm_num

/-- Models why `EntropySampling::score` calls `check_non_empty_prediction`: empty would score `0`,
tying a certain one-hot prediction; the code panics instead. `hc`: `0 ≤ c` (skips `0`; if `c < 0`,
`0.0_f32.ln()` is `-inf` and `0.0_f32 * -inf` gives `NaN`); `j : Fin k` picks the certain class
(implies `0 < k`). -/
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

/-- Models the one-hot case of `EntropySampling::score` (`c = 1e-10`) and
`QueryByCommittee::score_committee` (`c = 0`): a one-hot vector at `j : Fin k` (implies `0 < k`)
has cut entropy `0` for any `hc : 0 ≤ c`. -/
theorem queryEntropy_oneHot {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (j : Fin k) :
    queryEntropy c (fun i : Fin k => if i = j then (1 : ℝ) else 0) = 0 :=
  (queryEntropy_empty c hc j).2.symm.trans (queryEntropy_empty c hc j).1
example : queryEntropy (1 / 10 ^ 10) (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) = 0 :=
  queryEntropy_oneHot _ (by norm_num) (0 : Fin 2)

/-- Models the degenerate case of `EntropySampling::score` (`c = 1e-10`) and the cut-`0` formula:
any valid probability vector (`h0`, `hs`, unchecked in code) with `p j = 1` (`hj`) has cut
entropy `0` for any `hc : 0 ≤ c`. -/
theorem queryEntropy_eq_zero_of_one {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (p : Fin k → ℝ)
    (h0 : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (j : Fin k) (hj : p j = 1) :
    queryEntropy c p = 0 := by
  rw [eq_oneHot_of_eq_one p h0 hs j hj]
  exact queryEntropy_oneHot c hc j
example : queryEntropy (1 / 10 ^ 10) (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) = 0 :=
  queryEntropy_eq_zero_of_one _ (by norm_num) _
    (fun i => by
      by_cases h : i = 0
      · rw [if_pos h]; exact zero_le_one
      · rw [if_neg h])
    (by
      have h10 : (1 : Fin 2) ≠ 0 := by decide
      rw [Fin.sum_univ_two, if_pos rfl, if_neg h10, add_zero])
    (0 : Fin 2) (if_pos rfl)

/-- Models the upper bound `H(p) ≤ ln k` for `EntropySampling::score` (`c = 1e-10`) and the cut-`0`
formula: for `hc : 0 ≤ c`, dropped terms `≤ c` are non-negative, so cut entropy is at most `ln k`
on valid probability vectors (`h0`, `hs`; implies `0 < k` and `p i ≤ 1`; unchecked in code, where
`k = 0` panics at `check_non_empty_prediction`). -/
theorem queryEntropy_le_log {k : ℕ} (c : ℝ) (hc : 0 ≤ c) (p : Fin k → ℝ)
    (h0 : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    queryEntropy c p ≤ Real.log (k : ℝ) := by
  have hk : 0 < k := Nat.pos_of_ne_zero fun hk0 => by subst hk0; simp at hs
  have hk' : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hp1 : ∀ i, p i ≤ 1 := fun i =>
    (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ i)).trans_eq hs
  have hsum : queryEntropy c p ≤ ∑ i : Fin k, (p i * Real.log (k : ℝ) + 1 / (k : ℝ) - p i) :=
    Finset.sum_le_sum fun i _ => entropyTerm_le_gibbs hc hk' (h0 i) (hp1 i)
  have hrhs : ∑ i : Fin k, (p i * Real.log (k : ℝ) + 1 / (k : ℝ) - p i) = Real.log (k : ℝ) := by
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, hs, one_mul,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_one_div, div_self hk'.ne']
    ring
  exact hsum.trans_eq hrhs
example : queryEntropy (1 / 10 ^ 10) (fun _ : Fin 2 => (1 / 2 : ℝ)) ≤ Real.log 2 := by
  simpa only [Nat.cast_ofNat] using queryEntropy_le_log (1 / 10 ^ 10) (by norm_num)
    (fun _ : Fin 2 => (1 / 2 : ℝ)) (fun _ => by norm_num) (by rw [Fin.sum_univ_two]; norm_num)

/-- Models the uniform case of cut entropy: `queryEntropy c (1 / k) = ln k` when `hk : 0 < k` and
`hc : c < 1 / k`. For the contract's cut-`0` formula this holds for all `k > 0`; for
`EntropySampling::score` (`c = 1e-10`) it holds for `k < 10^10`, whereas for `1 / k ≤ 1e-10`
every term is dropped and the cut entropy is `0`. -/
theorem queryEntropy_uniform {k : ℕ} (hk : 0 < k) (c : ℝ) (hc : c < 1 / (k : ℝ)) :
    queryEntropy c (fun _ : Fin k => 1 / (k : ℝ)) = Real.log (k : ℝ) := by
  have hk' : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hlog : Real.log (1 / (k : ℝ)) = -Real.log (k : ℝ) := by
    have h1 : Real.exp (Real.log (1 / (k : ℝ)) + Real.log (k : ℝ)) = 1 := by
      rw [Real.exp_add, Real.exp_log (div_pos zero_lt_one hk'), Real.exp_log hk',
        mul_comm, mul_one_div, div_self hk'.ne']
    have h2 := congrArg Real.log h1
    rw [Real.log_exp, Real.log_one] at h2; linarith
  unfold queryEntropy
  simp only [if_pos hc, hlog, mul_neg, neg_neg, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  rw [← mul_assoc, mul_one_div, div_self hk'.ne', one_mul]
example : queryEntropy (1 / 10 ^ 10) (fun _ : Fin 2 => (1 / 2 : ℝ)) = Real.log 2 := by
  simpa only [Nat.cast_ofNat] using
    queryEntropy_uniform (k := 2) (by omega) (1 / 10 ^ 10) (by norm_num)

/-- Bundles the `entropy_score` invariants (`contracts/active-learning-v1.yaml`) for cut
`hc : 0 ≤ c` (`c = 0` for the formula, `c = 1e-10` for `EntropySampling::score`): non-negativity
when `p i ≤ 1`, upper bound `≤ ln k` on valid probability vectors, `0` on degenerate probability
vectors (`p j = 1`), and `= ln k` on the uniform vector when `0 < k` and `c < 1 / k`. -/
theorem queryEntropy_invariants {k : ℕ} (c : ℝ) (hc : 0 ≤ c) :
    (∀ p : Fin k → ℝ, (∀ i, p i ≤ 1) → 0 ≤ queryEntropy c p) ∧
    (∀ p : Fin k → ℝ, (∀ i, 0 ≤ p i) → (∑ i, p i = 1) →
      queryEntropy c p ≤ Real.log (k : ℝ)) ∧
    (∀ p : Fin k → ℝ, (∀ i, 0 ≤ p i) → (∑ i, p i = 1) →
      ∀ j : Fin k, p j = 1 → queryEntropy c p = 0) ∧
    (0 < k → c < 1 / (k : ℝ) →
      queryEntropy c (fun _ : Fin k => 1 / (k : ℝ)) = Real.log (k : ℝ)) :=
  ⟨fun p hp => queryEntropy_nonneg c hc p hp,
   fun p h0 hs => queryEntropy_le_log c hc p h0 hs,
   fun p h0 hs j hj => queryEntropy_eq_zero_of_one c hc p h0 hs j hj,
   fun hk hck => queryEntropy_uniform hk c hck⟩
example : queryEntropy (1 / 10 ^ 10) (fun _ : Fin 2 => (1 / 2 : ℝ)) ≤ Real.log 2 := by
  simpa only [Nat.cast_ofNat] using
    (queryEntropy_invariants (k := 2) (1 / 10 ^ 10) (by norm_num)).2.1
      (fun _ : Fin 2 => (1 / 2 : ℝ)) (fun _ => by norm_num)
      (by rw [Fin.sum_univ_two]; norm_num)

/-- Models vote shares `v / n` in `QueryByCommittee::score_committee`. `hm`: `0 < m`; on `m = 0`,
`score_committee` returns `vec![]` early rather than indexing `committee_preds[0]` or dividing
by `0` (`0.0_f32 / 0.0_f32` is `NaN`). -/
theorem queryVoteShare_mem_Icc {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) (c : Fin k) :
    queryVoteShare vote c ∈ Set.Icc (0 : ℝ) 1 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  exact ⟨div_nonneg (Nat.cast_nonneg _) hm'.le, (div_le_iff₀ hm').mpr (by
    rw [one_mul]; exact Nat.cast_le.mpr ((Finset.card_le_univ _).trans_eq (Fintype.card_fin m)))⟩
example : queryVoteShare (fun i : Fin 3 => if i = 0 then (0 : Fin 2) else 1) 1 ∈
    Set.Icc (0 : ℝ) 1 := queryVoteShare_mem_Icc (by norm_num) _ 1

/-- Models vote-entropy non-negativity in `QueryByCommittee::score_committee`: `0 ≤ H_vote`
(composing `queryVoteShare_mem_Icc` and `queryEntropy_nonneg` at cut `0`). `hm`: `0 < m`; on
`m = 0`, `score_committee` returns `vec![]` early; for `m > 0`, it panics if member count ≠
`n_members`, sample counts differ, or any prediction is empty or has a mismatched length. -/
theorem queryVoteEntropy_nonneg {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) :
    0 ≤ queryEntropy 0 (queryVoteShare vote) :=
  queryEntropy_nonneg 0 (le_refl 0) (queryVoteShare vote)
    fun c => (queryVoteShare_mem_Icc hm vote c).2
example : 0 ≤ queryEntropy 0
    (queryVoteShare (fun i : Fin 3 => if i = 0 then (0 : Fin 2) else 1)) :=
  queryVoteEntropy_nonneg (by norm_num) _

/-- Models vote entropy in `QueryByCommittee::score_committee`: `0` iff all members vote alike.
`hm`: `0 < m`; on `m = 0`, `score_committee` returns `vec![]` early; for `m > 0`, it panics if
member count ≠ `n_members`, sample counts differ, or any prediction is empty or has a mismatched
length. -/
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

/-- Models the upper bound `H_vote ≤ ln k` in `QueryByCommittee::score_committee`. `hm`: `0 < m`
(also implies `0 < k` via `vote ⟨0, hm⟩`); on `m = 0`, `score_committee` returns `vec![]` early;
for `m > 0`, it panics if member count ≠ `n_members`, sample counts differ, or any prediction is
empty or has a mismatched length. -/
theorem queryVoteEntropy_le_log {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) :
    queryEntropy 0 (queryVoteShare vote) ≤ Real.log (k : ℝ) :=
  queryEntropy_le_log 0 (le_refl 0) (queryVoteShare vote)
    (fun c => (queryVoteShare_mem_Icc hm vote c).1) (queryVoteShare_sum hm vote)
example : queryEntropy 0
    (queryVoteShare (fun i : Fin 3 => if i = 0 then (0 : Fin 2) else 1)) ≤ Real.log 2 := by
  simpa only [Nat.cast_ofNat] using queryVoteEntropy_le_log (by norm_num)
    (fun i : Fin 3 => if i = 0 then (0 : Fin 2) else 1)

/-- Models the maximum of vote entropy in `QueryByCommittee::score_committee`: when every class
receives the same number of votes (`heven`), vote entropy attains `ln k`. `hm`: `0 < m` (implies
`0 < k`); on `m = 0`, `score_committee` returns `vec![]` early; for `m > 0`, it panics if member
count ≠ `n_members`, sample counts differ, or any prediction is empty or has a mismatched
length. -/
theorem queryVoteEntropy_evenSplit {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k)
    (heven : ∀ c₁ c₂ : Fin k,
      (Finset.univ.filter fun j : Fin m => vote j = c₁).card =
        (Finset.univ.filter fun j : Fin m => vote j = c₂).card) :
    queryEntropy 0 (queryVoteShare vote) = Real.log (k : ℝ) := by
  have hk : 0 < k := (vote ⟨0, hm⟩).pos
  have hk' : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  let c₀ : Fin k := ⟨0, hk⟩
  have hsh : ∀ c : Fin k, queryVoteShare vote c = queryVoteShare vote c₀ := fun c => by
    unfold queryVoteShare; rw [heven c c₀]
  have hmul : (k : ℝ) * queryVoteShare vote c₀ = 1 := by
    calc (k : ℝ) * queryVoteShare vote c₀
        = ∑ _c : Fin k, queryVoteShare vote c₀ := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = ∑ c : Fin k, queryVoteShare vote c :=
            Finset.sum_congr rfl fun c _ => (hsh c).symm
      _ = 1 := queryVoteShare_sum hm vote
  have hs0 : queryVoteShare vote c₀ = 1 / (k : ℝ) := by
    calc queryVoteShare vote c₀
        = 1 * queryVoteShare vote c₀ := (one_mul _).symm
      _ = (1 / (k : ℝ) * (k : ℝ)) * queryVoteShare vote c₀ := by
          rw [mul_comm (1 / (k : ℝ)), mul_one_div, div_self hk'.ne']
      _ = 1 / (k : ℝ) * ((k : ℝ) * queryVoteShare vote c₀) := mul_assoc _ _ _
      _ = 1 / (k : ℝ) * 1 := by rw [hmul]
      _ = 1 / (k : ℝ) := mul_one _
  have hfun : queryVoteShare vote = fun _ : Fin k => 1 / (k : ℝ) :=
    funext fun c => (hsh c).trans hs0
  rw [hfun]
  exact queryEntropy_uniform hk 0 (div_pos zero_lt_one hk')
example : queryEntropy 0 (queryVoteShare (fun i : Fin 2 => i)) = Real.log 2 := by
  have h1 : ∀ c : Fin 2, (Finset.univ.filter fun j : Fin 2 => j = c).card = 1 := fun c => by
    have hf : (Finset.univ.filter fun j : Fin 2 => j = c) = {c} := Finset.ext fun x => by simp
    rw [hf]; simp
  simpa only [Nat.cast_ofNat] using
    queryVoteEntropy_evenSplit (by norm_num) (fun i : Fin 2 => i)
      fun c₁ c₂ => (h1 c₁).trans (h1 c₂).symm

/-- Bundles the `qbc_score` invariants (`contracts/active-learning-v1.yaml`) for `hm : 0 < m`:
non-negativity, upper bound `≤ ln k`, zero iff all members vote alike, and equality `= ln k` when
every class receives the same number of votes. On `m = 0`, `score_committee` returns `vec![]`
early; for `m > 0`, it panics if member count ≠ `n_members`, sample counts differ, or any
prediction is empty or has a mismatched length. -/
theorem queryVoteEntropy_invariants {m k : ℕ} (hm : 0 < m) (vote : Fin m → Fin k) :
    0 ≤ queryEntropy 0 (queryVoteShare vote) ∧
    queryEntropy 0 (queryVoteShare vote) ≤ Real.log (k : ℝ) ∧
    (queryEntropy 0 (queryVoteShare vote) = 0 ↔ ∀ i j, vote i = vote j) ∧
    ((∀ c₁ c₂ : Fin k,
        (Finset.univ.filter fun j : Fin m => vote j = c₁).card =
          (Finset.univ.filter fun j : Fin m => vote j = c₂).card) →
      queryEntropy 0 (queryVoteShare vote) = Real.log (k : ℝ)) :=
  ⟨queryVoteEntropy_nonneg hm vote, queryVoteEntropy_le_log hm vote,
   queryVoteEntropy_eq_zero_iff hm vote, queryVoteEntropy_evenSplit hm vote⟩
example : 0 ≤ queryEntropy 0 (queryVoteShare (fun i : Fin 2 => i)) :=
  (queryVoteEntropy_invariants (by norm_num) (fun i : Fin 2 => i)).1

end ProvableContracts.Autograd
