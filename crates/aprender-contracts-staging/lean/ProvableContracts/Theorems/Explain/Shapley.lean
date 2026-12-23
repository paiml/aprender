import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Nat.Bitwise
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Tactic.Ring

/-! Shapley values, as `aprender-core` (`interpret/mod.rs`) and `aprender-serve`
(`explain_nsamples_shap_explainer.rs`) compute them after the repair, over exact real numbers.
`f` is the model, `x` the sample, `bg r` row `r` of the background data, `n` the features. -/

namespace ProvableContracts.Explain
open Finset Equiv

/-- The loop `c = 1; c = c * (m - s) / (s + 1)` with whole-number division (`m = n - 1`). -/
def chooseLoop (m : ℕ) : ℕ → ℕ
  | 0 => 1
  | s + 1 => chooseLoop m s * (m - s) / (s + 1)

/-- The whole-number divisions of the loop leave no remainder: it counts the choices exactly. -/
theorem chooseLoop_eq (m s : ℕ) : chooseLoop m s = m.choose s := by
  induction s with
  | zero => simp [chooseLoop]
  | succ s ih =>
    rw [chooseLoop, ih, ← Nat.choose_succ_right_eq, Nat.mul_div_cancel _ (Nat.succ_pos s)]

/-- `binomial` of `aprender-serve`: the same loop, over the shorter side. (Its products saturate
only far above the 10 features it is used for.) -/
def binomial (m s : ℕ) : ℕ :=
  if s > m then 0 else if s = 0 ∨ s = m then 1 else chooseLoop m (min s (m - s))

/-- Both crates divide by the same number of choices. -/
theorem binomial_eq (m s : ℕ) : binomial m s = m.choose s := by
  rw [binomial]
  split_ifs with h1 h2
  · exact (Nat.choose_eq_zero_of_lt h1).symm
  · rcases h2 with rfl | rfl <;> simp
  · rw [chooseLoop_eq]
    rcases min_choice s (m - s) with h | h <;> rw [h]
    exact Nat.choose_symm (not_lt.mp h1)

variable {n : ℕ}

/-- `coalition[j] = (mask & (1 << j)) != 0`. -/
def coalition (n mask : ℕ) : Finset (Fin n) := {j | mask &&& 2 ^ (j : ℕ) ≠ 0}

/-- `shapley_exact`: `phi[i] += (values[mask | bit] - values[mask]) / denoms[count_ones(mask)]`
over the masks without `bit`; `values[mask]` is `V` of the coalition of `mask`. -/
noncomputable def shapleyExact (V : Finset (Fin n) → ℝ) (i : Fin n) : ℝ :=
  ∑ mask ∈ range (2 ^ n) with mask &&& 2 ^ (i : ℕ) = 0,
    (V (coalition n (mask ||| 2 ^ (i : ℕ))) - V (coalition n mask)) /
      ((n * chooseLoop (n - 1) (coalition n mask).card : ℕ) : ℝ)

/-- `coalition_value` (core), `compute_marginal` (serve): the mean over the background of the
model on a row that takes the features of `S` from the sample and the others from the background. -/
noncomputable def coalitionValue {m : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) (S : Finset (Fin n)) : ℝ :=
  (∑ r, f (S.piecewise x (bg r))) / m

/-- `expected_value` (core), `base_value` (serve). -/
noncomputable def expectedValue {m : ℕ} (f : (Fin n → ℝ) → ℝ) (bg : Fin m → Fin n → ℝ) : ℝ :=
  (∑ r, f (bg r)) / m

section Masks

lemma mem_coalition (mask : ℕ) (j : Fin n) : j ∈ coalition n mask ↔ mask.testBit j = true := by
  rw [coalition, mem_filter_univ, Nat.and_two_pow]
  cases mask.testBit j <;> simp

lemma coalition_or (mask : ℕ) (i : Fin n) :
    coalition n (mask ||| 2 ^ (i : ℕ)) = insert i (coalition n mask) := by
  ext j
  rw [mem_insert, mem_coalition, mem_coalition, Nat.testBit_or, Nat.testBit_two_pow,
    Bool.or_eq_true, decide_eq_true_iff, or_comm, Fin.ext_iff, eq_comm]

lemma coalition_injOn : Set.InjOn (coalition n) (range (2 ^ n) : Finset ℕ) := by
  intro a ha b hb h
  simp only [coe_range, Set.mem_Iio] at ha hb
  refine Nat.eq_of_testBit_eq fun j => ?_
  by_cases hj : j < n
  · have := congrArg (fun S => (⟨j, hj⟩ : Fin n) ∈ S) h
    simp only [mem_coalition, eq_iff_iff] at this
    exact Bool.eq_iff_iff.mpr this
  · have hle : 2 ^ n ≤ 2 ^ j := Nat.pow_le_pow_right (by norm_num) (not_lt.mp hj)
    rw [Nat.testBit_lt_two_pow (ha.trans_le hle), Nat.testBit_lt_two_pow (hb.trans_le hle)]

lemma image_coalition : (range (2 ^ n)).image (coalition n) = univ :=
  eq_univ_of_card _ (by rw [card_image_of_injOn coalition_injOn]; simp)

/-- The loop over masks is the textbook sum over the coalitions without `i`. -/
theorem shapleyExact_eq (V : Finset (Fin n) → ℝ) (i : Fin n) :
    shapleyExact V i = ∑ S : Finset (Fin n) with i ∉ S,
      (V (insert i S) - V S) / (n * (n - 1).choose S.card) := by
  have hb : ∀ mask : ℕ, mask &&& 2 ^ (i : ℕ) = 0 ↔ i ∉ coalition n mask := fun mask => by
    rw [coalition, mem_filter_univ, not_not]
  rw [shapleyExact, sum_filter, sum_filter, ← image_coalition, sum_image coalition_injOn]
  refine sum_congr rfl fun mask _ => ?_
  simp only [hb, coalition_or, chooseLoop_eq, Nat.cast_mul]

end Masks

section Orders

/-- The features that the order `σ` (feature to place) puts before `i`. -/
def before (σ : Perm (Fin n)) (i : Fin n) : Finset (Fin n) := {j | σ j < σ i}

lemma card_before (σ : Perm (Fin n)) (i : Fin n) : (before σ i).card = σ i := by
  have : (before σ i).map σ.toEmbedding = Iio (σ i) := by
    ext k; simp [before, mem_map_equiv]
  rw [← card_map σ.toEmbedding, this, Fin.card_Iio]

/-- Over all orders, every feature stands at every place equally often. -/
lemma sum_perm_apply {ι : Type*} [Fintype ι] [DecidableEq ι] (h : ι → ℝ) (i : ι) :
    (Fintype.card ι : ℝ) * ∑ σ : Perm ι, h (σ i) = (Fintype.card (Perm ι) : ℝ) * ∑ k, h k := by
  have hi : ∀ i', ∑ σ : Perm ι, h (σ i') = ∑ σ : Perm ι, h (σ i) := fun i' =>
    Fintype.sum_equiv (Equiv.mulRight (swap i i')) _ _ fun σ => by simp
  calc (Fintype.card ι : ℝ) * ∑ σ : Perm ι, h (σ i)
      = ∑ i', ∑ σ : Perm ι, h (σ i') := by simp [hi]
    _ = ∑ σ : Perm ι, ∑ i', h (σ i') := sum_comm
    _ = _ := by simp [Equiv.sum_comp]

/-- Two coalitions of the same size without `i` stand before `i` in equally many orders. -/
lemma card_orders_congr {i : Fin n} {S T : Finset (Fin n)} (hS : i ∉ S) (hT : i ∉ T)
    (h : S.card = T.card) :
    #{σ : Perm (Fin n) | before σ i = S} = #{σ : Perm (Fin n) | before σ i = T} := by
  obtain ⟨τ, hi, hτ⟩ : ∃ τ : Perm (Fin n), τ i = i ∧ ∀ j, τ j ∈ T ↔ j ∈ S := by
    let e := (Finset.equivOfCardEq h).extendSubtype
    have he : ∀ j, e j ∈ T ↔ j ∈ S := fun j => by
      by_cases hj : j ∈ S
      · simpa [hj] using (Finset.equivOfCardEq h).extendSubtype_mem j hj
      · simpa [hj] using (Finset.equivOfCardEq h).extendSubtype_not_mem j hj
    refine ⟨swap (e i) i * e, by simp, fun j => ?_⟩
    have hei : e i ∉ T := (he i).not.mpr hS
    by_cases h1 : e j = e i
    · have : j = i := e.injective h1
      simp [this, hT, hS]
    · by_cases h2 : e j = i
      · simp [h2, ← he j, hT, hei]
      · simp [swap_apply_of_ne_of_ne h1 h2, he]
  refine card_bij (fun σ _ => σ * τ⁻¹) (fun σ hσ => ?_) (fun a _ b _ hab => mul_right_cancel hab)
    fun σ hσ => ⟨σ * τ, ?_, by simp⟩
  · rw [mem_filter_univ] at hσ ⊢
    ext j
    have := (hτ (τ⁻¹ j)).symm
    have hi' : τ.symm i = i := by rw [symm_apply_eq, hi]
    rw [← hσ] at this
    simpa [before, hi'] using this
  · rw [mem_filter_univ] at hσ ⊢
    ext j
    rw [← hτ j, ← hσ]
    simp [before, hi]

lemma card_orders {i : Fin n} {S : Finset (Fin n)} (hS : i ∉ S) :
    (#{σ : Perm (Fin n) | before σ i = S} : ℝ) * (n * (n - 1).choose S.card) = n.factorial := by
  have hlt : S.card < n := by
    have : S ⊂ univ := ssubset_univ_iff.mpr fun h => hS (by simp [h])
    simpa using card_lt_card this
  have hT : #(powersetCard S.card (univ.erase i)) = (n - 1).choose S.card := by simp
  have h1 : #{σ : Perm (Fin n) | before σ i = S} * (n - 1).choose S.card =
      #{σ : Perm (Fin n) | σ i = ⟨S.card, hlt⟩} := by
    calc _ = ∑ _T ∈ powersetCard S.card (univ.erase i), #{σ : Perm (Fin n) | before σ i = S} := by
          rw [sum_const, hT, smul_eq_mul, mul_comm]
      _ = ∑ T ∈ powersetCard S.card (univ.erase i),
            #{σ ∈ {σ : Perm (Fin n) | σ i = ⟨S.card, hlt⟩} | before σ i = T} := by
          refine sum_congr rfl fun T hT => ?_
          rw [mem_powersetCard] at hT
          rw [card_orders_congr hS (fun h => by simpa using hT.1 h) hT.2.symm, filter_filter]
          refine congrArg card (filter_congr fun σ _ => ⟨fun h => ⟨?_, h⟩, fun h => h.2⟩)
          rw [Fin.ext_iff, ← card_before, h, hT.2]
      _ = _ := by
          refine (card_eq_sum_card_fiberwise fun σ hσ => ?_).symm
          have hσ' : σ i = ⟨S.card, hlt⟩ := by simpa using hσ
          rw [mem_coe, mem_powersetCard, card_before, hσ']
          exact ⟨subset_erase.mpr ⟨subset_univ _, by simp [before]⟩, rfl⟩
  have h2 := sum_perm_apply (fun k => if k = ⟨S.card, hlt⟩ then (1 : ℝ) else 0) i
  rw [sum_boole, sum_ite_eq' univ, if_pos (mem_univ _), ← h1, Fintype.card_perm, Fintype.card_fin,
    mul_one] at h2
  rw [← h2]
  push_cast
  ring

/-- `shapley_exact` is the mean, over all `n!` orders of the features, of what feature `i` adds
to the features before it: what `shapley_permutations` estimates for more than 10 features. -/
theorem shapleyExact_eq_mean_orders (V : Finset (Fin n) → ℝ) (i : Fin n) :
    shapleyExact V i =
      (∑ σ : Perm (Fin n), (V (insert i (before σ i)) - V (before σ i))) / n.factorial := by
  have hf : (n.factorial : ℝ) ≠ 0 := by exact_mod_cast n.factorial_ne_zero
  rw [shapleyExact_eq, eq_div_iff hf, sum_mul,
    ← sum_fiberwise (s := univ) (g := fun σ : Perm (Fin n) => before σ i), sum_filter]
  refine sum_congr rfl fun S _ => ?_
  rw [sum_congr rfl (g := fun _ => V (insert i S) - V S) fun σ hσ => by
    rw [(mem_filter.mp hσ).2], sum_const, nsmul_eq_mul]
  split_ifs with hS
  · have : #{σ : Perm (Fin n) | before σ i = S} = 0 :=
      card_eq_zero.mpr (filter_eq_empty_iff.mpr fun σ _ h => by simp [← h, before] at hS)
    simp [this]
  · have h := card_orders hS
    have hne : (n * (n - 1).choose S.card : ℝ) ≠ 0 := fun h0 => hf (by rw [← h, h0, mul_zero])
    rw [← h, div_mul_eq_mul_div, div_eq_iff hne]
    ring

/-- One feature `k` of an order in `shapley_permutations`; the state is `(coalition, prev, phi)`. -/
noncomputable def orderStep (V : Finset (Fin n) → ℝ) (s : Finset (Fin n) × ℝ × (Fin n → ℝ))
    (k : Fin n) : Finset (Fin n) × ℝ × (Fin n → ℝ) :=
  let S := insert k s.1
  (S, V S, s.2.2 + Pi.single k (V S - s.2.1))

/-- `shapley_permutations`: for each sampled order the coalition starts empty and `prev` at
`base = V ∅`; `phi` is summed over the orders and divided by their number. -/
noncomputable def shapleySampled (V : Finset (Fin n) → ℝ) (orders : List (List (Fin n)))
    (i : Fin n) : ℝ :=
  (orders.foldl (fun φ (o : List (Fin n)) => (o.foldl (orderStep V) (∅, V ∅, φ)).2.2) 0) i /
    orders.length

/-- The order of a permutation `σ` (feature to place), as the code's list of features. -/
def orderOf (σ : Perm (Fin n)) : List (Fin n) := List.ofFn σ.symm

lemma pass_sum (V : Finset (Fin n) → ℝ) (o : List (Fin n)) (S : Finset (Fin n)) (φ : Fin n → ℝ) :
    ∑ i, (o.foldl (orderStep V) (S, V S, φ)).2.2 i = ∑ i, φ i + (V (S ∪ o.toFinset) - V S) := by
  induction o generalizing S φ with
  | nil => simp
  | cons k o ih =>
    rw [List.foldl_cons, orderStep, ih]
    simp [sum_add_distrib, sum_pi_single', insert_union, union_insert]
    ring

lemma pass_not_mem (V : Finset (Fin n) → ℝ) {i : Fin n} (o : List (Fin n)) (h : i ∉ o)
    (S : Finset (Fin n)) (φ : Fin n → ℝ) :
    (o.foldl (orderStep V) (S, V S, φ)).2.2 i = φ i := by
  induction o generalizing S φ with
  | nil => rfl
  | cons k o ih =>
    rw [List.mem_cons, not_or] at h
    rw [List.foldl_cons, orderStep, ih h.2]
    simp [Pi.single_eq_of_ne h.1]

lemma pass_split (V : Finset (Fin n) → ℝ) {i : Fin n} (l₁ l₂ : List (Fin n)) (h₁ : i ∉ l₁)
    (h₂ : i ∉ l₂) (S : Finset (Fin n)) (φ : Fin n → ℝ) :
    ((l₁ ++ i :: l₂).foldl (orderStep V) (S, V S, φ)).2.2 i =
      φ i + (V (insert i (S ∪ l₁.toFinset)) - V (S ∪ l₁.toFinset)) := by
  induction l₁ generalizing S φ with
  | nil =>
    rw [List.nil_append, List.foldl_cons, orderStep, pass_not_mem V l₂ h₂]
    simp
  | cons k l₁ ih =>
    rw [List.mem_cons, not_or] at h₁
    rw [List.cons_append, List.foldl_cons, orderStep, ih h₁.2]
    simp [Pi.single_eq_of_ne h₁.1, insert_union, union_insert]

lemma pass_order (V : Finset (Fin n) → ℝ) (σ : Perm (Fin n)) (i : Fin n) (φ : Fin n → ℝ) :
    ((orderOf σ).foldl (orderStep V) (∅, V ∅, φ)).2.2 i =
      φ i + (V (insert i (before σ i)) - V (before σ i)) := by
  have hlen : (σ i : ℕ) < (orderOf σ).length := by simp [orderOf]
  have hget : (orderOf σ)[(σ i : ℕ)] = i := by simp [orderOf]
  have hs : orderOf σ = (orderOf σ).take (σ i) ++ i :: (orderOf σ).drop (σ i + 1) := by
    conv_lhs => rw [← List.take_append_drop (σ i) (orderOf σ), List.drop_eq_getElem_cons hlen, hget]
  have hnd : (orderOf σ).Nodup := List.nodup_ofFn.mpr σ.symm.injective
  have hb : ((orderOf σ).take (σ i)).toFinset = before σ i := by
    ext j
    simp only [List.mem_toFinset, List.mem_take_iff_getElem, before, mem_filter_univ, orderOf,
      List.getElem_ofFn, List.length_ofFn]
    constructor
    · rintro ⟨k, hk, rfl⟩
      simpa [Fin.lt_def] using (lt_min_iff.mp hk).1
    · exact fun h => ⟨σ j, by simpa using h, by simp⟩
  rw [hs, List.nodup_append, List.nodup_cons] at hnd
  conv_lhs => rw [hs]
  rw [pass_split V _ _ (fun h => hnd.2.2 i h i (by simp) rfl) hnd.2.1.1, hb, empty_union]

lemma sampled_foldl (V : Finset (Fin n) → ℝ) (σs : List (Perm (Fin n))) (i : Fin n)
    (φ : Fin n → ℝ) :
    ((σs.map orderOf).foldl (fun φ (o : List (Fin n)) =>
        (o.foldl (orderStep V) (∅, V ∅, φ)).2.2) φ) i =
      φ i + (σs.map fun σ => V (insert i (before σ i)) - V (before σ i)).sum := by
  induction σs generalizing φ with
  | nil => simp
  | cons σ σs ih => rw [List.map_cons, List.foldl_cons, ih, pass_order]; simp [add_assoc]

/-- The mean of `k` independent draws has the mean of one draw: averaged over all `|P|^k` ways to
draw, each as likely as another. -/
lemma mean_of_draws {P : Type*} [Fintype P] [DecidableEq P] [Nonempty P] (g : P → ℝ) {k : ℕ}
    (hk : 0 < k) : (∑ d : Fin k → P, (∑ r, g (d r)) / k) / Fintype.card (Fin k → P) =
      (∑ p, g p) / Fintype.card P := by
  have h1 : ∀ r : Fin k, (∑ d : Fin k → P, g (d r)) / Fintype.card (Fin k → P) =
      (∑ p, g p) / Fintype.card P := fun r => by
    have hs : ∑ d : Fin k → P, g (d r) = ∑ p : P × ({j // j ≠ r} → P), g p.1 :=
      Fintype.sum_equiv (Equiv.funSplitAt r P) _ _ fun d => rfl
    have hc : (Fintype.card ({j // j ≠ r} → P) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    rw [Fintype.card_congr (Equiv.funSplitAt r P), hs, Fintype.sum_prod_type]
    simp only [sum_const, card_univ, nsmul_eq_mul, ← mul_sum, Fintype.card_prod, Nat.cast_mul]
    rw [mul_comm, mul_div_mul_right _ _ hc]
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  rw [← sum_div, sum_comm, div_right_comm, sum_div, sum_congr rfl fun r _ => h1 r]
  simp [hk']

/-- More than 10 features: averaged over all ways to draw `k` orders, each as likely as another,
`shapley_permutations` gives the exact value, for every number `k ≥ 1` of drawn orders. -/
theorem shapleySampled_mean (V : Finset (Fin n) → ℝ) (i : Fin n) {k : ℕ} (hk : 0 < k) :
    (∑ d : Fin k → Perm (Fin n), shapleySampled V ((List.ofFn d).map orderOf) i) /
      Fintype.card (Fin k → Perm (Fin n)) = shapleyExact V i := by
  have h : ∀ d : Fin k → Perm (Fin n), shapleySampled V ((List.ofFn d).map orderOf) i =
      (∑ r, (V (insert i (before (d r) i)) - V (before (d r) i))) / k := fun d => by
    rw [shapleySampled, sampled_foldl]
    simp [List.map_ofFn, List.sum_ofFn]
  rw [sum_congr rfl fun d _ => h d,
    mean_of_draws (fun σ : Perm (Fin n) => V (insert i (before σ i)) - V (before σ i)) hk,
    shapleyExact_eq_mean_orders, Fintype.card_perm, Fintype.card_fin]

end Orders
end ProvableContracts.Explain
